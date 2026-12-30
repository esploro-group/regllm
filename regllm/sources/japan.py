"""Japan: e-Gov law API (ships), FSA documents and Japanese Law Translation (your files).

e-Gov 法令検索 (laws.e-gov.go.jp) serves every current Japanese law through a
keyless JSON API (version 2)::

    GET https://laws.e-gov.go.jp/api/2/laws?law_title=銀行法            # find a law id
    GET https://laws.e-gov.go.jp/api/2/law_data/{law_id}?law_full_text_format=json

``law_full_text`` is the law's XML as a JSON tree of ``{"tag", "attr",
"children"}`` nodes. Every 条 (``Article``) of the main provisions becomes one
provision cited like ``金融商品取引法第二十四条``; its 項 (``Paragraph``) stay
in the text, numbered as in the law (２, ３, ...), with their 号 (``Item``) and
sub-items on their own lines. Supplementary provisions (附則) and deleted
articles (削除) are left out. The text is Japanese, as published.

Laws are not protected by copyright in Japan (Copyright Act art. 13) and
e-Gov content is published under the Public Data License 1.0, compatible with
CC BY 4.0, so the position is ``ships`` with the attribution e-Gov asks for,
noting that regllm edited the text. The terms ask users to avoid bursts:
regllm sends at most one request a second.

``jp-fsa`` reads FSA notices and supervisory guidelines from files the user
saved (the FSA site has no API; its terms are based on PDL 1.0, so the
position is ``ships``). ``jp-jlt`` reads English translations from the
Japanese Law Translation database, which needs an interactive session; those
translations are unofficial, so they are labelled as such and kept
``user-files``. regllm never touches EDINET, whose terms forbid scraping.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import Clock, clean, iso_date, nfc, read_json_file, user_files, utc_now
from regllm.sources.documents import DocumentSource
from regllm.sources.http import HttpClient

#: Redistribution position of e-Gov law data (docs/legal-positions.md).
POSITION = "ships"
ATTRIBUTION = "出典：e-Gov法令検索（デジタル庁）、公共データ利用規約（第1.0版）、regllmが加工"
API = "https://laws.e-gov.go.jp/api/2"
LAW_PAGE = "https://laws.e-gov.go.jp/law/{law_id}"
MIN_INTERVAL = 1.0

#: Shortcuts for --act, mapped to e-Gov law ids.
LAWS = {
    "FIEA": "323AC0000000025",  # 金融商品取引法
    "BANKING": "356AC0000000059",  # 銀行法
    "PSA": "421AC0000000059",  # 資金決済に関する法律
    "INSURANCE": "407AC0000000105",  # 保険業法
    "APTCP": "419AC0000000022",  # 犯罪による収益の移転防止に関する法律
}

_LAW_ID = re.compile(r"^\d{3}[A-Z]{2}[0-9A-Z]{10}$")


def _children(node: Any) -> list[Any]:
    return node.get("children", []) if isinstance(node, dict) else []


def _tag(node: Any) -> str:
    return node.get("tag", "") if isinstance(node, dict) else ""


def _plain(node: Any) -> str:
    """All text under ``node``, without ruby readings; columns joined by a space."""
    if isinstance(node, str):
        return node
    if _tag(node) in ("", "Rt"):
        return ""
    kids = _children(node)
    texts = [_plain(child) for child in kids]
    if any(_tag(child) in ("Column", "TableColumn") for child in kids):
        return "　".join(t.strip() for t in texts if t.strip())
    return "".join(texts)


def _is_line_node(tag: str) -> bool:
    """Items, sub-items and list entries: each is one line of the article."""
    if tag.endswith(("Title", "Sentence")):
        return False
    return tag == "Item" or tag.startswith(("Subitem", "Sublist")) or tag == "List"


def _lines(node: Any, out: list[str]) -> None:
    """Lines of an article body: one per paragraph, item, sub-item or table row."""
    tag = _tag(node)
    if tag in ("", "ArticleCaption", "ArticleTitle", "SupplNote", "ParagraphCaption"):
        return
    kids = _children(node)
    if tag == "Paragraph":
        num = "".join(_plain(c) for c in kids if _tag(c) == "ParagraphNum").strip()
        sentence = "".join(_plain(c) for c in kids if _tag(c) == "ParagraphSentence").strip()
        out.append(f"{num}　{sentence}" if num else sentence)
        for child in kids:
            if _tag(child) not in ("ParagraphNum", "ParagraphSentence"):
                _lines(child, out)
        return
    if _is_line_node(tag):
        title = "".join(_plain(c) for c in kids if _tag(c).endswith("Title")).strip()
        body = "".join(_plain(c) for c in kids if _tag(c).endswith("Sentence")).strip()
        line = f"{title}　{body}" if title and body else (title or body)
        if line:
            out.append(line)
        for child in kids:
            if not _tag(child).endswith(("Title", "Sentence")):
                _lines(child, out)
        return
    if tag == "TableRow":
        row = "　".join(_plain(c).strip() for c in kids if _plain(c).strip())
        if row:
            out.append(row)
        return
    for child in kids:
        _lines(child, out)


def _find(node: Any, tag: str) -> Any:
    if isinstance(node, dict):
        if node.get("tag") == tag:
            return node
        for child in _children(node):
            found = _find(child, tag)
            if found is not None:
                return found
    return None


def _articles(node: Any) -> Iterator[dict[str, Any]]:
    """Articles of the main provision, in order (supplementary provisions excluded)."""
    if not isinstance(node, dict) or node.get("tag") in ("SupplProvision", "TOC"):
        return
    if node.get("tag") == "Article":
        yield node
        return
    for child in _children(node):
        yield from _articles(child)


def _article_key(num: str) -> str:
    """Normalise ``24-2`` / ``24_2`` (as given to --articles) to e-Gov's ``24_2``."""
    return num.strip().replace("-", "_")


def parse_law_data(
    data: dict[str, Any],
    *,
    articles: list[str] | None = None,
    retrieved_at: str | None = None,
) -> list[Provision]:
    """Turn an e-Gov ``law_data`` JSON response into one provision per 条."""
    law = data.get("law_full_text")
    if not isinstance(law, dict):
        raise SourceError(
            "e-Gov response has no law_full_text tree; request it with law_full_text_format=json"
        )
    info = data.get("law_info") or {}
    revision = data.get("revision_info") or {}
    law_id = info.get("law_id") or ""
    title_node = _find(law, "LawTitle")
    law_title = nfc(clean(revision.get("law_title") or (_plain(title_node) if title_node else "")))
    if not law_title:
        raise SourceError("e-Gov response has no law title")
    main = _find(law, "MainProvision")
    if main is None:
        raise SourceError(f"{law_title}: no main provision (MainProvision) in the e-Gov response")
    wanted = {_article_key(a) for a in articles or []}
    url = LAW_PAGE.format(law_id=law_id) if law_id else "https://laws.e-gov.go.jp/"
    out: list[Provision] = []
    # In Japanese laws an article without its own caption (見出し) shares the
    # caption of the article before it.
    caption = ""
    for art in _articles(main):
        num = str(art.get("attr", {}).get("Num", ""))
        cap_node = _find(art, "ArticleCaption")
        if cap_node is not None:
            caption = _plain(cap_node).strip().strip("（）()")
        title_node = _find(art, "ArticleTitle")
        art_title = _plain(title_node).strip() if title_node else ""
        if wanted and num not in wanted:
            continue
        lines: list[str] = []
        for child in _children(art):
            _lines(child, lines)
        text = nfc("\n".join(line.strip() for line in lines if line.strip()))
        if not art_title or not text or text in ("削除", "削除。"):
            continue
        heading = caption or art_title
        out.append(
            Provision(
                jurisdiction="JP",
                regulator="Digital Agency (e-Gov)",
                instrument=law_title,
                provision_id=f"{law_title}{art_title}",
                title=heading,
                source_url=url,
                source_licence=ATTRIBUTION,
                position=POSITION,
                text=text,
                retrieved_at=retrieved_at,
                language="ja",
                translation=False,
            )
        )
    if wanted:
        missing = wanted - {str(a.get("attr", {}).get("Num", "")) for a in _articles(main)}
        if missing:
            raise SourceError(f"{law_title}: no article(s) {', '.join(sorted(missing))}")
    return out


class EgovAdapter:
    """Articles of one Japanese law from the e-Gov law API (or a saved response)."""

    name = "jp-egov"
    redistribution_warning = None

    def __init__(
        self,
        act: str | None,
        *,
        articles: list[str] | None = None,
        path: str | Path | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        act = (act or "").strip()
        if not path and not act:
            raise SourceError(
                "--source jp-egov needs --act: an e-Gov law id (323AC0000000025), the law's "
                f"exact title (金融商品取引法) or a shortcut ({', '.join(LAWS)})"
            )
        self.act = LAWS.get(act.upper(), act)
        self.articles = articles or []
        self.path = Path(path) if path else None
        if client is not None:
            client.min_interval = max(client.min_interval, MIN_INTERVAL)
        self.client = client
        self.clock = clock

    def _client(self) -> HttpClient:
        if self.client is None:
            self.client = HttpClient(min_interval=MIN_INTERVAL)
        return self.client

    def _get_json(self, url: str) -> dict[str, Any]:
        resp = self._client().get(url, {"Accept": "application/json"})
        try:
            data = json.loads(resp.body)
        except json.JSONDecodeError as exc:
            raise SourceError(f"{url}: invalid JSON ({exc.msg})") from exc
        if not isinstance(data, dict):
            raise SourceError(f"{url}: unexpected JSON")
        return data

    def law_id(self) -> str:
        if _LAW_ID.match(self.act):
            return self.act
        url = f"{API}/laws?{urlencode({'law_title': self.act}, quote_via=quote)}"
        laws = self._get_json(url).get("laws") or []
        exact = [
            entry["law_info"]["law_id"]
            for entry in laws
            if (entry.get("revision_info") or {}).get("law_title") == self.act
        ]
        if len(exact) != 1:
            titles = [(e.get("revision_info") or {}).get("law_title") for e in laws][:10]
            raise SourceError(
                f"e-Gov has {len(exact)} laws titled {self.act!r}; give the law id instead. "
                f"Titles found: {', '.join(t for t in titles if t) or 'none'}"
            )
        return exact[0]

    def provisions(self) -> Iterator[Provision]:
        if self.path is not None:
            provs: list[Provision] = []
            for file in user_files(self.path, (".json",)):
                data = read_json_file(file)
                provs.extend(parse_law_data(data, articles=self.articles))
        else:
            law_id = self.law_id()
            url = f"{API}/law_data/{law_id}?law_full_text_format=json"
            provs = parse_law_data(
                self._get_json(url), articles=self.articles, retrieved_at=iso_date(self.clock)
            )
        if not provs:
            raise SourceError(f"no articles found for {self.act or self.path}")
        yield from provs


# ----------------------------------------------------------- your files


def _p(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


FSA = DocumentSource(
    name="jp-fsa",
    jurisdiction="JP",
    regulator="FSA",
    source_url="https://www.fsa.go.jp/",
    attribution="出典：金融庁ウェブサイト（{url}）を加工して作成",
    position="ships",
    official_languages=("ja",),
    latin_language="en",
    instrument_patterns=(
        _p(r"^(?P<name>.{2,60}?(?:監督指針|ガイドライン|告示|内閣府令|府令|通達))$"),
    ),
    default_instrument="金融庁",
)

JLT = DocumentSource(
    name="jp-jlt",
    jurisdiction="JP",
    regulator="Ministry of Justice (Japanese Law Translation)",
    source_url="https://www.japaneselawtranslation.go.jp/",
    attribution=(
        "Source: Japanese Law Translation Database System (Ministry of Justice), {url}, "
        "PDL1.0 (edited). Unofficial translation: only the original Japanese text has "
        "legal effect."
    ),
    position="user-files",
    official_languages=("ja",),
    warning=(
        "Japanese Law Translation texts were read from user-supplied files. They are "
        "unofficial translations; only the Japanese text has legal effect."
    ),
    instrument_patterns=(
        re.compile(r"^(?P<name>(?:The )?[A-Z][\w ,'()-]{3,120}? (?:Act|Order|Ordinance))$"),
    ),
    title_note=" (unofficial translation)",
)
