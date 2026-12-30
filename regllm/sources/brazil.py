"""Brazil: Planalto laws and decrees, Banco Central normativos, CVM resolutions.

Laws, decrees, regulations and other official acts are not protected by
copyright in Brazil (Lei 9.610/1998, art. 8, IV), so all three sources ship
text, with the source named and the caveat that the official text is the one
published in the Diário Oficial da União (DOU).

* ``br-planalto`` fetches consolidated laws and decrees from planalto.gov.br
  (HTML pages, usually encoded in Windows-1252), or reads saved copies.
* ``br-bcb`` fetches a normativo (Resolução BCB, Resolução CMN, Instrução
  Normativa BCB, Circular, ...) from the Banco Central's JSON API::

      GET https://www.bcb.gov.br/api/conteudo/app/normativos/exibenormativo
          ?p1=Resolução BCB&p2=1

  The response's ``conteudo[0].Texto`` holds the act as HTML.
* ``br-cvm`` reads CVM resolutions from text or HTML files the user saved.
  CVM publishes PDFs; convert them to text yourself (see docs/sources.md).

regllm never uses LexML's search (``/busca/``), which robots.txt disallows.

Every article (artigo) becomes one provision cited like
``Lei nº 9.610, de 19 de fevereiro de 1998, art. 7º``. Its paragraphs (§),
items (incisos I, II, ...) and sub-items (alíneas a, b, ...) stay in the text,
one per line. Struck-out wording (superseded versions that consolidated pages
keep next to the current text) and editorial notes such as
``(Redação dada pela Lei nº ...)`` are left out, as are revoked and vetoed
provisions and the signature block. Articles of an annex (``ANEXO``,
``REGULAMENTO ANEXO``) are cited with the annex, since their numbering
restarts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import (
    STRUCK_TAGS,
    Clock,
    clean,
    html_to_text,
    iso_date,
    nfc,
    read_json_file,
    read_user_text,
    user_files,
    utc_now,
)
from regllm.sources.documents import PDF_HELP
from regllm.sources.http import HttpClient

#: Redistribution position (docs/legal-positions.md): official acts, art. 8, IV.
POSITION = "ships"
ATTRIBUTION = "Fonte: {source}, {url}. Texto não substitui o publicado no DOU."
PLANALTO = "Planalto – Presidência da República"
BCB = "Banco Central do Brasil"
CVM = "CVM"
PLANALTO_HOSTS = ("planalto.gov.br",)
BCB_API = "https://www.bcb.gov.br/api/conteudo/app/normativos/exibenormativo"
BCB_PAGE = "https://www.bcb.gov.br/estabilidadefinanceira/exibenormativo"
CVM_URL = "https://conteudo.cvm.gov.br/legislacao/"
MIN_INTERVAL = 2.0
BCB_MIN_INTERVAL = 1.0
SUFFIXES = (".txt", ".md", ".markdown", ".html", ".htm")

ARTICLE = re.compile(
    r"^Art\.?\s*(?P<num>\d{1,4}(?:\.\d{3})*)\s*(?:º|°|o(?![a-zà-ú])|ª)?"
    r"(?:\s*[-–]\s*(?P<suf>[A-Z]{1,2})\b)?\s*[.\-–—]?\s*(?P<rest>.*)$"
)
_INSTRUMENT = re.compile(
    r"^(?P<name>(?:LEI COMPLEMENTAR|LEI|DECRETO-LEI|DECRETO|MEDIDA PROVIS[ÓO]RIA|"
    r"RESOLU[ÇC][ÃA]O(?: CONJUNTA)?(?: BCB| CMN| CVM)?|INSTRU[ÇC][ÃA]O NORMATIVA BCB|"
    r"INSTRU[ÇC][ÃA]O CVM|CIRCULAR|CARTA CIRCULAR|COMUNICADO)\s+N\.?\s*[º°o]?\s*[\d.]+"
    r"(?:,\s*DE\s+\d{1,2}[º°]?\s+DE\s+[A-ZÇ]+\s+DE\s+\d{4})?)",
    re.IGNORECASE,
)
_STRUCTURE = re.compile(
    r"^(?:T[ÍI]TULO|CAP[ÍI]TULO|SE[ÇC][ÃA]O|Se[çc][ãa]o|SUBSE[ÇC][ÃA]O|Subse[çc][ãa]o|LIVRO|"
    r"PARTE)\b"
)
_ANNEX = re.compile(r"\bANEXO(?:\s+(?P<roman>[IVXLC]+)\b)?")
_ANNOTATION = re.compile(
    r"\s*\((?:Reda[çc][ãa]o dada|Inclu[íi]d[oa]s?|Acrescid[oa]s?|Acrescentad[oa]s?|Vide|"
    r"Revogad[oa]s?|Renumerad[oa]s?|Vig[êe]ncia|Regulamento|Regulamenta[çc][ãa]o|"
    r"Produ[çc][ãa]o de efeitos?|Promulga[çc][ãa]o|Express[ãa]o|Texto|Suprimid[oa]|"
    r"Convers[ãa]o|Ver\b|Vetad[oa])[^()]*(?:\([^()]*\)[^()]*)*\)"
    # "(Seção X revogada pela Resolução BCB nº 506 ...)", "(Inciso III alterado por ...)"
    r"|\s*\([^()]*\b(?:dada|inclu[íi]d[oa]s?|revogad[oa]s?|acrescid[oa]s?|acrescentad[oa]s?|"
    r"alterad[oa]s?|renumerad[oa]s?|suprimid[oa]s?|transformad[oa]s?)\b[^()]*\b(?:pel[oa]s?|por)\b[^()]*"
    r"(?:\([^()]*\)[^()]*)*\)",
    re.IGNORECASE,
)
_GONE = re.compile(
    r"^(?:(?:[IVXLC]+\s*[-–]|§\s*\d+\S*|Par[áa]grafo [úu]nico\.?|[a-z]\))\s*)?"
    r"(?:\(?\s*(?:Revogad[oa]s?|VETADO|Vetad[oa])\s*\)?)?\s*[.;]?$",
    re.IGNORECASE,
)
_ORDINAL_O = re.compile(r"(§\s*\d{1,2})o\b")
_END = re.compile(r"^(?:Bras[íi]lia,|Este texto n[ãa]o substitui|\*\s)", re.IGNORECASE)
# A signatory's role ends the act: "Presidente do Banco Central do Brasil".
_SIGNATORY = re.compile(
    r"^(?:Presidente|Vice-Presidente|Diretor[a]?|Ministr[oa]|Secret[áa]ri[oa]|Chefe)\b"
)
_KEEP_UPPER = {"BCB", "CMN", "CVM", "DOU", "STN"}


def act_name(raw: str) -> str:
    """An act's name in citation case.

    ``LEI Nº 9.610, DE 19 DE FEVEREIRO DE 1998`` becomes
    ``Lei nº 9.610, de 19 de fevereiro de 1998``.
    """
    words = clean(raw).rstrip(" .").split()
    out: list[str] = []
    for i, word in enumerate(words):
        core = word.strip(",.;:")
        if core.upper() in _KEEP_UPPER:
            out.append(word.upper())
            continue
        low = word.lower()
        if re.fullmatch(r"n\.?\s*[º°o]?\.?", low) or low in ("n°", "nº", "no"):
            out.append("nº")
            continue
        if i == 0 or (
            i == 1
            and low.strip(",")
            in ("complementar", "provisória", "normativa", "circular", "conjunta")
        ):
            low = "-".join(part[:1].upper() + part[1:] for part in low.split("-"))
        out.append(low)
    text = " ".join(out)
    return re.sub(r"nº\s+", "nº ", text)


def find_instrument(lines: list[str]) -> str | None:
    """The act's name from its heading, preferring one that gives the date."""
    found = [m["name"] for m in map(_INSTRUMENT.match, lines[:60]) if m]
    dated = [name for name in found if re.search(r",\s*DE\s+\d", name, re.IGNORECASE)]
    return act_name((dated or found)[0]) if found else None


def _article_label(m: re.Match[str]) -> tuple[str, str]:
    """``(citation label, title)`` such as ``("art. 5º-A", "Art. 5º-A")``."""
    num = m["num"].replace(".", "")
    label = f"{num}º" if int(num) < 10 else num
    if m["suf"]:
        label += f"-{m['suf']}"
    return f"art. {label}", f"Art. {label}"


def _is_heading(line: str) -> bool:
    if _STRUCTURE.match(line):
        return True
    letters = [c for c in line if c.isalpha() and c not in "ºª"]
    return len(letters) >= 3 and not any(c.islower() for c in letters)


def _is_section_name(line: str) -> bool:
    """A section's name on the line after "Seção II" (e.g. "Das Disposições Gerais")."""
    return (
        not line.endswith((".", ";", ":", ","))
        and len(line.split()) <= 15
        and not re.match(r"^(?:[IVXLC]+\s*[-–]|§|[a-z]\)|Par[áa]grafo)", line)
    )


def _tidy_line(line: str) -> str:
    line = _ANNOTATION.sub("", line)
    line = _ORDINAL_O.sub(r"\1º", line)
    return clean(line)


def parse_br_text(
    text: str,
    *,
    source: str,
    url: str,
    instrument: str | None = None,
    retrieved_at: str | None = None,
    where: str = "<text>",
    regulator: str | None = None,
) -> list[Provision]:
    """Split Brazilian legal text (one line per block) into article provisions."""
    lines = [clean(ln) for ln in text.splitlines() if ln.strip()]
    name = instrument or find_instrument(lines) or Path(where).stem
    out: list[Provision] = []
    seen: set[str] = set()
    annex = ""
    current: dict[str, Any] | None = None
    closed = False
    after_structure = False

    def flush() -> None:
        if current is None:
            return
        body = [
            ln for ln in (_tidy_line(x) for x in current["lines"]) if ln and not _GONE.match(ln)
        ]
        if not body:
            return
        pid = f"{name}, {annex + ', ' if current['annex'] else ''}{current['label']}"
        if pid in seen:
            return  # a later repeat (old wording left unmarked on the page)
        seen.add(pid)
        out.append(
            Provision(
                jurisdiction="BR",
                regulator=regulator or source,
                instrument=name,
                provision_id=pid,
                title=(f"{annex}, " if current["annex"] else "") + current["title"],
                source_url=url,
                source_licence=ATTRIBUTION.format(source=source, url=url),
                position=POSITION,
                text=nfc("\n".join(body)),
                text_ref=None if retrieved_at else where,
                retrieved_at=retrieved_at,
                language="pt",
                translation=False,
            )
        )

    for line in lines:
        was_structure, after_structure = after_structure, False
        m = ARTICLE.match(line)
        if m:
            flush()
            label, title = _article_label(m)
            current = {"label": label, "title": title, "lines": [m["rest"]], "annex": bool(annex)}
            closed = False
            continue
        if _END.match(line) or (_SIGNATORY.match(line) and len(line.split()) <= 12):
            if current is not None and _SIGNATORY.match(line) and current["lines"]:
                last = current["lines"][-1]
                if len(last.split()) <= 6 and not last.endswith((".", ";", ":", ",")):
                    current["lines"].pop()  # the signatory's name
            flush()
            current, closed = None, True
            continue
        if _is_heading(line):
            a = _ANNEX.search(line)
            if a:
                flush()
                current = None
                annex = "Anexo" + (f" {a['roman']}" if a["roman"] else "")
            after_structure = bool(_STRUCTURE.match(line))
            continue
        if was_structure and _is_section_name(_tidy_line(line)):
            continue
        if current is not None and not closed:
            current["lines"].append(line)
    flush()
    return out


def decode_html(body: bytes, content_type: str = "") -> str:
    """Decode an HTML page using its declared charset (Planalto uses Windows-1252)."""
    m = re.search(r"charset=['\"]?([\w-]+)", content_type, re.IGNORECASE)
    if not m:
        m = re.search(rb"charset=['\"]?([\w-]+)", body[:4096], re.IGNORECASE)
        charset = m.group(1).decode("ascii") if m else ""
    else:
        charset = m.group(1)
    charset = charset.lower()
    if charset in ("iso-8859-1", "latin-1", "latin1", "us-ascii", "ascii"):
        charset = "cp1252"  # what browsers do; a superset of Latin-1
    if charset:
        try:
            return body.decode(charset)
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


def html_lines(html: str) -> str:
    return html_to_text(html, drop=STRUCK_TAGS, wrap=True)


def _read_file(file: Path) -> str:
    if file.suffix.lower() in (".html", ".htm"):
        return html_lines(decode_html(file.read_bytes()))
    return read_user_text(file)


# ---------------------------------------------------------------- Planalto


class PlanaltoAdapter:
    """Laws and decrees from planalto.gov.br pages (or saved copies)."""

    name = "br-planalto"
    redistribution_warning = None

    def __init__(
        self,
        urls: list[str],
        *,
        path: str | Path | None = None,
        instrument: str | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        for url in urls:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower()
            if parts.scheme not in ("https", "http") or not any(
                host == h or host.endswith("." + h) for h in PLANALTO_HOSTS
            ):
                raise SourceError(f"--source br-planalto fetches only planalto.gov.br; got {url!r}")
        if not urls and not path:
            raise SourceError(
                "--source br-planalto needs --url with a planalto.gov.br page, e.g. "
                "https://www.planalto.gov.br/ccivil_03/leis/l9613.htm (or --path)"
            )
        self.urls = urls
        self.path = Path(path) if path else None
        self.instrument = instrument
        if client is not None:
            client.min_interval = max(client.min_interval, MIN_INTERVAL)
        self.client = client
        self.clock = clock

    def provisions(self) -> Iterator[Provision]:
        found = False
        if self.path is not None:
            root = self.path if self.path.is_dir() else self.path.parent
            for file in user_files(self.path, SUFFIXES):
                url = self.urls[0] if self.urls else "https://www.planalto.gov.br/"
                rel = file.relative_to(root).as_posix()
                for prov in parse_br_text(
                    _read_file(file),
                    source=PLANALTO,
                    url=url,
                    instrument=self.instrument,
                    where=rel,
                    regulator="Presidência da República",
                ):
                    found = True
                    yield prov
        else:
            client = self.client or HttpClient(min_interval=MIN_INTERVAL)
            for url in self.urls:
                resp = client.get(url, {"Accept": "text/html"})
                text = html_lines(decode_html(resp.body, resp.header("Content-Type") or ""))
                for prov in parse_br_text(
                    text,
                    source=PLANALTO,
                    url=url,
                    instrument=self.instrument,
                    retrieved_at=iso_date(self.clock),
                    where=url,
                    regulator="Presidência da República",
                ):
                    found = True
                    yield prov
        if not found:
            raise SourceError("no articles ('Art. 1º') found on the Planalto page(s)")


# --------------------------------------------------------------------- BCB

_BCB_ACT = re.compile(r"^(?P<tipo>.+?)\s+(?:n\.?\s*[º°o]?\.?\s*)?(?P<num>\d[\d.]*)$", re.IGNORECASE)


def parse_bcb_act(act: str) -> tuple[str, str]:
    """``"Resolução BCB 1"`` / ``"Resolução CMN nº 4.893"`` -> ``(tipo, numero)``."""
    m = _BCB_ACT.match(clean(act))
    if not m:
        raise SourceError(
            f"--act for br-bcb must name the type and number, e.g. 'Resolução BCB 1' or "
            f"'Resolução CMN 4893'; got {act!r}"
        )
    return m["tipo"], m["num"].replace(".", "")


def bcb_page_url(tipo: str, num: str) -> str:
    return f"{BCB_PAGE}?tipo={quote(tipo)}&numero={num}"


def parse_bcb_response(
    data: dict[str, Any], where: str, retrieved_at: str | None = None, url: str | None = None
) -> list[Provision]:
    """Provisions from an ``exibenormativo`` JSON response."""
    items = data.get("conteudo") if isinstance(data, dict) else None
    if not items:
        raise SourceError(f"{where}: the Banco Central returned no normativo")
    item = items[0]
    if item.get("Revogado") or item.get("Cancelado"):
        state = "revoked (Revogado)" if item.get("Revogado") else "cancelled (Cancelado)"
        raise SourceError(f"{where}: {item.get('Titulo')} is marked {state} by the Banco Central")
    tipo = item.get("Tipo") or ""
    num = item.get("Numero")
    num_s = str(int(num)) if isinstance(num, (int, float)) else str(num or "")
    page = url or (bcb_page_url(tipo, num_s) if tipo and num_s else BCB_PAGE)
    text = html_lines(item.get("Texto") or "")
    lines = text.splitlines()
    name = find_instrument(lines) or act_name(item.get("Titulo") or "") or tipo
    return parse_br_text(
        text, source=BCB, url=page, instrument=name, retrieved_at=retrieved_at, where=where
    )


class BcbAdapter:
    """One Banco Central do Brasil normativo from the BCB JSON API (or a saved response)."""

    name = "br-bcb"
    redistribution_warning = None

    def __init__(
        self,
        act: str | None,
        *,
        path: str | Path | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.acts = [parse_bcb_act(a) for a in (act or "").split(";") if a.strip()]
        if not path and not self.acts:
            raise SourceError(
                "--source br-bcb needs --act, e.g. 'Resolução BCB 1' or 'Resolução CMN 4893' "
                "(several separated by ';'), or --path with saved responses"
            )
        self.path = Path(path) if path else None
        if client is not None:
            client.min_interval = max(client.min_interval, BCB_MIN_INTERVAL)
        self.client = client
        self.clock = clock

    @staticmethod
    def api_url(tipo: str, num: str) -> str:
        return f"{BCB_API}?p1={quote(tipo)}&p2={num}"

    def provisions(self) -> Iterator[Provision]:
        provs: list[Provision] = []
        if self.path is not None:
            for file in user_files(self.path, (".json",)):
                data = read_json_file(file)
                provs.extend(parse_bcb_response(data, str(file)))
        else:
            client = self.client or HttpClient(min_interval=BCB_MIN_INTERVAL)
            for tipo, num in self.acts:
                url = self.api_url(tipo, num)
                resp = client.get(url, {"Accept": "application/json"})
                try:
                    data = json.loads(resp.body)
                except json.JSONDecodeError as exc:
                    raise SourceError(f"{url}: invalid JSON ({exc.msg})") from exc
                provs.extend(
                    parse_bcb_response(data, url, iso_date(self.clock), bcb_page_url(tipo, num))
                )
        if not provs:
            raise SourceError("no articles ('Art. 1º') found in the Banco Central normativo(s)")
        yield from provs


# --------------------------------------------------------------------- CVM


class CvmFilesAdapter:
    """CVM resolutions from text or HTML files the user saved (no network access)."""

    name = "br-cvm"
    redistribution_warning = None

    def __init__(
        self, path: str | Path, *, instrument: str | None = None, source_url: str | None = None
    ) -> None:
        if source_url and not source_url.startswith(("https://", "http://")):
            raise SourceError(f"--url must be an http(s) address, got {source_url!r}")
        self.path = Path(path)
        self.instrument = instrument
        self.source_url = source_url or CVM_URL

    def provisions(self) -> Iterator[Provision]:
        if self.path.suffix.lower() == ".pdf":
            raise SourceError(f"{self.path} is a PDF. {PDF_HELP}")
        root = self.path if self.path.is_dir() else self.path.parent
        found = False
        for file in user_files(self.path, SUFFIXES):
            rel = file.relative_to(root).as_posix()
            for prov in parse_br_text(
                _read_file(file),
                source=CVM,
                url=self.source_url,
                instrument=self.instrument,
                where=rel,
            ):
                found = True
                yield prov
        if not found:
            raise SourceError(f"no articles ('Art. 1º') found in {self.path}")
