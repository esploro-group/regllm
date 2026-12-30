"""India: India Code (fetched for the user) and SEBI, RBI and IFSCA (your files only).

India Code (indiacode.gov.in) runs DSpace. Each section of a central Act is an
item in the ``SECTION`` collection whose metadata holds the section number
(``dc.identifier.section_number``), its heading (``dc.title``), its order in the
Act (``dc.identifier.order_number``) and its text as HTML
(``dc.identifier.section_page_note``). This adapter asks the DSpace discovery
API for the sections of one Act::

    GET https://indiacode.gov.in/server/api/discover/search/objects
        ?query=dc.identifier.act_id:"AC_CEN_..." AND dc.identifier.collection:SECTION
        &dsoType=ITEM&size=100&page=0

The portal's copyright policy forbids copying, republishing and systematic
extraction without written permission, so the position is ``fetch-for-user``:
one Act at a time, on the user's request, at most one request every
:data:`MIN_INTERVAL` seconds. India Code publishes no rate limit and its
robots.txt answers with an error, so regllm stays well below any plausible
limit. Saved search responses (``.json``) can be read with ``path=``.

SEBI, RBI and IFSCA material is read only from files the user supplies: SEBI
requires permission by email to reproduce, RBI's site blocks honest automated
clients (and allows only unmodified quotes with credit), and IFSCA reserves all
rights.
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
from regllm.sources._util import (
    Clock,
    clean,
    html_to_text,
    iso_date,
    read_json_file,
    user_files,
    utc_now,
)
from regllm.sources.documents import DocumentSource
from regllm.sources.http import HttpClient

#: Redistribution position of India Code (docs/legal-positions.md).
POSITION = "fetch-for-user"
BASE = "https://indiacode.gov.in"
SEARCH = f"{BASE}/server/api/discover/search/objects"
PAGE_SIZE = 100
MIN_INTERVAL = 2.0
MAX_PAGES = 50
ATTRIBUTION = (
    "IndiaCode Portal, Legislative Department, Ministry of Law and Justice, Government of "
    "India, {url}. Fetched for the user's own use; not for republication without the "
    "Legislative Department's written permission."
)
WARNING = (
    "India Code text was fetched for your own use. The portal's policy forbids copying or "
    "republishing it without the Legislative Department's written permission; keep output "
    "derived from it inside your firm."
)

_ACT_ID = re.compile(r"^AC_[A-Z0-9_]+$")


def _meta(item: dict[str, Any], key: str) -> str:
    values = item.get("metadata", {}).get(key) or []
    return str(values[0].get("value") or "") if values else ""


def _order(item: dict[str, Any]) -> tuple[int, str]:
    raw = _meta(item, "dc.identifier.order_number")
    return (int(raw) if raw.isdigit() else 10**9, _meta(item, "dc.identifier.section_number"))


def search_items(data: dict[str, Any], where: str) -> tuple[list[dict[str, Any]], int]:
    """Items and the total page count from one discovery search response."""
    try:
        result = data["_embedded"]["searchResult"]
        objects = result.get("_embedded", {}).get("objects", [])
        items = [o["_embedded"]["indexableObject"] for o in objects]
        pages = int(result.get("page", {}).get("totalPages", 1))
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceError(f"{where}: not an India Code search response ({exc})") from exc
    return items, pages


def parse_sections(items: list[dict[str, Any]], retrieved_at: str | None = None) -> list[Provision]:
    """Turn India Code ``SECTION`` items into provisions, in the Act's order."""
    out: list[Provision] = []
    seen: set[str] = set()
    for item in sorted(items, key=_order):
        if _meta(item, "dc.identifier.collection") != "SECTION":
            continue
        act = clean(_meta(item, "dc.identifier.act_name"))
        num = clean(_meta(item, "dc.identifier.section_number"))
        html = _meta(item, "dc.identifier.section_page_note")
        # <sup> holds footnote markers; the footnotes themselves are not included.
        text = html_to_text(html, drop=frozenset({"sup"}), wrap=True)
        if not act or not num or not text:
            continue
        pid = f"{act}, section {num}"
        if pid in seen:
            continue
        seen.add(pid)
        handle = item.get("handle") or ""
        url = f"{BASE}/handle/{handle}" if handle else BASE
        out.append(
            Provision(
                jurisdiction="IN",
                regulator="Legislative Department, Ministry of Law and Justice",
                instrument=act,
                provision_id=pid,
                title=clean(_meta(item, "dc.title")).rstrip(".") or f"Section {num}",
                source_url=url,
                source_licence=ATTRIBUTION.format(url=url),
                position=POSITION,
                text=text,
                retrieved_at=retrieved_at,
                language="en",
                translation=False,
            )
        )
    return out


class IndiaCodeAdapter:
    """Sections of one central Act from India Code, fetched for the user's own use."""

    name = "india-code"
    redistribution_warning = WARNING

    def __init__(
        self,
        act: str | None,
        *,
        path: str | Path | None = None,
        client: HttpClient | None = None,
        clock: Clock = utc_now,
    ) -> None:
        act = (act or "").strip()
        if not path and not act:
            raise SourceError(
                "--source india-code needs --act with the Act's India Code id "
                "(AC_CEN_...) or its exact name, e.g. "
                "'The Securities and Exchange Board of India Act, 1992'"
            )
        if '"' in act:
            raise SourceError("--act must not contain double quotes")
        self.act = act
        self.path = Path(path) if path else None
        if client is not None:
            client.min_interval = max(client.min_interval, MIN_INTERVAL)
        self.client = client
        self.clock = clock

    def query(self) -> str:
        field = "dc.identifier.act_id" if _ACT_ID.match(self.act) else "dc.identifier.act_name"
        return f'{field}:"{self.act}" AND dc.identifier.collection:SECTION'

    def url(self, page: int) -> str:
        params = {"query": self.query(), "dsoType": "ITEM", "size": PAGE_SIZE, "page": page}
        return f"{SEARCH}?{urlencode(params, quote_via=quote)}"

    def provisions(self) -> Iterator[Provision]:
        items: list[dict[str, Any]] = []
        retrieved = None
        if self.path is not None:
            for file in user_files(self.path, (".json",)):
                data = read_json_file(file)
                items.extend(search_items(data, str(file))[0])
        else:
            client = self.client or HttpClient(min_interval=MIN_INTERVAL)
            page, pages = 0, 1
            while page < min(pages, MAX_PAGES):
                url = self.url(page)
                resp = client.get(url, {"Accept": "application/json"})
                try:
                    data = json.loads(resp.body)
                except json.JSONDecodeError as exc:
                    raise SourceError(f"{url}: invalid JSON ({exc.msg})") from exc
                found, pages = search_items(data, url)
                items.extend(found)
                page += 1
            retrieved = iso_date(self.clock)
        provs = parse_sections(items, retrieved)
        if not provs:
            raise SourceError(
                f"India Code returned no sections for {self.act or self.path}; check the "
                "Act's exact name or use its id (dc.identifier.act_id, AC_CEN_...)"
            )
        yield from provs


# ----------------------------------------------------------- your files only


def _p(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


SEBI = DocumentSource(
    name="sebi",
    jurisdiction="IN",
    regulator="SEBI",
    source_url="https://www.sebi.gov.in/",
    attribution=(
        "Securities and Exchange Board of India material ({instrument}), {url}; supplied by "
        "the user. SEBI requires permission (by email) before reproduction."
    ),
    position="user-files",
    official_languages=("en", "hi"),
    warning=(
        "SEBI material was read from user-supplied files. SEBI requires permission before "
        "its material is reproduced; keep output derived from it inside your firm."
    ),
    instrument_patterns=(
        _p(r"(?P<name>Securities and Exchange Board of India \(.{3,120}?\) Regulations,? \d{4})"),
        _p(r"(?P<name>SEBI/[A-Z0-9/_-]{6,80})"),
    ),
)

RBI = DocumentSource(
    name="rbi",
    jurisdiction="IN",
    regulator="RBI",
    source_url="https://www.rbi.org.in/",
    attribution="Source: Reserve Bank of India, {url}. Reproduced without modification.",
    position="user-files",
    official_languages=("en", "hi"),
    warning=(
        "RBI material was read from user-supplied files. RBI allows only exact, unmodified "
        "quotes with credit; keep output derived from it inside your firm."
    ),
    instrument_patterns=(
        _p(r"(?P<name>Reserve Bank of India \(.{3,120}?\) Directions,? \d{4})"),
        _p(r"(?P<name>Master Direction\s*[-–—]\s*.{3,120})"),
        _p(r"(?P<name>RBI/\d{4}-\d{2,4}/\d+)"),
    ),
)

IFSCA = DocumentSource(
    name="ifsca",
    jurisdiction="IN",
    regulator="IFSCA",
    source_url="https://ifsca.gov.in/",
    attribution=(
        "International Financial Services Centres Authority material ({instrument}), {url}; "
        "all rights reserved; supplied by the user."
    ),
    position="user-files",
    official_languages=("en", "hi"),
    warning=(
        "IFSCA material was read from user-supplied files. IFSCA reserves all rights; keep "
        "output derived from it inside your firm."
    ),
    instrument_patterns=(
        _p(
            r"(?P<name>International Financial Services Centres Authority \(.{3,120}?\) "
            r"Regulations,? \d{4})"
        ),
    ),
)
