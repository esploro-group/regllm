"""India: India Code, SEBI, RBI and IFSCA (your files only).

India Code (indiacode.gov.in) runs DSpace. Each section of a central Act is an
item in the ``SECTION`` collection whose metadata holds the section number
(``dc.identifier.section_number``), its heading (``dc.title``), its order in the
Act (``dc.identifier.order_number``) and its text as HTML
(``dc.identifier.section_page_note``).

The portal's copyright policy forbids copying, republishing and systematic
extraction without written permission, so regllm never contacts indiacode.gov.in
and reads saved DSpace discovery search responses (``.json``) supplied with
``--path`` (``user-files``).

SEBI, RBI and IFSCA material is read only from files the user supplies: SEBI
requires permission by email to reproduce, RBI's site blocks honest automated
clients (and allows only unmodified quotes with credit), and IFSCA reserves all
rights.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._util import (
    clean,
    html_to_text,
    read_json_file,
    user_files,
)
from regllm.sources.documents import DocumentSource

#: Redistribution position of India Code (docs/legal-positions.md).
POSITION = "user-files"
BASE = "https://indiacode.gov.in"
ATTRIBUTION = (
    "IndiaCode Portal, Legislative Department, Ministry of Law and Justice, Government of "
    "India, {url}. Supplied by the user; not for republication without the Legislative "
    "Department's written permission."
)
WARNING = (
    "India Code material was read from user-supplied files. The portal's policy forbids "
    "copying or republishing it without the Legislative Department's written permission; "
    "keep output derived from it inside your firm."
)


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


def parse_sections(
    items: list[dict[str, Any]],
    retrieved_at: str | None = None,
    *,
    text_ref: str | None = None,
) -> list[Provision]:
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
                text_ref=None if retrieved_at else text_ref,
                retrieved_at=retrieved_at,
                language="en",
                translation=False,
            )
        )
    return out


class IndiaCodeAdapter:
    """Sections of central Acts from user-supplied India Code JSON files; no network access."""

    name = "india-code"
    redistribution_warning = WARNING

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def provisions(self) -> Iterator[Provision]:
        root = self.path if self.path.is_dir() else self.path.parent
        files = user_files(self.path, (".json",))
        items: list[dict[str, Any]] = []
        for file in files:
            data = read_json_file(file)
            items.extend(search_items(data, str(file))[0])
        ref = files[0].relative_to(root).as_posix() if len(files) == 1 else self.path.name
        provs = parse_sections(items, text_ref=ref)
        if not provs:
            raise SourceError(f"India Code JSON at {self.path} contained no sections")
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
