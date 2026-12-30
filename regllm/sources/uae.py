"""United Arab Emirates: federal laws, CBUAE, UAE CMA, VARA, DFSA, DIFC and ADGM.

Federal Decree-Law No. 38 of 2021 on copyright, Art. 3(2), excludes official
documents, "whatever their original language or the language into which they
are translated", such as the texts of laws and regulations. The words of a
federal law are therefore free to use. The portals that publish them are a
separate matter (docs/legal-positions.md):

* ``uae-federal``: uaelegislation.gov.ae blocks automated clients, so regllm
  reads copies you saved. With ``--law-text-ships`` the law's own words are
  marked ``ships``; the portal's headings, page furniture and amendment notes
  are stripped, since Art. 3 protects a compilation's own arrangement.
* ``cbuae``: the Central Bank Rulebook site refuses automated access and its
  documents forbid reproduction without written permission. Your files only.
* ``uae-cma``: the Capital Market Authority (formerly SCA, uaecma.gov.ae)
  allows viewing but not reproduction, and the official version is the signed
  original. Your files only; its regulations are mostly PDFs, which you convert
  to text yourself.
* ``vara``: the Dubai Virtual Assets Regulatory Authority rulebooks
  (rulebooks.vara.ae) allow personal, non-commercial copies only. Your files
  only.
* ``dfsa``, ``difc``, ``adgm``: the DIFC and ADGM are English common-law
  financial free zones. The DFSA Rulebook's robots.txt bars crawlers and its
  terms forbid storing the text in a retrieval system; DIFC's terms forbid
  storing its content; ADGM's terms ban text mining and scraping. Your files
  only.

Arabic is the authoritative language of federal and emirate legislation; an
English version is recorded as a translation (``translation: true``). In the
DIFC and ADGM, English is the official language.
"""

from __future__ import annotations

import re

from regllm.schema import Provision
from regllm.sources._util import (
    clean,
    detect_language,
    html_to_text,
    iter_blocks,
)
from regllm.sources.documents import DocumentSource


def _p(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


_UAE_LAW = (
    _p(
        r"(?P<name>Federal\s+(?:Decree[-\s]?)?Law\s+No\.?\s*\(?\d{1,3}\)?\s+of\s+\d{4})",
        re.IGNORECASE,
    ),
    _p(r"(?P<name>(?:مرسوم\s+ب)?قانون\s+اتحادي\s+رقم\s*\(?\s*\d{1,3}\s*\)?\s+لسنة\s+\d{4})"),
)

UAE_FEDERAL = DocumentSource(
    name="uae-federal",
    jurisdiction="AE",
    regulator="UAE Federal Government",
    source_url="https://uaelegislation.gov.ae/",
    attribution=(
        "{instrument}, unofficial English translation via uaelegislation.gov.ae; the Arabic "
        "text prevails. Supplied by the user."
    ),
    attribution_ar="{instrument}, Arabic text via uaelegislation.gov.ae. Supplied by the user.",
    ships_attribution=(
        "{instrument}, unofficial English translation via uaelegislation.gov.ae; the Arabic "
        "text prevails."
    ),
    ships_attribution_ar=(
        "{instrument}, Arabic text (the prevailing text) via uaelegislation.gov.ae."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "UAE federal law text was read from your files and kept 'user-files'. The law's own "
        "words are not protected (Federal Decree-Law No. 38 of 2021, Art. 3(2)); pass "
        "--law-text-ships to mark them 'ships' and strip the portal's headings and notes."
    ),
    instrument_patterns=_UAE_LAW,
)

CBUAE = DocumentSource(
    name="cbuae",
    jurisdiction="AE",
    regulator="CBUAE",
    source_url="https://rulebook.centralbank.ae/",
    attribution=(
        "Source: Central Bank of the UAE Rulebook (rulebook.centralbank.ae), {instrument}; "
        "the official text is in the UAE Official Gazette. Supplied by the user; do not "
        "redistribute without the Central Bank's written permission."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "Central Bank of the UAE material was read from user-supplied files. Its documents "
        "forbid reproduction without written permission; keep output inside your firm."
    ),
    instrument_patterns=(
        _p(r"^(?P<name>.{3,100}?\b(?:Regulations?|Standards?)(?:\s+for\s+.{3,80})?)$"),
        _p(r"(?P<name>Circular\s+No\.?\s*\(?\d{1,4}/\d{4}\)?)", re.IGNORECASE),
    ),
)

UAE_CMA = DocumentSource(
    name="uae-cma",
    jurisdiction="AE",
    regulator="UAE Capital Market Authority",
    source_url="https://www.uaecma.gov.ae/",
    attribution=(
        "Source: UAE Capital Market Authority (uaecma.gov.ae), {url}. The official version is "
        "the signed original. Supplied by the user."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "UAE Capital Market Authority material was read from user-supplied files. Its terms "
        "prohibit unauthorised reproduction; keep output derived from it inside your firm."
    ),
    instrument_patterns=(
        _p(
            r"(?P<name>(?:Chairman of the Authority's Board of Directors\s+)?Decision\s+No\.?\s*"
            r"\(?\d{1,4}(?:/R(?:\.T|\.M)?)?\)?\s+of\s+\d{4})",
            re.IGNORECASE,
        ),
        _p(
            r"(?P<name>قرار\s+(?:رئيس\s+مجلس\s+إدارة\s+الهيئة\s+)?رقم\s*\(?\s*\d{1,4}"
            r"(?:/ر\.م)?\s*\)?\s+لسنة\s+\d{4})"
        ),
    ),
)

DFSA = DocumentSource(
    name="dfsa",
    jurisdiction="AE",
    regulator="DFSA",
    source_url="https://dfsaen.thomsonreuters.com/",
    attribution=(
        "© Dubai Financial Services Authority. {instrument}, supplied by the user; not to be "
        "stored in a retrieval system or shared beyond short extracts without the DFSA's "
        "written permission."
    ),
    position="user-files",
    official_languages=("en",),
    warning=(
        "DFSA Rulebook material was read from user-supplied files. The DFSA's terms forbid "
        "storing it in any retrieval system without written permission; keep output inside "
        "your firm."
    ),
    default_instrument="DFSA Rulebook",
)

DIFC = DocumentSource(
    name="difc",
    jurisdiction="AE",
    regulator="DIFC",
    source_url="https://www.difc.com/business/laws-and-regulations",
    attribution="{instrument}, difc.com. Supplied by the user.",
    position="user-files",
    official_languages=("en",),
    warning=(
        "DIFC material was read from user-supplied files. The DIFC website's terms forbid "
        "storing its content electronically; keep output inside your firm."
    ),
    instrument_patterns=(
        _p(r"(?P<name>DIFC\s+Law\s+No\.?\s*\d{1,3}\s+of\s+\d{4})", re.IGNORECASE),
        _p(r"^(?P<name>[A-Z][\w ]{2,80}\bLaw(?:\s+\d{4})?)$"),
    ),
)

ADGM = DocumentSource(
    name="adgm",
    jurisdiction="AE",
    regulator="ADGM FSRA",
    source_url="https://www.adgm.com/legal-framework",
    attribution="© Abu Dhabi Global Market. {instrument}, supplied by the user.",
    position="user-files",
    official_languages=("en",),
    warning=(
        "ADGM material was read from user-supplied files. ADGM's terms ban text mining and "
        "automated querying of its content; keep output inside your firm."
    ),
    instrument_patterns=(
        _p(r"^(?P<name>[A-Z][\w ()]{2,100}\b(?:Regulations|Rules|Rulebook)(?:\s+\d{4})?)$"),
    ),
    default_instrument="ADGM",
)

# -------------------------------------------------------------------- VARA

VARA = DocumentSource(
    name="vara",
    jurisdiction="AE",
    regulator="VARA",
    source_url="https://rulebooks.vara.ae/",
    attribution=(
        "Source: Dubai Virtual Assets Regulatory Authority (VARA) Rulebooks, {url}. Supplied "
        "by the user."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "VARA rulebook material was read from user-supplied files. VARA's terms allow copies "
        "for personal, non-commercial use only; keep output derived from them inside your firm."
    ),
)

_VARA_RULE = re.compile(r"^(?P<num>\d{1,3})\.\s+(?=\S)")
_VARA_PART = re.compile(r"^Part\s+(?P<roman>[IVXLC]+)\b")
_VARA_LETTER = re.compile(r"^(?P<letter>[A-Z])\.\s+\S")


def _region(html: str, start: str, end: str) -> str:
    i = html.find(start)
    if i < 0:
        return ""
    j = html.find(end, i)
    return html[i : j if j > 0 else len(html)]


def parse_vara_page(
    html: str,
    where: str,
    *,
    url: str,
    retrieved_at: str | None = None,
    instrument: str | None = None,
    language: str | None = None,
) -> list[Provision]:
    """Numbered rules from one rulebooks.vara.ae page.

    The page body is the Drupal book node (``<article ... node--type-book``);
    its first line is the section heading (``A. Company Ownership Structure``)
    and its rules start with ``1.``, ``2.``, ... Lettered sub-items stay with
    their rule. The breadcrumb gives the rulebook and the Part, so rules are
    cited as VARA cites them: ``VARA Company Rulebook, Rule I.A.1``.
    """
    lang_attr = re.search(r"<html[^>]*\blang=\"([a-zA-Z]{2})", html)
    body = html_to_text(_region(html, "<article", "</article>"), wrap=True)
    crumbs = html_to_text(_region(html, 'class="breadcrumb', "</ol>"), wrap=True).splitlines()
    title_m = re.search(r"<title>(.*?)</title>", html, re.S)
    page_title = clean(title_m.group(1).split("|")[0]) if title_m else ""
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if not lines:
        return []
    section = lines[0] if not _VARA_RULE.match(lines[0]) else page_title
    book = instrument or next(
        (c for c in reversed(crumbs) if c.endswith("Rulebook") and c != "Rulebook"), ""
    )
    book = book or page_title or "Rulebook"
    if not book.startswith("VARA"):
        book = f"VARA {book}"
    part = next((m["roman"] for m in map(_VARA_PART.match, crumbs) if m), "")
    letter_m = _VARA_LETTER.match(section)
    letter = letter_m["letter"] if letter_m else ""
    lang = language or (lang_attr.group(1).lower() if lang_attr else detect_language(body))
    prefix = ".".join(x for x in (part, letter) if x)
    licence = VARA.attribution.format(url=url, instrument=book)
    out: list[Provision] = []
    seen: set[str] = set()
    for m, text in iter_blocks(lines[1:], _VARA_RULE):
        text = text.strip()
        if not text:
            continue
        num = m["num"]
        pid = f"{book}, Rule {prefix}.{num}" if prefix else f"{book}, {section}, rule {num}"
        if pid in seen:
            continue
        seen.add(pid)
        out.append(
            Provision(
                jurisdiction="AE",
                regulator="VARA",
                instrument=book,
                provision_id=pid,
                title=section,
                source_url=url,
                source_licence=licence,
                position=VARA.position,
                text=text,
                text_ref=None if retrieved_at else where,
                retrieved_at=retrieved_at,
                language=lang,
                translation=VARA.translation(lang),
            )
        )
    return out
