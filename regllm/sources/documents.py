"""Document sources: regulation read from user-supplied files.

Many regulators publish their texts only as web pages or PDFs, with terms that
allow personal or in-firm use but not redistribution, or that forbid automated
access altogether (docs/legal-positions.md). Each such source is described by a
:class:`DocumentSource` (who issued it, how to attribute it, which language is
authoritative) and read by :class:`DocumentFilesAdapter`, which reads ``.txt``,
``.md`` or ``.html`` files the user obtained themselves and never touches the
network. It refuses PDFs: convert them to text yourself and pass the text with
``--path``.

The text is split into articles, rule references or numbered paragraphs by
:mod:`regllm.sources._split`, in English, Arabic or Japanese. The language is
detected from the script unless given, and every provision records whether it
is the authoritative text or a translation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources._split import split_units, strip_annotations, unit_citation
from regllm.sources._util import (
    PDF_HELP,
    ascii_digits,
    clean,
    detect_language,
    read_user_text,
    user_files,
)

SUFFIXES = (".txt", ".md", ".markdown", ".html", ".htm")


@dataclass(frozen=True)
class DocumentSource:
    """How to read and attribute one regulator's documents.

    ``attribution`` (and ``attribution_ar`` for Arabic text) may use
    ``{instrument}`` and ``{url}``. ``ships_attribution`` is set only for
    sources whose law text the user may mark as ``ships`` with
    ``--law-text-ships``. ``official_languages`` lists the authoritative
    languages; text in any other language is recorded as a translation.
    """

    name: str
    jurisdiction: str
    regulator: str
    source_url: str
    attribution: str
    position: str
    official_languages: tuple[str, ...]
    warning: str | None = None
    attribution_ar: str | None = None
    ships_attribution: str | None = None
    ships_attribution_ar: str | None = None
    latin_language: str = "en"
    instrument_patterns: tuple[re.Pattern[str], ...] = ()
    default_instrument: str | None = None
    paragraph_word: str = "paragraph"
    title_note: str = ""
    extra_help: str = ""

    def instrument_from(self, lines: list[str], fallback: str) -> str:
        for line in lines[:40]:
            probe = ascii_digits(line)
            for pattern in self.instrument_patterns:
                m = pattern.search(probe)
                if m:
                    return clean(line[m.start("name") : m.end("name")]).rstrip(" .,:;")
        return self.default_instrument or fallback

    def translation(self, language: str) -> bool | None:
        if not self.official_languages:
            return None
        return language not in self.official_languages


def provisions_from_text(
    spec: DocumentSource,
    text: str,
    where: str,
    *,
    instrument: str | None = None,
    language: str | None = None,
    law_text_ships: bool = False,
    source_url: str | None = None,
    retrieved_at: str | None = None,
    position: str | None = None,
) -> list[Provision]:
    """Split one document's text into provisions for ``spec``."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    lang = language or detect_language(text, spec.latin_language)
    name = instrument or spec.instrument_from(lines, Path(where).stem)
    if law_text_ships:
        text = strip_annotations(text)
    kind, units = split_units(text)
    if law_text_ships and kind != "article":
        raise SourceError(
            f"{where}: --law-text-ships needs the law's articles ('Article 5', 'المادة 5') "
            "so that only the law's own words are kept; none were found"
        )
    url = source_url or spec.source_url
    if law_text_ships:
        template = (spec.ships_attribution_ar if lang == "ar" else None) or spec.ships_attribution
    else:
        template = (spec.attribution_ar if lang == "ar" else None) or spec.attribution
    assert template is not None
    licence = template.format(instrument=name, url=url)
    out: list[Provision] = []
    seen: set[str] = set()
    for unit in units:
        pid = unit_citation(name, unit, lang, _paragraph_word(spec, name))
        if pid in seen:
            raise SourceError(
                f"{where}: {pid} appears more than once; if the file holds several "
                "instruments, split it into one file per instrument"
            )
        seen.add(pid)
        title = unit.heading or pid
        out.append(
            Provision(
                jurisdiction=spec.jurisdiction,
                regulator=spec.regulator,
                instrument=name,
                provision_id=pid,
                title=title + spec.title_note,
                source_url=url,
                source_licence=licence,
                position=position or ("ships" if law_text_ships else spec.position),
                text=unit.body,
                text_ref=None if retrieved_at else where,
                retrieved_at=retrieved_at,
                language=lang,
                translation=spec.translation(lang),
            )
        )
    return out


def _paragraph_word(spec: DocumentSource, instrument: str) -> str:
    return "regulation" if re.search(r"\bRegulations\b", instrument) else spec.paragraph_word


def _check_url(url: str | None) -> str | None:
    if url and not url.startswith(("https://", "http://")):
        raise SourceError(f"--url must be an http(s) address, got {url!r}")
    return url


class DocumentFilesAdapter:
    """Read one source's documents from files the user supplies; no network access."""

    def __init__(
        self,
        spec: DocumentSource,
        path: str | Path,
        *,
        instrument: str | None = None,
        language: str | None = None,
        law_text_ships: bool = False,
        source_url: str | None = None,
        parse: Callable[..., list[Provision]] | None = None,
    ) -> None:
        if law_text_ships and not spec.ships_attribution:
            raise SourceError(
                f"--law-text-ships applies only to uae-federal and ksa-boe, not {spec.name}"
            )
        self.spec = spec
        self.name = spec.name
        self.path = Path(path)
        self.instrument = instrument
        self.language = language
        self.law_text_ships = law_text_ships
        self.source_url = _check_url(source_url)
        self.parse = parse
        self.redistribution_warning = None if law_text_ships else spec.warning

    def provisions(self) -> Iterator[Provision]:
        root = self.path if self.path.is_dir() else self.path.parent
        pdfs = [self.path] if self.path.suffix.lower() == ".pdf" else []
        if self.path.is_dir():
            pdfs = sorted(self.path.rglob("*.pdf"))
            if pdfs and not any(
                p.suffix.lower() in SUFFIXES for p in self.path.rglob("*") if p.is_file()
            ):
                raise SourceError(f"{self.path} holds only PDF files. {PDF_HELP}")
        elif pdfs:
            raise SourceError(f"{self.path} is a PDF. {PDF_HELP}")
        seen: dict[str, Path] = {}
        found = False
        for file in user_files(self.path, SUFFIXES):
            rel = file.relative_to(root).as_posix()
            if self.parse is not None and file.suffix.lower() in (".html", ".htm"):
                raw = file.read_text(encoding="utf-8-sig", errors="replace")
                provs = self.parse(
                    raw,
                    rel,
                    url=self.source_url or self.spec.source_url,
                    retrieved_at=None,
                    instrument=self.instrument,
                    language=self.language,
                )
            else:
                provs = provisions_from_text(
                    self.spec,
                    read_user_text(file),
                    rel,
                    instrument=self.instrument,
                    language=self.language,
                    law_text_ships=self.law_text_ships,
                    source_url=self.source_url,
                )
            for prov in provs:
                if prov.provision_id in seen:
                    raise SourceError(
                        f"{file}: {prov.provision_id} already read from {seen[prov.provision_id]}"
                    )
                seen[prov.provision_id] = file
                found = True
                yield prov
        if not found:
            raise SourceError(
                f"no articles, rule references or numbered paragraphs found in {self.path}"
                + (f" ({self.spec.extra_help})" if self.spec.extra_help else "")
            )
