"""Saudi Arabia: Bureau of Experts laws, SAMA and the Capital Market Authority.

The Copyright Law (Royal Decree M/41, Art. 4) excludes laws, decisions of
administrative bodies, official documents and their official translations, so
the words of a Saudi law are free to use. The portals are a separate matter
(docs/legal-positions.md):

* ``ksa-boe``: laws.boe.gov.sa could not be reached reliably and publishes no
  terms of use, so regllm reads copies you saved. With ``--law-text-ships``
  the law's own words are marked ``ships`` and the portal's headings and notes
  are stripped.
* ``sama``: the SAMA Rulebook's robots.txt bars all crawlers and its terms
  allow personal use only (the rulebook has no legal effect, and some
  translations are under review). Your files only.
* ``ksa-cma``: cma.gov.sa carries "© The Capital Market Authority" and allows
  copies for personal use or use within your company only. Your files only;
  convert PDFs to text yourself and pass them with ``--path``.

Arabic is the governing text; English versions are recorded as translations.
"""

from __future__ import annotations

import re

from regllm.sources.documents import DocumentSource

_KSA_LAW = (
    re.compile(r"^(?P<name>(?:The\s+)?[A-Z][A-Za-z ,'-]{2,80}?\b(?:Law|Regulations?|Rules))$"),
    re.compile(r"^(?P<name>(?:نظام|لائحة|اللائحة|قواعد)\s+[^:،.]{2,80})$"),
)

KSA_BOE = DocumentSource(
    name="ksa-boe",
    jurisdiction="SA",
    regulator="Bureau of Experts at the Council of Ministers",
    source_url="https://laws.boe.gov.sa/",
    attribution=(
        "{instrument}; Bureau of Experts at the Council of Ministers, unofficial translation; "
        "the governing text is the Arabic text. Supplied by the user."
    ),
    attribution_ar=(
        "{instrument}; Bureau of Experts at the Council of Ministers, Arabic text (the "
        "governing text). Supplied by the user."
    ),
    ships_attribution=(
        "{instrument}; Bureau of Experts at the Council of Ministers, unofficial translation; "
        "the governing text is the Arabic text."
    ),
    ships_attribution_ar=(
        "{instrument}; Bureau of Experts at the Council of Ministers, Arabic text (the "
        "governing text)."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "Saudi law text was read from your files and kept 'user-files'. Laws and their "
        "official translations are not protected (Copyright Law, Royal Decree M/41, Art. 4); "
        "pass --law-text-ships to mark them 'ships' and strip the portal's headings and notes."
    ),
    instrument_patterns=_KSA_LAW,
)

SAMA = DocumentSource(
    name="sama",
    jurisdiction="SA",
    regulator="SAMA",
    source_url="https://rulebook.sama.gov.sa/",
    attribution=(
        "Source: Saudi Central Bank (SAMA), www.sama.gov.sa, {url}. {instrument}, supplied by "
        "the user; SAMA's terms allow personal use only."
    ),
    position="user-files",
    official_languages=("ar",),
    warning=(
        "SAMA material was read from user-supplied files. SAMA's terms allow personal use "
        "only; keep output derived from it inside your firm."
    ),
    instrument_patterns=_KSA_LAW,
)

KSA_CMA = DocumentSource(
    name="ksa-cma",
    jurisdiction="SA",
    regulator="Capital Market Authority",
    source_url="https://cma.gov.sa/",
    attribution="© The Capital Market Authority. Source: {url}. Supplied by the user.",
    position="user-files",
    official_languages=("ar",),
    warning=(
        "Saudi Capital Market Authority material was read from user-supplied files. Its terms "
        "allow copies for personal use or use within your company only; keep output inside "
        "your firm."
    ),
    instrument_patterns=_KSA_LAW,
)
