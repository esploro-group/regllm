"""Deterministic, no-LLM record generation.

Every record is built only from the provision's own sentences: the reference
answer quotes or restates source text and names the citation, so it can be
checked against the source without a model. Nothing here calls a network
service, and the same input always produces the same output.

Templates
---------
``requirement_qa``   "What does <citation> require?" answered with the
                     provision's obligation sentences (task ``qa``).
``definition``       "Under <citation>, what does <term> mean?" answered with
                     the defining sentence (task ``definition``).
``compliance_check`` "Does <citation> say the following?" with a Yes item (the
                     verbatim obligation) and a No item (the same sentence with
                     its obligation flipped), each referencing the cited
                     sentence (task ``compliance_check``).
``comparison``       Compare neighbouring provisions in the same instrument
                     (task ``comparison``). Ask what they "require" if both state
                     obligations, "provide" if neither does, or "say" if only one does.
``xj_compare``       Compare two linked provisions on the crosswalk topic
                     (task ``comparison``). Requires ``--crosswalk`` and quotes
                     both provisions.
``xj_gap``           Ask whether the target jurisdiction has an equivalent
                     for a ``no-equivalent`` link (task ``qa``). Requires
                     ``--crosswalk`` and quotes both linked provisions.
``firm_position``    "Under <provision>, what is our firm's position on <topic>?"
                     answered by quoting the internal document's Conclusion and
                     naming both the provision and ``doc_id`` (task ``qa``).
``firm_reasoning``   "Why does the firm read <provision> this way?" answered by
                     quoting the internal document's Reasoning section and
                     naming both citations (task ``qa``).
``superseded_check`` "Is <doc_id> still the firm's current position?" Yes/No
                     from ``status`` / ``supersedes`` (task ``compliance_check``).

The question wording is English. For provisions in another language (Arabic,
Portuguese, Japanese) the English obligation and definition patterns do not
apply, so ``definition`` and ``compliance_check`` produce nothing and
``requirement_qa`` / ``comparison`` quote the provision's first sentences.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from regllm.crosswalk import Crosswalk
from regllm.schema import INTERNAL_POSITION, Interpretation, Provision, Record, make_record_id
from regllm.text import (
    find_definitions,
    negate_obligation,
    obligation_sentences,
    split_sentences,
)

TEMPLATE_VERSION = 1

SYSTEM_PROMPT = (
    "You are a financial regulation assistant. Answer only from the cited provision, "
    "quote the operative text where it matters, and always name the citation."
)

ALL_TEMPLATES = (
    "requirement_qa",
    "definition",
    "compliance_check",
    "comparison",
    "xj_compare",
    "xj_gap",
    "firm_position",
    "firm_reasoning",
    "superseded_check",
)


@dataclass(frozen=True)
class TemplateConfig:
    """Options for deterministic generation.

    ``include_context`` puts the provision text in the user prompt (open-book);
    set it to ``False`` for closed-book items. ``max_items_per_template`` limits
    definitions and obligation sentences per provision. Each obligation yields
    a Yes check and, if it can be flipped, a No check.
    """

    templates: Sequence[str] = ALL_TEMPLATES
    include_context: bool = True
    max_items_per_template: int = 3


def _label(p: Provision) -> str:
    return f"{p.citation} ({p.title})"


def _context_block(p: Provision) -> str:
    return f"Provision text ({p.citation}, {p.instrument}):\n{p.text}"


def _quote(text: str) -> str:
    return f"“{text}”"


class TemplateGenerator:
    """Turns provisions into records using fixed templates only."""

    def __init__(
        self,
        config: TemplateConfig | None = None,
        *,
        crosswalk: Crosswalk | None = None,
        interpretations: Iterable[Interpretation] = (),
    ) -> None:
        self.crosswalk = crosswalk
        self._interpretations = tuple(interpretations)
        self.config = config or TemplateConfig()
        limit = self.config.max_items_per_template
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(
                f"max_items_per_template must be an integer of at least 1, got {limit!r}"
            )
        unknown = set(self.config.templates) - set(ALL_TEMPLATES)
        if unknown:
            raise ValueError(
                f"unknown template(s): {', '.join(sorted(unknown))}; "
                f"choose from {', '.join(ALL_TEMPLATES)}"
            )
        if not self.config.templates:
            raise ValueError("at least one template is required")

    # ---------------------------------------------------------------- public

    def generate(self, provisions: Iterable[Provision]) -> list[Record]:
        provs = list(provisions)
        records: list[Record] = []
        for prov in provs:
            if "requirement_qa" in self.config.templates:
                records.extend(self.requirement_qa(prov))
            if "definition" in self.config.templates:
                records.extend(self.definitions(prov))
            if "compliance_check" in self.config.templates:
                records.extend(self.compliance_checks(prov))
        if "comparison" in self.config.templates:
            for a, b in _neighbour_pairs(provs):
                records.extend(self.comparison(a, b))
        if self.crosswalk is not None:
            records.extend(self._crosswalk_records(provs, self.crosswalk))
        if self._interpretations:
            records.extend(self._interpretation_records(provs, self._interpretations))
        return _dedupe(records)

    # ------------------------------------------------------------- templates

    def _crosswalk_records(self, provs: list[Provision], crosswalk: Crosswalk) -> Iterable[Record]:
        """Use validated links in file order, keeping the source first for directional relations."""
        by_id = {p.citation: p for p in provs}
        for link in crosswalk.links:
            gap = link.relation == "no-equivalent"
            template = "xj_gap" if gap else "xj_compare"
            if template not in self.config.templates:
                continue
            a = by_id[link.source_provision_id]
            b = by_id[link.target_provision_id]
            if gap:
                question = (
                    f"Does {b.jurisdiction} have an equivalent of {a.citation} ({a.jurisdiction})?"
                )
            else:
                question = (
                    f"How does {a.citation} ({a.jurisdiction}) compare with "
                    f"{b.citation} ({b.jurisdiction}) on {crosswalk.topic}?"
                )
            if self.config.include_context:
                question = f"{_context_block(a)}\n\n{_context_block(b)}\n\n{question}"
            reference = (
                f"Crosswalk ({a.citation} → {b.citation}): {link.relation}. {link.note}\n\n"
                f"{a.citation}: {_quote(a.text)}\n\n{b.citation}: {_quote(b.text)}"
            )
            yield self._make(
                [a, b],
                "qa" if gap else "comparison",
                template,
                question,
                reference,
                difficulty=3,
                extra={"jurisdictions": sorted([a.jurisdiction, b.jurisdiction])},
            )

    def requirement_qa(self, p: Provision) -> list[Record]:
        obligations = obligation_sentences(p.text or "", p.language)
        if obligations:
            verb, ask = "requires the following", "require"
            body = obligations
        else:
            # Not every provision states an obligation; describe what it says.
            verb, ask = "provides as follows", "provide"
            body = split_sentences(p.text or "")[:3]
        if not body:
            return []
        question = f"What does {_label(p)} {ask}?"
        lines = "\n".join(f"- {_quote(s)}" for s in body)
        reference = f"{p.citation} {verb}:\n{lines}"
        return [self._record(p, "qa", "requirement_qa", question, reference, difficulty=2)]

    def definitions(self, p: Provision) -> list[Record]:
        out = []
        for d in find_definitions(p.text or "", p.language)[: self.config.max_items_per_template]:
            question = f"Under {p.citation}, what does the term “{d.term}” mean?"
            reference = f"{p.citation} defines it as follows: {_quote(d.sentence)}"
            out.append(
                self._record(
                    p,
                    "definition",
                    "definition",
                    question,
                    reference,
                    difficulty=1,
                    extra={"term": d.term},
                )
            )
        return out

    def compliance_checks(self, p: Provision) -> list[Record]:
        out = []
        limit = self.config.max_items_per_template
        for sentence in obligation_sentences(p.text or "", p.language)[:limit]:
            flipped = negate_obligation(sentence)
            items = [("yes", sentence)]
            if flipped and flipped != sentence:
                items.append(("no", flipped))
            for label, statement in items:
                question = (
                    f"Does {_label(p)} contain the following requirement? Answer Yes or No, "
                    f"then quote the text of {p.citation} that supports your answer.\n\n"
                    f"Statement: {_quote(statement)}"
                )
                if label == "yes":
                    reference = f"Yes. {p.citation} states: {_quote(sentence)}"
                else:
                    reference = (
                        f"No. The statement reverses the requirement. "
                        f"{p.citation} states: {_quote(sentence)}"
                    )
                out.append(
                    self._record(
                        p,
                        "compliance_check",
                        "compliance_check",
                        question,
                        reference,
                        difficulty=2,
                        extra={"expected": label},
                    )
                )
        return out

    def comparison(self, a: Provision, b: Provision) -> list[Record]:
        a_obligations = obligation_sentences(a.text or "", a.language)
        b_obligations = obligation_sentences(b.text or "", b.language)
        a_body = a_obligations or split_sentences(a.text or "")[:2]
        b_body = b_obligations or split_sentences(b.text or "")[:2]
        if not a_body or not b_body:
            return []
        if a_obligations and b_obligations:
            verb = "require"
        elif a_obligations or b_obligations:
            verb = "say"
        else:
            verb = "provide"
        question = f"Compare what {_label(a)} and {_label(b)} {verb}."
        reference = (
            f"{a.citation} ({a.title}):\n"
            + "\n".join(f"- {_quote(s)}" for s in a_body)
            + f"\n\n{b.citation} ({b.title}):\n"
            + "\n".join(f"- {_quote(s)}" for s in b_body)
        )
        user = question
        if self.config.include_context:
            user = f"{_context_block(a)}\n\n{_context_block(b)}\n\n{question}"
        return [self._make([a, b], "comparison", "comparison", user, reference, difficulty=3)]

    # --------------------------------------------------------------- helpers

    def _record(
        self,
        p: Provision,
        task: str,
        template: str,
        question: str,
        reference: str,
        difficulty: int,
        extra: dict | None = None,
    ) -> Record:
        user = f"{_context_block(p)}\n\n{question}" if self.config.include_context else question
        return self._make([p], task, template, user, reference, difficulty, extra)

    def _interpretation_records(
        self, provs: list[Provision], interpretations: Sequence[Interpretation]
    ) -> Iterable[Record]:
        """Pair provisions with internal Interpretation documents deterministically."""
        by_id = {p.citation: p for p in provs}
        superseded_by: dict[str, str] = {
            interp.supersedes: interp.doc_id
            for interp in interpretations
            if interp.status == "current" and interp.supersedes
        }
        want_pos = "firm_position" in self.config.templates
        want_reason = "firm_reasoning" in self.config.templates
        want_super = "superseded_check" in self.config.templates
        if not (want_pos or want_reason or want_super):
            return

        for interp in interpretations:
            conclusion = _extract_section(interp.text, "Conclusion")
            reasoning = _extract_section(interp.text, "Reasoning")
            for pid in interp.interprets:
                prov = by_id.get(pid)
                if prov is None:
                    continue
                if want_pos and interp.status == "current" and conclusion:
                    yield self._build_internal_record(
                        prov=prov,
                        interp=interp,
                        task="qa",
                        template="firm_position",
                        question=(
                            f"Under {prov.citation}, what is our firm's position on {interp.title}?"
                        ),
                        reference=(
                            f"Under {prov.citation} (per {interp.doc_id}), {_quote(conclusion)}"
                        ),
                        difficulty=2,
                    )
                if want_reason and interp.status == "current" and reasoning:
                    yield self._build_internal_record(
                        prov=prov,
                        interp=interp,
                        task="qa",
                        template="firm_reasoning",
                        question=f"Why does the firm read {prov.citation} this way?",
                        reference=(
                            f"Under {prov.citation} (per {interp.doc_id}), {_quote(reasoning)}"
                        ),
                        difficulty=3,
                    )
                if want_super:
                    snippet_src = conclusion or interp.text
                    snippet = (split_sentences(snippet_src) or [snippet_src.strip()])[0]
                    if interp.status == "current":
                        ref = (
                            f"Yes. {interp.doc_id} is current under {prov.citation}: "
                            f"{_quote(snippet)}"
                        )
                        expected = "yes"
                    else:
                        replacement = superseded_by.get(interp.doc_id)
                        suffix = f" by {replacement}" if replacement else ""
                        ref = (
                            f"No. {interp.doc_id} is superseded{suffix} under "
                            f"{prov.citation}: {_quote(snippet)}"
                        )
                        expected = "no"
                    yield self._build_internal_record(
                        prov=prov,
                        interp=interp,
                        task="compliance_check",
                        template="superseded_check",
                        question=f"Is {interp.doc_id} still the firm's current position?",
                        reference=ref,
                        difficulty=2,
                        extra={"labels": ["yes", "no"], "expected_label": expected},
                    )

    def _build_internal_record(
        self,
        *,
        prov: Provision,
        interp: Interpretation,
        task: str,
        template: str,
        question: str,
        reference: str,
        difficulty: int,
        extra: dict | None = None,
    ) -> Record:
        user = f"{_context_block(prov)}\n\n{question}" if self.config.include_context else question
        citations = [prov.citation, interp.doc_id]
        provenance = {prov.citation: prov.content_hash, interp.doc_id: interp.content_hash}
        metadata = {
            "template": template,
            "template_version": TEMPLATE_VERSION,
            "position": INTERNAL_POSITION,
            "doc_id": interp.doc_id,
            "interpretations": [interp.doc_id],
            "confidentiality": interp.confidentiality,
            "jurisdiction": prov.jurisdiction,
            "regulator": prov.regulator,
            "instrument": prov.instrument,
            "context": "open_book" if self.config.include_context else "closed_book",
            "source_urls": [prov.source_url],
            **(extra or {}),
        }
        record = Record(
            id=make_record_id(task, citations, user + "\n" + reference),
            task=task,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            reference=reference,
            citations=citations,
            provenance=provenance,
            generator="template",
            difficulty=difficulty,
            metadata=metadata,
        )
        record.validate()
        return record

    def _make(
        self,
        provs: list[Provision],
        task: str,
        template: str,
        user: str,
        reference: str,
        difficulty: int,
        extra: dict | None = None,
    ) -> Record:
        citations = [p.citation for p in provs]
        metadata = {
            "template": template,
            "template_version": TEMPLATE_VERSION,
            "jurisdiction": provs[0].jurisdiction,
            "regulator": provs[0].regulator,
            "instrument": provs[0].instrument,
            "context": "open_book" if self.config.include_context else "closed_book",
            "source_urls": [p.source_url for p in provs],
            **(extra or {}),
        }
        record = Record(
            id=make_record_id(task, citations, user + "\n" + reference),
            task=task,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            reference=reference,
            citations=citations,
            provenance={p.citation: p.content_hash for p in provs},
            generator="template",
            difficulty=difficulty,
            metadata=metadata,
        )
        record.validate()
        return record


def _neighbour_pairs(provs: list[Provision]) -> list[tuple[Provision, Provision]]:
    """Adjacent provisions (in source order) that share an instrument."""
    by_instrument: dict[tuple[str, str], list[Provision]] = {}
    for p in provs:
        by_instrument.setdefault((p.jurisdiction, p.instrument), []).append(p)
    pairs = []
    for group in by_instrument.values():
        pairs.extend(zip(group, group[1:], strict=False))
    return pairs


def _extract_section(text: str, heading: str) -> str | None:
    """Return the body under ``## <heading>`` up to the next ``##`` heading or EOF."""
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*$\n(.*?)(?=^##\s+|\Z)",
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    match = pattern.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


def _dedupe(records: list[Record]) -> list[Record]:
    seen: set[str] = set()
    out = []
    for r in records:
        if r.id not in seen:
            seen.add(r.id)
            out.append(r)
    return out
