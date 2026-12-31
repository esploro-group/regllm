"""Read internal interpretations and policies from local files."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

from regllm.errors import SchemaError, SourceError
from regllm.sources._util import PDF_HELP, user_files

SUPPORTED = (".md", ".txt", ".json", ".jsonl")


@dataclass(frozen=True)
class Interpretation:
    doc_id: str
    title: str
    kind: str
    owner: str
    issued: str
    reviewed: str | None
    status: str
    supersedes: str | None
    interprets: list[str]
    jurisdictions: list[str]
    text: str
    text_ref: str | None
    confidentiality: str
    position: str
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InternalDocumentsReader:
    """Read local Interpretation rows and bind them to a loaded provision corpus."""

    name = "internal"

    def __init__(self, root: str | Path, provisions: Iterable[Any]) -> None:
        self.root = Path(root)
        self.provisions = {p.provision_id: p for p in provisions}

    def interpretations(self) -> list[Interpretation]:
        try:
            files = user_files(self.root, SUPPORTED)
        except SourceError as exc:
            if self.root.is_dir():
                candidates = [
                    p for p in self.root.rglob("*")
                    if p.is_file() and not any(
                        part.startswith(".") for part in p.relative_to(self.root).parts
                    )
                ]
                if candidates and all(p.suffix.lower() == ".pdf" for p in candidates):
                    raise SourceError(f"{self.root} holds only PDF files. {PDF_HELP}") from exc
            raise

        self._referenced_text_files: set[Path] = set()
        parsed: list[tuple[Interpretation, Path]] = []
        deferred_text_errors: list[tuple[Path, SourceError]] = []
        for path in files:
            suffix = path.suffix.lower()
            try:
                if suffix in {".md", ".txt"}:
                    raw = path.read_text(encoding="utf-8-sig")
                    data, body = self._front_matter(path, raw)
                    if ("text" in data or "text_ref" in data) and body:
                        raise SourceError(
                            f"{path}: give interpretation text either as 'text:' "
                            "in the front matter or below it, not both"
                        )
                    if "text" not in data and "text_ref" not in data:
                        data["text"] = body
                    parsed.append((self._build(path, data, raw), path))
                elif suffix == ".json":
                    raw = path.read_text(encoding="utf-8-sig")
                    try:
                        loaded = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise SourceError(
                            f"{path}:{exc.lineno}: invalid JSON ({exc.msg})"
                        ) from exc
                    items = loaded if isinstance(loaded, list) else [loaded]
                    for index, data in enumerate(items, 1):
                        item_raw = json.dumps(
                            data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                        )
                        parsed.append((self._build(path, data, item_raw, index=index), path))
                else:
                    raw = path.read_text(encoding="utf-8-sig")
                    for line_no, line in enumerate(raw.splitlines(), 1):
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise SourceError(
                                f"{path}:{line_no}: invalid JSON ({exc.msg})"
                            ) from exc
                        parsed.append((self._build(path, data, line, line_no=line_no), path))
            except SourceError as exc:
                if suffix in {".md", ".txt"}:
                    deferred_text_errors.append((path, exc))
                else:
                    raise

        # A text_ref target is content, not a second interpretation document.
        for path, error in deferred_text_errors:
            if path.resolve() not in self._referenced_text_files:
                raise error
        rows: list[Interpretation] = []
        seen: dict[str, str] = {}
        for row, path in parsed:
            if path.resolve() in self._referenced_text_files:
                continue
            location = str(path)
            self._append(rows, seen, row, location)
        return rows

    @staticmethod
    def _append(
        rows: list[Interpretation], seen: dict[str, str],
        row: Interpretation, location: str,
    ) -> None:
        if row.doc_id in seen:
            raise SourceError(
                f"duplicate doc_id {row.doc_id!r} in {location} "
                f"(first seen in {seen[row.doc_id]})"
            )
        seen[row.doc_id] = location
        rows.append(row)

    @staticmethod
    def _front_matter(path: Path, raw: str) -> tuple[dict[str, Any], str]:
        if not raw.startswith("---\n"):
            raise SourceError(f"{path}: expected YAML front matter beginning with '---'")
        parts = raw.split("\n---", 1)
        if len(parts) != 2:
            raise SourceError(f"{path}: front matter starts with '---' but is never closed")
        try:
            data = yaml.safe_load(parts[0][3:]) or {}
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line = f":{mark.line + 2}" if mark else ""
            raise SourceError(f"{path}{line}: invalid YAML front matter: {exc}") from exc
        if not isinstance(data, dict):
            raise SourceError(f"{path}: front matter must be a mapping")
        body = parts[1].split("\n", 1)[1] if "\n" in parts[1] else ""
        return data, body.strip()

    def _resolve_text_ref(self, ref: str, path: Path) -> str:
        target = (path.parent / ref).resolve()
        if not target.is_relative_to(self.root.resolve()):
            raise SourceError(f"{path}: text_ref {ref!r} points outside {self.root}")
        if not target.is_file():
            raise SourceError(f"{path}: text_ref {ref!r} not found")
        self._referenced_text_files.add(target)
        try:
            return target.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            raise SourceError(f"{path}: could not read text_ref {ref!r}: {exc}") from exc

    def _build(
        self, path: Path, data: Any, raw: str, *,
        index: int | None = None, line_no: int | None = None,
    ) -> Interpretation:
        where = f"{path}:{line_no}" if line_no is not None else (
            f"{path} item {index}" if index is not None else str(path)
        )
        if not isinstance(data, dict):
            raise SourceError(f"{where}: each interpretation must be an object")
        required = (
            "doc_id", "title", "kind", "owner", "issued", "status",
            "interprets", "jurisdictions", "confidentiality",
        )
        allowed = set(required) | {"reviewed", "supersedes", "text", "text_ref"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise SourceError(f"{where}: unknown field(s): {', '.join(unknown)}")
        missing = [
            key for key in required
            if key not in data or data[key] is None or data[key] == ""
        ]
        if missing:
            raise SourceError(f"{where}: missing required field(s): {', '.join(missing)}")
        for field in ("doc_id", "title", "owner"):
            if not isinstance(data[field], str) or not data[field].strip():
                raise SourceError(f"{where}: {field} must be a non-empty string")
        valid_kinds = {"opinion", "policy", "memo", "decision"}
        if not isinstance(data["kind"], str) or data["kind"] not in valid_kinds:
            raise SourceError(f"{where}: kind must be opinion, policy, memo or decision")
        if not isinstance(data["status"], str) or data["status"] not in {"current", "superseded"}:
            raise SourceError(f"{where}: status must be current or superseded")
        for field in ("issued", "reviewed"):
            value = data.get(field)
            if value is not None and not isinstance(value, (str, date, datetime)):
                raise SourceError(f"{where}: {field} must be a date string or null")
        supersedes = data.get("supersedes")
        if supersedes is not None and (
            not isinstance(supersedes, str) or not supersedes.strip()
        ):
            raise SourceError(f"{where}: supersedes must be a non-empty string or null")

        interprets = data["interprets"]
        if not isinstance(interprets, list) or not interprets:
            raise SourceError(
                f"{where}: interprets must be a non-empty list of provision_id values"
            )
        if any(not isinstance(item, str) or not item.strip() for item in interprets):
            raise SourceError(f"{where}: interprets entries must be non-empty strings")
        if len(set(interprets)) != len(interprets):
            raise SourceError(f"{where}: interprets contains duplicate provision_id values")

        hashes: dict[str, str] = {}
        for provision_id in interprets:
            if provision_id not in self.provisions:
                raise SourceError(
                    f"{where}: interprets references unknown provision_id {provision_id!r}"
                )
            try:
                hashes[provision_id] = self.provisions[provision_id].content_hash
            except SchemaError as exc:
                raise SourceError(
                    f"{where}: cannot hash provision_id {provision_id!r}: {exc}"
                ) from exc

        jurisdictions = data["jurisdictions"]
        if not isinstance(jurisdictions, list) or not jurisdictions or not all(
            isinstance(item, str) and item.strip() for item in jurisdictions
        ):
            raise SourceError(f"{where}: jurisdictions must be a non-empty list of strings")
        confidentiality = data["confidentiality"]
        if not isinstance(confidentiality, str) or confidentiality not in {
            "internal", "restricted"
        }:
            raise SourceError(f"{where}: confidentiality must be internal or restricted")

        text_value, text_ref = data.get("text"), data.get("text_ref")
        if text_value is not None and text_ref is not None:
            raise SourceError(f"{where}: give either text or text_ref, not both")
        if text_ref is not None and (
            not isinstance(text_ref, str) or not text_ref.strip()
        ):
            raise SourceError(f"{where}: text_ref must be a non-empty string")
        if text_value is None and text_ref is not None:
            text_value = self._resolve_text_ref(text_ref, path)
        if not isinstance(text_value, str) or not text_value.strip():
            raise SourceError(f"{where}: interpretation needs non-empty text or text_ref")

        provenance: dict[str, Any] = {
            "file": path.relative_to(self.root).as_posix(),
            "sha256": f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}",
            "provision_hashes": hashes,
        }
        if line_no is not None:
            provenance["line"] = line_no
        if index is not None:
            provenance["index"] = index
        return Interpretation(
            doc_id=data["doc_id"], title=data["title"], kind=data["kind"],
            owner=data["owner"], issued=str(data["issued"]),
            reviewed=str(data["reviewed"]) if data.get("reviewed") is not None else None,
            status=data["status"], supersedes=supersedes, interprets=list(interprets),
            jurisdictions=list(jurisdictions), text=text_value.strip(), text_ref=text_ref,
            confidentiality=confidentiality, position="internal-only", provenance=provenance,
        )
