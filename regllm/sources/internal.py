"""Read a firm's internal interpretations and policies from local files.

This reader is deliberately local-only: it has no HTTP client and never opens
network connections. Input documents are fictional or firm-supplied material.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from regllm.errors import SourceError
from regllm.sources._util import PDF_HELP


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
    confidentiality: str
    position: str
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InternalDocumentsReader:
    """Read Interpretation rows from a directory and bind them to a corpus."""

    name = "internal"

    def __init__(self, root: str | Path, provisions: Iterable[Any]) -> None:
        self.root = Path(root)
        self.provisions = {p.provision_id: p for p in provisions}

    def interpretations(self) -> list[Interpretation]:
        if self.root.is_file() and self.root.suffix.lower() == ".pdf":
            raise SourceError(f"{self.root} is a PDF. {PDF_HELP}")
        if not self.root.is_dir():
            raise SourceError(f"internal source directory not found: {self.root}")
        files = sorted(p for p in self.root.rglob("*") if p.is_file() and not any(
            part.startswith(".") for part in p.relative_to(self.root).parts
        ))
        pdfs = [p for p in files if p.suffix.lower() == ".pdf"]
        if pdfs and not any(p.suffix.lower() in {".md", ".txt", ".json", ".jsonl"} for p in files):
            raise SourceError(f"{self.root} holds only PDF files. {PDF_HELP}")
        rows: list[Interpretation] = []
        for path in files:
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                raise SourceError(f"{path} is a PDF. {PDF_HELP}")
            if suffix not in {".md", ".txt", ".json", ".jsonl"}:
                continue
            raw = path.read_text(encoding="utf-8-sig")
            if suffix in {".md", ".txt"}:
                data, body = self._front_matter(path, raw)
                data.setdefault("text", body)
                rows.append(self._build(path, data, raw))
            elif suffix == ".json":
                try:
                    loaded = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise SourceError(f"{path}: invalid JSON ({exc.msg})") from exc
                for index, data in enumerate(loaded if isinstance(loaded, list) else [loaded], 1):
                    rows.append(self._build(path, data, raw, index=index))
            else:
                for line_no, line in enumerate(raw.splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise SourceError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
                    rows.append(self._build(path, data, raw, line_no=line_no))
        seen: set[str] = set()
        for row in rows:
            if row.doc_id in seen:
                raise SourceError(f"duplicate doc_id {row.doc_id!r}")
            seen.add(row.doc_id)
        return rows

    @staticmethod
    def _front_matter(path: Path, raw: str) -> tuple[dict[str, Any], str]:
        if not raw.startswith("---"):
            raise SourceError(f"{path}: expected YAML front matter beginning with '---'")
        parts = raw.split("\n---", 1)
        if len(parts) != 2:
            raise SourceError(f"{path}: front matter starts with '---' but is never closed")
        try:
            data = yaml.safe_load(parts[0][3:]) or {}
        except yaml.YAMLError as exc:
            raise SourceError(f"{path}: invalid YAML front matter: {exc}") from exc
        if not isinstance(data, dict):
            raise SourceError(f"{path}: front matter must be a mapping")
        body = parts[1].split("\n", 1)[1] if "\n" in parts[1] else ""
        return data, body.strip()

    def _build(
        self, path: Path, data: Any, raw: str, *,
        index: int | None = None, line_no: int | None = None,
    ) -> Interpretation:
        where = f"{path}:{line_no}" if line_no is not None else (f"{path} item {index}" if index else str(path))
        if not isinstance(data, dict):
            raise SourceError(f"{where}: each interpretation must be an object")
        required = ("doc_id", "title", "kind", "owner", "issued", "status", "interprets", "jurisdictions", "confidentiality")
        missing = [key for key in required if key not in data or data[key] is None or data[key] == ""]
        if missing:
            raise SourceError(f"{where}: missing required field(s): {', '.join(missing)}")
        interprets = data["interprets"]
        if not isinstance(interprets, list) or not interprets:
            raise SourceError(f"{where}: interprets must be a non-empty list of provision_id values")
        hashes: dict[str, str] = {}
        for provision_id in interprets:
            if not isinstance(provision_id, str) or provision_id not in self.provisions:
                raise SourceError(f"{where}: interprets references unknown provision_id {provision_id!r}")
            provision = self.provisions[provision_id]
            hashes[provision_id] = provision.content_hash
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SourceError(f"{where}: interpretation text must be non-empty")
        if not isinstance(data["jurisdictions"], list) or not all(isinstance(x, str) and x for x in data["jurisdictions"]):
            raise SourceError(f"{where}: jurisdictions must be a list of non-empty strings")
        if not isinstance(data["confidentiality"], str) or not data["confidentiality"].strip():
            raise SourceError(f"{where}: confidentiality must be a non-empty string")
        allowed = set(required) | {"reviewed", "supersedes", "text", "text_ref"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise SourceError(f"{where}: unknown field(s): {', '.join(unknown)}")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return Interpretation(
            doc_id=str(data["doc_id"]), title=str(data["title"]), kind=str(data["kind"]),
            owner=str(data["owner"]), issued=str(data["issued"]),
            reviewed=str(data["reviewed"]) if data.get("reviewed") is not None else None,
            status=str(data["status"]), supersedes=data.get("supersedes"),
            interprets=list(interprets), jurisdictions=list(data["jurisdictions"]),
            text=text.strip(), confidentiality=data["confidentiality"],
            position="internal-only",
            provenance={"file": path.relative_to(self.root).as_posix(), "sha256": f"sha256:{digest}", "provision_hashes": hashes},
        )
