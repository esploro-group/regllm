# Internal documents: design note

Status: **proposed** (issue #49, part of epic #47). Nothing in this note is
built yet. It records the decisions the other #47 issues build on. Where it
proposes a flag or file name that no issue has named, it says so.

## What this is

Your firm doesn't only follow the rule text. It also writes down how it reads
the rules: legal opinions, compliance memos, policy notes and "we decided X
because Y" records. This note describes how regllm will read those documents
from a folder on your own machine, keep each one tied to the rules it
interprets, and build training and test records that cite both the rule and
your document.

Four promises hold throughout:

- **Nothing leaves your machine unless you say so.** regllm reads internal
  documents from local files only, sends nothing to any server, and refuses to
  export them or pass them to a model unless you add an explicit flag.
- **The rule stays the anchor.** Every internal document must name at least
  one provision it interprets, and that provision must be in the corpus you
  loaded.
- **Stale reasoning is caught.** regllm stores a fingerprint (a hash) of each
  rule as it was when it read your document. If the rule text later changes,
  `regllm validate` reports every document that relied on the old wording.
- **No real firm content in this repository.** Examples and tests use a
  fictional firm, "Example Firm", and fictional rules.

Nothing regllm produces is legal advice.

## Contents

1. [The row type: `Interpretation`](#1-the-row-type-interpretation)
2. [The position: `internal-only`](#2-the-position-internal-only)
3. [Hashing and staleness](#3-hashing-and-staleness)
4. [Schema version](#4-schema-version)
5. [Out of scope](#5-out-of-scope)
6. [How the other #47 issues change](#how-the-other-47-issues-change)
7. [Differences from draft PR #279](#differences-from-draft-pr-279)
8. [Open questions for the maintainer](#open-questions-for-the-maintainer)

## 1. The row type: `Interpretation`

Internal documents get their own row type, `Interpretation`, defined in
`regllm/schema.py` next to `Provision`. A `Provision` is a piece of
regulation. An `Interpretation` is your firm's reading of one or more
provisions. Keeping them apart means no existing code mistakes a memo for a
rule.

### Writing a document

A document is a `.md` or `.txt` file with YAML front matter, the same layout
as a [local provision file](your-own-files.md). `.json` (one object or a list)
and `.jsonl` (one object per line) are also accepted. This fictional example
interprets NCR 4.1 from the fictional rules in
[docs/demos/fictional-rules](demos/fictional-rules/):

```markdown
---
doc_id: exf-op-2026-014
title: Acknowledging complaints received by email
kind: opinion
owner: Compliance Advisory
issued: "2026-11-02"
reviewed: "2026-12-01"
status: current
supersedes: exf-op-2025-031
interprets:
  - NCR 4.1
jurisdictions:
  - ZZ
confidentiality: internal
---
Fictional example: Example Firm is not a real firm and this is not a real opinion.

## Conclusion

A complaint that arrives by email starts the five-business-day period on the
day it reaches any monitored inbox, not the day the complaints team logs it.

## Reasoning

NCR 4.1 counts from "receiving" the complaint, and the firm receives an email
when it reaches a mailbox the firm monitors.
```

The `## Conclusion` and `## Reasoning` headings are how a document marks its
sections for the templates in #52 (see [#52](#52-templates)). They are
optional; without them a document is still read, but the templates that need
a section skip it.

### Fields

| Field | Required | Rule |
| --- | --- | --- |
| `doc_id` | yes | Your firm's id for the document. Letters, digits and `.`, `_`, `:`, `-`, starting with a letter or digit (proposed pattern). Unique across all documents read, and must not equal any `provision_id` in the loaded corpus, because records cite both kinds of id side by side. |
| `title` | yes | Short title. |
| `kind` | yes | `opinion`, `policy`, `memo` or `decision`. |
| `owner` | yes | The team that owns the document, for example `Compliance Advisory`. Never a person's name by default: examples, fixtures and templates use team names. regllm cannot tell a team from a person, so this is a rule for authors rather than a check; run redaction (#57) if a person's name might appear. |
| `issued` | yes | Date the document was issued, `YYYY-MM-DD`. An unquoted YAML date is accepted and stored as text, as `retrieved_at` already is for provisions. |
| `reviewed` | no | Date of the last review, `YYYY-MM-DD`, not earlier than `issued`. |
| `status` | yes | `current` or `superseded`. |
| `supersedes` | no | The `doc_id` of the document this one replaces, or null. It must name a document read in the same run, and that document's `status` must be `superseded`. |
| `interprets` | yes | List of `provision_id` values, at least one, no duplicates. Each must be in the loaded corpus, spelled exactly as the corpus spells it. |
| `jurisdictions` | yes | List of jurisdiction codes, checked with the same rule as `Provision.jurisdiction` (upper case, 2 to 8 letters). It must include the jurisdiction of every provision in `interprets`. |
| `text` / `text_ref` | one of them | The document text. In a `.md` or `.txt` file the body after the front matter is the text; giving `text` as well is an error. `text_ref` is a path to a text file, relative to the referring file and inside the source folder, resolved the way `regllm/sources/local.py` resolves it for provisions. |
| `confidentiality` | yes, no default | `internal` or `restricted`. A file without it fails with an error that names the file. In this design both values get exactly the same guards; the value is kept on the row and copied into record metadata so your firm can filter on it. |
| `position` | set by regllm | Always `internal-only`. A file that sets it is rejected as having an unknown field. |
| `provenance` | set by regllm | See below. A file that sets it is rejected as having an unknown field. |

Any other field is rejected with an error naming the file, the line where
regllm can find it, and the field name. Errors never quote field values other
than `doc_id` and `provision_id`.

### Provenance

regllm fills `provenance` when it reads the file:

| Key | Meaning |
| --- | --- |
| `file` | Path of the file relative to the folder passed in, with `/` separators, for example `opinions/exf-op-2026-014.md`. |
| `line` | `.jsonl` only: the 1-based line the row came from. |
| `index` | `.json` list only: the 1-based position of the item. |
| `sha256` | Hash of the exact bytes the row came from: the whole file for `.md`, `.txt` and a `.json` file holding one object; the line's bytes without its line ending for `.jsonl`; for an item of a `.json` list, the item written as compact JSON with sorted keys (`json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`, UTF-8). For a whole file you can check it with `sha256sum`. |
| `provision_hashes` | One entry per provision in `interprets`, keyed by `provision_id` exactly as it appears in the loaded corpus. Each value is that provision's `content_hash` in the corpus at the moment regllm read the document. Nothing is computed "as of the issue date": regllm cannot see older versions of a rule. |
| `redaction` | Only when redaction ran (#57): the metadata the redactor returns, for example `{"redaction": "regulus", "regulus_version": "..."}`. |

All hashes use the repository's existing string form, `sha256:` followed by
64 lower-case hex digits. Provision hashes come from `Provision.content_hash`,
which is `text_hash()` in `regllm/schema.py`: SHA-256 of the text after NFC
normalisation and whitespace collapsing. `Interpretation` gets the same
`content_hash` property over its own `text`. The two document hashes answer
different questions:

- `provenance.sha256` identifies the exact file version. Any edit, including
  a change of `status` or a new blank line, changes it.
- `content_hash` identifies the words. It changes only when the text does,
  and it is the value records store for the document (see [#52](#52-templates)).

### What a loaded row looks like

The build writes every row it read to `interpretations.jsonl` in the output
folder (proposed name), next to `provisions.jsonl`:

```json
{
  "doc_id": "exf-op-2026-014",
  "title": "Acknowledging complaints received by email",
  "kind": "opinion",
  "owner": "Compliance Advisory",
  "issued": "2026-11-02",
  "reviewed": "2026-12-01",
  "status": "current",
  "supersedes": "exf-op-2025-031",
  "interprets": ["NCR 4.1"],
  "jurisdictions": ["ZZ"],
  "text": "Fictional example: ...",
  "text_ref": null,
  "confidentiality": "internal",
  "position": "internal-only",
  "provenance": {
    "file": "opinions/exf-op-2026-014.md",
    "sha256": "sha256:<64 hex digits of the file>",
    "provision_hashes": {
      "NCR 4.1": "sha256:0121513dc79a9d0eb951cc5fa4c4db34e4e073916d33d1906ac674b35ea006c4"
    }
  }
}
```

The NCR 4.1 hash is the real `content_hash` of the fictional rule, the same
value [demo 2](demos/02-your-own-regulation-files.md) shows. The row holds the
document text, so `interpretations.jsonl` is as private as the documents
themselves. No export copies it.

### How a build reads documents

Proposed command:

```bash
regllm build docs/demos/fictional-rules --internal firm-docs/ -o out/
```

- `--internal DIR` (proposed name) points at the folder of documents. The
  reader runs after the provisions are loaded, because it checks every
  `interprets` entry against them.
- Issue #50 calls this `--source internal`. This note proposes a separate
  option instead, for three reasons. `--source` takes exactly one name, so a
  firm could not combine `--source ecfr` with its own documents in one build.
  Every `--source` produces provisions and also works with `regllm fetch`,
  which writes provisions; internal documents are neither. And the reader
  needs the corpus first.
- Files are found with `regllm.sources._util.user_files()`, so hidden folders
  and README files are skipped and an empty folder fails clearly.
- PDFs are refused with the same help text (`PDF_HELP`) as the other
  file-based sources: a PDF named directly is refused, and a folder holding
  only PDFs gets the "holds only PDF files" message.
- The reader module never imports `regllm.sources.http` and never builds an
  `HttpClient`. That is how the `fca` and `mas` adapters stay offline: they read
  only files you supply and contain no network code. The reader does not
  depend on `--offline`; it has no way to connect.

## 2. The position: `internal-only`

regllm labels every provision and record with a redistribution position
(`regllm/schema.py`, `POSITIONS`, explained in
[legal-positions.md](legal-positions.md)). Today there are three, from least
to most restrictive: `ships`, `fetch-for-user`, `user-files`. This design adds
a fourth, `internal-only`, at the strict end:

```python
POSITIONS = ("ships", "fetch-for-user", "user-files", "internal-only")
```

`user-files` means "text you obtained yourself; keep it inside the firm".
`internal-only` means "your firm's own confidential reasoning; keep it inside
the firm, and regllm will not write it anywhere but your build folder or pass
it to a model unless you ask".

How a record gets it:

- Every `Interpretation` has `position: internal-only`.
- A record that cites any `doc_id` is `internal-only`. The build already gives
  each record the strictest position of what it cites (`strictest_position` in
  `regllm/pipeline.py`); `doc_id` citations count as `internal-only` there.
- A provision may also be marked `internal-only` in its own file (for example
  a firm's internal rulebook loaded as provisions). It then behaves exactly
  like the documents above.
- `record_position()` today turns any value it doesn't know into `user-files`.
  It changes to treat an unknown value as `internal-only`, the strictest, as
  `strictest_position` already documents for unknown values. A missing value
  still means `user-files`, so existing records are unaffected.

### The flags

Both names come from issue #54.

- `regllm export --include-internal`: lets an export write `internal-only`
  records.
- `regllm build --allow-internal-to-model`: lets the model step run when the
  build has loaded internal material. #54 attaches this to
  `regllm generate --llm`, which does not exist; the model step is
  `regllm build --llm-model`, so the flag belongs on `build`.

Without a flag the command stops with an error before it writes or sends
anything. It never quietly drops the internal records and carries on.

### What every command does with `internal-only` records

| Command or code path | What it does today | With `internal-only` records (default) | With the opt-in flag | Leaves the machine? |
| --- | --- | --- | --- | --- |
| `regllm fetch` | Fetches provisions from a named source | Not involved: it never reads internal documents | (no flag) | No internal material |
| `regllm build` with templates | Reads provisions, writes `records.jsonl`, `provisions.jsonl` and, when needed, `rejected.jsonl` and `crosswalk.json` to `-o` | With `--internal DIR`: also writes `interpretations.jsonl`; records citing a document are `internal-only` and `schema_version` 2. The existing warning about records that are not `ships` counts them. Nothing else changes | (no flag) | No. Local files only |
| `regllm build --records-from DIR` | Imports finished records, checks citations against the corpus | Imported records that cite a `doc_id` need `--internal` with that document, then become `internal-only` and version 2 | (no flag) | No |
| `regllm build --llm-model` (the model step, `regllm/generate/llm.py`) | Sends each provision's text to the named model through `litellm` | Refuses to start if the build loaded any internal document or `internal-only` provision. No model call is made | `--allow-internal-to-model`: before the first call, prints the model name and the API base URL when one is configured, and says internal material will be sent. Today's generator sends provision text only, so the text of `internal-only` provisions is what would go out; no template in this design sends document text to the model | Only with the flag, and only to the model you name |
| `regllm validate` | Runs checks locally and prints `FAIL <record id> [<check>] <detail>` | Same checks, plus the staleness checks in [section 3](#3-hashing-and-staleness). For an `internal-only` record, any detail that would quote text (the `no_placeholders` and `schema` checks quote it today) is replaced by `details withheld for an internal-only record; see rejected.jsonl` (proposed wording). Lines name the record id, the check and the `doc_id` | (no flag) | No |
| `regllm stats` | Prints counts | `by_position` shows `internal-only=N`. Counts only, never text | (no flag) | No |
| `regllm eval` | Scores a predictions file against the records with `regllm.graders.grade` | Scores them the same way; prints scores and counts only | (no flag) | No |
| `regllm export --to TARGET` (every target, table below) | Writes the target's files and `README.md` into `-o` | Refuses if any record in the selected split is `internal-only`, naming how many and the flag. The check lives in `regllm.export.export()`, so Python callers meet it too (as an `include_internal=False` argument) | `--include-internal`: writes the files; the first line of the export's `README.md` says the files contain the firm's internal material and must stay in the firm's own environment | Never by itself: regllm writes local files. You upload them |
| `provenance.jsonl` (export sidecar, `regllm/export/base.py`) | One line per exported row: file, line, regllm id, task, split, citations, hashes, source URLs | Only written when the export runs; for internal rows it holds the `doc_id` among the citations and the hashes, never text | Same | Only if you copy it |
| `regllm.environments.load_split` and the integrations under `integrations/` (verifiers, Tinker, NeMo Gym, OpenPipe ART, AWS Nova Forge, and Eval Protocol through `Record.from_dict`) | Hand records to a training library or service | Refuse `internal-only` records | An `include_internal=True` argument, and `--include-internal` on each integration's command line (proposed) | Only with the flag, to the service you run |
| Uploads or pushes to a service | regllm has no upload command. Export READMEs list the upload steps for you to run | No change | No change | Only when you upload |
| Generated graders (`grader.py`, `reward.py`, Lambda and Cloud Run handlers) | Score answers inside the training service | Only exist after an export, so only with `--include-internal`. The optional Bedrock RLAIF handler sends rows to a judge model in your AWS account | Same | Only where you deploy them |
| Errors, warnings and the build summary (stderr and stdout) | One-line messages | Name files, lines, field names, `doc_id` and `provision_id`; never document text or other field values. `Interpretation.text` is `repr=False`, as `RedactedMemo` in `regllm/redaction.py` already does, so a stray `repr()` can't print it | Same | No |

The export targets, from `regllm/export/`:

| Target (aliases) | Writes | Default with `internal-only` | With `--include-internal` |
| --- | --- | --- | --- |
| `azure-foundry-sft` (`openai-compatible-sft`) | OpenAI chat JSONL | Refuses | Writes files, README warning first |
| `azure-foundry-dpo` (`openai-compatible-dpo`) | OpenAI preference JSONL from compliance-check pairs | Refuses | Writes files, README warning first |
| `azure-foundry-rft` (`openai-compatible-rft`, `azure-openai-rft`) | Prompts, Python grader and rubric | Refuses | Writes files, README warning first |
| `bedrock-rft` | RFT JSONL and reward Lambda | Refuses | Writes files, README warning first |
| `bedrock-nova` (`bedrock-sft`) | Nova Converse SFT and DPO JSONL and reward Lambda | Refuses | Writes files, README warning first |
| `bedrock-prompt-completion` | Prompt/completion JSONL | Refuses | Writes files, README warning first |
| `vertex-gemini` | Gemini supervised tuning JSONL | Refuses | Writes files, README warning first |
| `vertex-gemini-preference` | Gemini preference JSONL | Refuses | Writes files, README warning first |
| `vertex-gemini-rlft` | References JSONL, reward and Cloud Run handler | Refuses | Writes files, README warning first |
| `trl-sft` | TRL conversational JSONL | Refuses | Writes files, README warning first |
| `trl-dpo` | TRL DPO JSONL | Refuses | Writes files, README warning first |
| `trl-grpo` | TRL GRPO prompts and `reward.py` | Refuses | Writes files, README warning first |
| `together` | Together SFT and DPO JSONL | Refuses | Writes files, README warning first |
| `nebius` | Nebius chat JSONL | Refuses | Writes files, README warning first |
| `axolotl` (`unsloth`) | Chat JSONL, `axolotl.yml`, Unsloth snippet | Refuses | Writes files, README warning first |
| `serum-battery` | Local evaluation probes | Refuses | Writes files, README warning first |
| `snowflake` | Cortex CSV and JSONL files | Refuses | Writes files, README warning first |
| `mlflow` (`databricks`) | MLflow eval rows and scorer | Refuses | Writes files, README warning first |
| `pydantic-evals` (`pydantic-ai`) | Pydantic Evals dataset and evaluator | Refuses | Writes files, README warning first |

All targets get the same rule, local ones such as `trl-sft` and
`serum-battery` included, so nobody has to remember which ones are "safe".

## 3. Hashing and staleness

An opinion written against the old wording of a rule may no longer hold. The
hashes above give #55 what it needs.

**What regllm can detect.** `provenance.provision_hashes` records each rule's
hash when regllm read the document. When the rule later changes and you check
an earlier build against the new corpus, the hashes differ. This is the same
check [demo 2](demos/02-your-own-regulation-files.md) shows for records:

```bash
regllm validate out/old-build --provisions out/new-build/provisions.jsonl
```

**What it cannot detect.** The first time regllm reads a document it records
the rule as it is that day, because it cannot see older versions. If an
opinion from 2024 is first loaded today, against a rule amended last year,
nothing is flagged. A later rebuild also re-reads every document and records
the hashes again, so the comparison has to be between an earlier build's
`interpretations.jsonl` and the newer corpus, as above.

**The hook for #55.** `regllm validate` reads `interpretations.jsonl` next to
the records file by default, or from `--interpretations FILE_OR_DIR`
(proposed, mirroring `--provisions`), and then:

1. For each document and each entry in `provision_hashes`:
   - the provision is missing from the corpus: fail;
   - its `content_hash` differs: fail, naming the `doc_id`, the
     `provision_id`, the document's `issued` and `reviewed` dates and the
     provision's `retrieved_at`.
2. For each record that cites a `doc_id`: fail when that document is stale,
   or when the record's hash for the `doc_id` differs from the document's
   current `content_hash` (the document text changed since the record was
   built). The second case is exactly what `check_provenance` in
   `regllm/checks.py` already does for provisions.

Proposed output, in the style of the existing crosswalk lines:

```text
FAIL internal exf-op-2026-014 interprets NCR 4.1: the rule text changed since the document was read (issued 2026-11-02, reviewed 2026-12-01; provision retrieved 2026-12-21)
FAIL qa-0123456789abcdef [interpretation_current] built from stale internal document(s): ['exf-op-2026-014']
```

`regllm validate` already exits with status 1 on any failure, including stale
provisions and stale crosswalk links. Stale internal documents fail the same
way, so no `--strict` flag is needed (#55 asks for one; see the open
questions).

## 4. Schema version

**Recommendation: yes, `schema_version` 2, but only for records that carry
internal material.** Every other record stays at version 1 and is written
exactly as today.

### How versions are read today

- Only `Record` has a `schema_version` (`SCHEMA_VERSION = 1` in
  `regllm/schema.py`). `Provision` has none.
- `Record.validate()` accepts only the integer 1. `read_records()` calls it on
  every line and raises on the first bad one, so `regllm validate`, `stats`,
  `export`, `eval`, `build --records-from`, `regllm.environments.load_split`
  and the Eval Protocol integration all stop with an error and write nothing.
- `Record.validate()` does not check `metadata["position"]`, and
  `record_position()` turns any unknown value into `user-files`.
- `Provision.validate()` rejects any `position` not in `POSITIONS`.

### Why version 1 is not enough

If internal records stayed at version 1, an older regllm would accept them,
read `internal-only` as `user-files`, and export them with no more than the
usual "for use inside your firm" warning. That is a silent mis-read, and it
happens exactly in the step that matters. With version 2, an older regllm
stops on the first internal record:

```text
regllm: error: out/records.jsonl: record 7: record 'qa-...': schema_version must be the integer 1, got 2
```

That is the fail-closed behaviour we want: nothing is skipped or mis-read,
and the command exits 1. Older readers also fail closed elsewhere:

- `internal-only` provisions in `provisions.jsonl` are rejected by the older
  `Provision.validate()`.
- `interpretations.jsonl` is never read by older versions. Without records
  that cite it, it changes nothing they do.
- Tools that read `records.jsonl` as plain JSON, without regllm's schema
  check, will not see the version. The export guard protects exported files
  regardless.

Bumping every record to version 2 would also fail closed, but it would break
every older tool for builds that contain no internal material at all.

### What changes in the code

1. `regllm/schema.py`
   - Add `"internal-only"` to the end of `POSITIONS`, and an
     `INTERNAL_POSITION = "internal-only"` constant.
   - Keep `SCHEMA_VERSION = 1` as the default for new records. Add
     `INTERNAL_SCHEMA_VERSION = 2` and `SCHEMA_VERSIONS = (1, 2)`.
   - `Record.validate()`: `schema_version` must be an integer in
     `SCHEMA_VERSIONS`; it must be 2 when `metadata["position"]` is
     `internal-only` and 1 otherwise. Both mismatches are errors.
   - `record_position()`: an unknown value counts as `internal-only`; a
     missing value is still `user-files`.
   - Add the `Interpretation` dataclass with `validate()`, `to_dict()`,
     `from_dict()`, `content_hash`, and `text` as `repr=False`, plus
     `read_interpretations()` next to `read_provisions()`.
2. `regllm/pipeline.py`: when the build sets `metadata["position"]`, treat
   `doc_id` citations as `internal-only`, then set `schema_version` to 2 for
   every `internal-only` record before the checks run. This also covers
   records imported with `--records-from`.
3. `regllm/checks.py`: `check_citations_known` accepts a `doc_id` that is in
   the loaded interpretations.
4. `tests/test_schema.py`: the rejection case with `schema_version` 2 changes,
   because 2 is now valid with `internal-only`. New tests: version 2 without
   `internal-only` is rejected; `internal-only` with version 1 is rejected; an
   unknown position counts as `internal-only`.
5. `docs/schema.md` and `docs/legal-positions.md`: describe the fourth
   position and the version rule.

## 5. Out of scope

- **No document management system.** regllm reads a folder. Version control,
  approvals and retention stay in your firm's own systems.
- **No access control.** regllm does not decide who may read a document.
  Anyone who can read the folder or the build output can read the text.
  Protect them with your own file permissions.
- **No PDF reading.** Convert documents to text yourself, check the result,
  and pass the text files.
- **No redaction inside regllm itself.** Redaction runs through regulus
  (#57) as an optional step; regllm does not grow its own redactor.

Also not planned: reading documents from a server or shared drive, or any
network access in the reader.

## How the other #47 issues change

Once this note is merged, the maintainer can post these updates.

### #50 `--source internal`

- Expose the reader as `regllm build --internal DIR` (proposed) rather than
  `--source internal`, for the reasons in
  [How a build reads documents](#how-a-build-reads-documents).
- Define `Interpretation` in `regllm/schema.py`; keep the reader in
  `regllm/sources/internal.py`.
- Apply the field rules in [Fields](#fields) and the provenance keys in
  [Provenance](#provenance), including `line` and `index` and per-row
  `sha256`.
- Write `interpretations.jsonl` in the build output.
- Use `user_files()` and `PDF_HELP`. Test the no-network rule by checking
  that the module does not import `regllm.sources.http`; `tests/conftest.py`
  already blocks sockets for every test.
- The docs rows in `docs/sources.md` and `docs/scope.md` link to this note.

### #52 Templates

- Sections are marked with `## Conclusion` and `## Reasoning` headings in the
  text. `firm_position` quotes the Conclusion and `firm_reasoning` the
  Reasoning; a document without the heading gets no record from that
  template.
- `citations` holds the `provision_id` and the `doc_id`. `provenance` maps the
  provision to its `content_hash` and the `doc_id` to the document's
  `content_hash`.
- Set `metadata["position"]` to `internal-only`, `metadata["interpretations"]`
  to the sorted list of cited `doc_id` values, and
  `metadata["confidentiality"]` to the strictest value among them
  (`restricted` over `internal`). The build sets `schema_version` 2.
- Superseded documents are never the reference for `firm_position` or
  `firm_reasoning`. `superseded_check` uses `status` and `supersedes`.
- The grounding check should count the cited document's text as well as the
  provision's, because these references quote the document.
- Under the default citation split, only provisions are split units: a firm
  record follows the split of the provision it interprets. Otherwise a
  `doc_id` could hash into eval while its provision's other records sit in
  train.
- Add the three templates to the default `--templates` list. Without
  `--internal` they produce nothing, as `xj_compare` and `xj_gap` produce
  nothing without `--crosswalk`.

### #54 Guards

- Flags: `regllm export --include-internal` and
  `regllm build --allow-internal-to-model`. There is no
  `regllm generate --llm` command; the model step is `build --llm-model`.
- The export check lives in `regllm.export.export()`, so library callers meet
  it too. It refuses rather than dropping records.
- The README warning goes on the first line of every export's `README.md`.
- `provenance.jsonl` is the export sidecar. It already holds ids and hashes
  only; add a regression test that internal rows in it contain no text.
- Withhold quoted details in `regllm validate` output for internal records,
  and make `Interpretation.text` `repr=False`.
- Guard `regllm.environments.load_split` and the integrations under
  `integrations/` the same way.
- Update the `--llm-model` row of the network table in
  [docs/architects/overview.md](architects/overview.md) and add the fourth
  position to [legal-positions.md](legal-positions.md).
- Keep the canary test: plant a sentence in a fictional document, run a full
  build, validate and stats, and assert the sentence appears in no stdout or
  stderr output.

### #55 Staleness

- Use the hook in [section 3](#3-hashing-and-staleness): document-level
  `FAIL internal ...` lines and a record-level `interpretation_current` check.
- "Both dates" are the document's `issued` and `reviewed` dates and the
  provision's `retrieved_at`.
- `regllm validate` already exits 1 on any failure, so a stale document fails
  without `--strict`. Drop `--strict` from the issue unless the maintainer
  wants staleness to warn by default.
- State the limit in the docs: regllm cannot detect a change that happened
  before it first read the document.

### #57 Redaction

- Use the local library path. `regllm/redaction.py` (`local_redactor`, the
  `redact` extra) already runs regulus in-process and never sends text to a
  server, which keeps the "nothing leaves the machine" promise. No `/v1/check`
  endpoint.
- What remains is wiring: an opt-in `--redact` on `regllm build` that redacts
  each document's `title` and text in the reader, before any hash is computed
  and before anything is written.
- Record the redactor's metadata in `provenance.redaction`. A redaction error
  stops the build without writing the original text.
- Without `--redact` nothing changes, and regulus stays an optional extra.

### #58 Fictional documents

- Use the front matter in [Writing a document](#writing-a-document), with
  `## Conclusion` and `## Reasoning` sections.
- Use an obviously made-up firm name such as "Example Firm", as the review on
  PR #279 asked, and team names for `owner`.
- Interpret the fictional rules in
  [docs/demos/fictional-rules](demos/fictional-rules/) (jurisdiction `ZZ`). The
  policy note for two jurisdictions needs a second fictional provision under
  another user-assigned code, for example `XA`, because the example rules
  cover only `ZZ` and the US.
- Include `supersedes` pairs whose older document has `status: superseded`.

## Differences from draft PR #279

No field is renamed: `doc_id`, `title`, `kind`, `owner`, `issued`, `reviewed`,
`status`, `supersedes`, `interprets`, `jurisdictions`, `text`, `text_ref`,
`confidentiality`, `position` and the provenance keys `file`, `sha256` and
`provision_hashes` keep the names agreed on #50. What changes for
`kuldeep811p` to follow up:

| Item | PR #279 now | This note |
| --- | --- | --- |
| Where `Interpretation` lives | `regllm/sources/internal.py` | `regllm/schema.py`, with `validate()`, `from_dict()`, `content_hash`, and `text` as `repr=False` |
| `text_ref` | Allowed in input, but not resolved and not on the dataclass | A field on `Interpretation`, resolved like `local.py` does |
| `provenance.sha256` | SHA-256 of the whole file's decoded text, the same for every row of a JSON list or JSONL file | SHA-256 of the bytes the row came from (whole file, JSONL line, or compact JSON of the list item) |
| `provenance.line` / `index` | Not recorded | Recorded for `.jsonl` and `.json` lists |
| `provenance.redaction` | Not present | Set only when redaction ran (#57) |
| `kind`, `status` | Any string | `opinion`/`policy`/`memo`/`decision`; `current`/`superseded` |
| `confidentiality` | Any non-empty string | `internal` or `restricted` |
| `issued`, `reviewed` | Any value | `YYYY-MM-DD`; `reviewed` not before `issued` |
| `supersedes` | Not type-checked | String or null; must name a loaded document whose `status` is `superseded` |
| `interprets` | Duplicates kept | Duplicates rejected |
| `doc_id` | Unique; the error names neither file | Proposed pattern; unique, with the error naming both files; must not equal a `provision_id` |
| `jurisdictions` | Non-empty strings | Jurisdiction codes; must include each interpreted provision's jurisdiction |
| File discovery | Own `rglob` | `user_files()` |
| How users run it | Not wired to the command line | `regllm build --internal DIR` (proposed) |

The review comments on PR #279 still apply. This table only adds what
follows from the note.

## Open questions for the maintainer

1. **`--internal DIR` instead of `--source internal`.** This changes the
   wording of #50.
2. **Version 2 only for internal records**, rather than for every record.
3. **`restricted` gets the same guards as `internal`.** It could instead
   need a second flag, or never go to the model step.
4. **No `--strict` for staleness**: stale documents fail like stale
   provisions.
5. **Pinning hashes in the document.** An optional front-matter field could
   let a firm record the rule hash it reviewed against, so a later build can
   check it. That would catch changes on the first read too. It is not part
   of this design.
6. **Retired documents.** Should `regllm validate` also fail records built
   from a document that has since become `superseded`, and does that belong in
   #52 or #55?
7. **Strict cross-checks** on `supersedes` (it must name a loaded document)
   and `jurisdictions` (it must cover the interpreted provisions). These catch
   mistakes, but a firm can't leave a retired document out of the folder
   while a newer one still names it.
8. **Integrations.** Should `--include-internal` go on each integration's
   command line, or should the integrations refuse internal records with no
   override at all?
