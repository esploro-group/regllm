# Record schema

`regllm/schema.py` is the single source of truth. Both kinds of row are written
as JSON Lines.

## Provision

| Field | Required | Meaning |
| --- | --- | --- |
| `jurisdiction` | yes | Upper-case code: `US`, `EU`, `UK`, `SG`, ... |
| `regulator` | yes | Issuing body, for example `SEC` |
| `instrument` | yes | Instrument the provision belongs to, for example `17 CFR Part 240` |
| `provision_id` | yes | Citation, for example `17 CFR 240.10b-5`; used as the key everywhere |
| `title` | yes | Heading of the provision |
| `text` / `text_ref` | one of them | Provision text, or a path to it relative to the source file |
| `source_url` | yes | Official source page |
| `source_licence` | yes | Licence or status of the source text |
| `retrieved_at` | no | When the text was fetched (ISO 8601) |
| `timestamp` | no | ISO 8601 date or datetime of the provision, for example when it was issued or decided; copied into record `metadata["timestamp"]` (see [Splits](#splits)) |
| `position` | no | Redistribution position: `ships`, `fetch-for-user` or `user-files` (default `user-files`); see [legal-positions.md](legal-positions.md) |
| `language` | no | ISO 639-1 code of the text (`en`, `ar`, `pt`, `ja`); `null` if not recorded |
| `translation` | no | `true` if the text translates an authoritative text in another language (English versions of UAE and Saudi laws), `false` if it is the authoritative text, `null` if unknown |

## Record

| Field | Meaning |
| --- | --- |
| `id` | Deterministic id derived from task, citations, prompt and answer |
| `task` | `qa`, `compliance_check`, `scenario`, `definition` or `comparison` |
| `messages` | Chat-format prompt (`system` and `user` turns; the last is `user`) |
| `reference` | Reference answer for training or grading |
| `citations` | Provision ids the record is grounded in (at least one) |
| `provenance` | `provision_id -> sha256:<hex>` of the [provision text](#provision-hashes) after Unicode NFC and whitespace normalization |
| `split` | `train` or `eval`; assigned per provision by default, or by time order or group with `--split-by` (see [Splits](#splits)) |
| `generator` | `template` or `llm:<model>` |
| `difficulty` | Optional integer 1 to 5 |
| `metadata` | Template name and version, jurisdiction, regulator, source URLs, `position`, and `language` / `translation` when the cited provisions record them; `timestamp` when every cited provision has one (the latest, see [Splits](#splits)), plus any group fields used with `--split-by group:<field>` |
| `schema_version` | Currently `1` |

## Splits

`regllm build --split-by` chooses how records are split. Only `citation` keeps
the per-provision guarantee; `time` and `group:<field>` assign splits per
record, so the same provision can appear in both train and eval.

- `citation` (default): each provision is hashed to train or eval, and a record
goes to eval if any provision it cites is held out, so no held-out provision
appears in a training record.
- `time`: records are ordered by `metadata["timestamp"]`, an ISO 8601 date or
datetime in the extended form
`YYYY-MM-DD[(T| )HH:MM[:SS[.ffffff]]][Z|±HH:MM]` (a bare date counts as
midnight; a date-only value may not carry `Z` or an offset). The same forms are
accepted on Python 3.10 to 3.13, so `20240101`, `2024-W01-1` and comma
fractions are rejected. A record gets `metadata["timestamp"]` from the
provisions it cites: when every cited provision has a `timestamp`, the record
takes the latest one; if any cited provision has no date, or the dates mix
timezone-aware and naive values, the key is left unset. A record that already
carries `metadata["timestamp"]` keeps it (it is never overwritten). No built-in
source fills a provision's `timestamp` today; local provision files can set it
(Markdown front matter, JSON or JSONL), so `regllm build DIR --split-by time`
works on a folder of dated local files, while `regllm build
examples/corpus --split-by time` still fails because those files carry no
`timestamp`. With `--split-at DATE`,
records before the cut-off are train and records at or after it are eval, so a
record exactly at the cut-off goes to eval. Without `--split-at`,
`--eval-fraction` picks the time cut-off closest to that share of records,
never splitting records that share a timestamp, so no eval record is earlier
than any train record; the build warns when equal timestamps put the eval share
far from the requested fraction. Records missing a valid timestamp or mixing
timezone-aware and naive values fail the build with the count and the first few
record ids; a cut-off that leaves train or eval empty is also an error.
- `group:<field>`: every record sharing a value of `metadata[<field>]` goes to
the same split, chosen by a stable hash of that value. Records must already
carry that metadata key: the built-in keys are `instrument` and `template`, and
any other field (for example `group:case_id`) applies only to records that
carry it. The field name may not be blank. A missing or non-scalar field value
fails the build with the count and the first few record ids, and a single group
value (nothing to split) is an error.

For example, a Markdown provision whose front matter has `timestamp: 2024-06-03`
(quoted or unquoted) gives every record generated from it
`metadata["timestamp"] = "2024-06-03"`, so
`regllm build corpus --split-by time --split-at 2025-01-01` puts it in train.

`--split-at` cannot be combined with `--eval-fraction`, and is validated when
`BuildConfig` is created so a bad date fails before generation starts.

## Provision hashes

Both projects collapse each run of whitespace to one space, trim both ends
and hash the UTF-8 bytes with SHA-256. [Lexcore's `text_sha256`](https://github.com/esploro-group/lexcore/blob/73ce1392baf6e1a0320732ffa8ec7b711c1ac7d3/src/lexcore/hashing.py#L45-L58)
stores the bare hexadecimal digest in `sha256`. [RegLLM's `text_hash`](../regllm/schema.py)
applies Unicode NFC normalization before collapsing whitespace and
prefixes the digest with `sha256:`.

For the same provision text already in NFC, add `sha256:` to the Lexcore
pin to get the RegLLM value, or remove that prefix to go back. This applies
to text pins only. Lexcore derives container hashes from their children.

The [Lexcore adapter](../regllm/sources/lexcore.py) provides `lexcore_sha256`
so you can compare the two forms without installing Lexcore:

```pycon
>>> from regllm.schema import text_hash
>>> from regllm.sources.lexcore import lexcore_sha256
>>> pin = lexcore_sha256("  Café   rules  ")
>>> text_hash("Café rules") == "sha256:" + pin
True
>>> decomposed = "Cafe\u0301 rules"
>>> text_hash(decomposed) == text_hash("Café rules")
True
>>> text_hash(decomposed) == "sha256:" + lexcore_sha256(decomposed)
False

```

In the last comparison, Lexcore hashes the separate `e` and combining accent.
RegLLM combines them into `é` first. Changing the prefix cannot reconcile
those digests. The adapter rejects the mismatched pin on import.
