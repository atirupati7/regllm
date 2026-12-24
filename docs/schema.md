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
| `generator` | `template`, `llm:<model>`, `human` or `human:<role>` (see [Grounding thresholds](#grounding-thresholds)) |
| `difficulty` | Optional integer 1 to 5 |
| `metadata` | Template name and version, jurisdiction, regulator, source URLs, `position`, and `language` / `translation` when the cited provisions record them; `timestamp` when every cited provision has one (the latest, see [Splits](#splits)), plus any group fields used with `--split-by group:<field>` |
| `schema_version` | Currently `1` |

### External records

Bring finished records through the build checks and split assignment with:

```bash
regllm build examples/corpus --records-from tests/fixtures/external -o out
```

`--records-from DIR` reads the immediate `*.jsonl` files in sorted filename
order (no recursive traversal). Each nonblank line must be a Record JSON
object in the schema above. Required fields are `id`, `task`, `messages`,
`reference`, `citations` and `provenance`; the remaining fields have the usual
schema defaults (`split: train`, `generator: template`, `metadata: {}`,
`schema_version: 1`, null difficulty). IDs must be unique across all files.
For example, substituting the actual provision hash:

```json
{"id":"review-1","task":"qa","messages":[{"role":"user","content":"What reporting requirement applies here?"}],"reference":"31 CFR 1010.311 requires reporting currency transactions over $10,000.","citations":["31 CFR 1010.311"],"provenance":{"31 CFR 1010.311":"sha256:<actual provision text hash>"},"generator":"human:reviewer","metadata":{"case_id":"case-1","timestamp":"2025-01-01"}}
```

Every cited provision must be supplied by the provision sources passed to
`build`. An unknown citation aborts the build with the record ID and missing
citations before output is written. Malformed records, missing input directories,
directories without JSONL files and duplicate IDs also fail clearly. An empty
record source fails rather than falling back to generation.

External input replaces both template and optional LLM generation, even when
`--llm-model` is set. Generator options such as `--closed-book` do not rewrite
imported prompts. Generator labels, provenance hashes and custom metadata are
preserved; hashes are checked against the loaded corpus and never repaired.
The same heuristic checks and grounding thresholds apply. Failed checks go to
`rejected.jsonl` when some records pass; if all fail, the build reports an error.
The redistribution `position`, source `language` / `translation`, and missing
`timestamp` are filled from the cited provisions just as for generated records.
Input `split` values are reassigned using the chosen `--split-by` options.

`metadata.origin` is reserved for import tracing and replaced with an object
containing `type: "external"`, `source` (the input file path) and `record`
(the one-based record index, ignoring blank lines). Other metadata is retained,
including timestamps and group fields used for splitting.

Python callers can implement `regllm.records_source.RecordSource`, whose method
is `iter_records() -> Iterable[Record]`, and pass it as
`build(adapters, record_source=my_source)`. The built-in implementation is
`JsonlRecordSource(directory)`. Custom sources must supply valid, uniquely
identified records; build adds `metadata.origin = {"type": "external"}` when
that key is absent.

### Explicit compliance verdicts

A `compliance_check` can optionally declare a vocabulary and the expected label
in its metadata, without changing the schema version:

```json
{"labels": ["approve", "reject", "escalate", "modify"], "expected_label": "escalate"}
```

Both keys are required together. Labels must be a non-empty list of distinct
lower-case single words (letters, digits and underscores, with at least one
lower-case letter); the expected label must be in that list. These keys are only valid on compliance checks. The reference must open with
the expected label. Both reference and answer opening words are compared
case-insensitively, ignoring surrounding punctuation:
`Escalate.` and `ESCALATE:` match, while `escalated` and `approve` do not.
The verdict component is 1 for the expected label and 0 for any other or missing
label. With `--verdict-gate`, a wrong or missing verdict makes the total 0.
Without the metadata, existing Yes/No grading is unchanged; other tasks do not
use the verdict component.

Exported deterministic graders carry the label fields through their platform
formats. Preference exports can construct a rejected answer by changing the
first label to the first different label in the list, preserving its lowercase,
title-case or uppercase style. No pair is fabricated if there is no alternative.

## Grounding thresholds

The grounding check requires a minimum share of the reference answer's words to
appear in the cited source text. (Citation words, title words and a few common
words are not counted.) The minimum depends on the kind of `generator`:

| Kind | `generator` | Default |
| --- | --- | --- |
| `template` | `template` | `0.6` |
| `llm` | `llm:<model>` | `0.3` |
| `human` | `human`, `human:<role>` | `0` (no minimum) |

`human` marks an answer a person wrote, such as a reviewer's rationale.
`<role>` is free text that must not be blank, for example `human:reviewer`. The
default is `0` because such answers often name figures and facts of a case that
the statute does not hold, so word overlap says little about their quality. The
other checks still apply. Nothing verifies that a record labelled `human` was
written by a person, so label only answers that were.

`regllm build` and `regllm validate` take `--grounding-threshold KIND=SHARE`
(repeatable, `0` to `1`), and Python callers set
`BuildConfig(grounding_thresholds={"human": 0.1})`. Kinds you do not name keep
their default. The build summary prints the thresholds used, and
`BuildResult.report.grounding_thresholds` holds them.

`regllm build` generates `template` and `llm` records; externally written
records, including `human` records, can be imported with `--records-from` or
checked with `regllm validate`. Thresholds are not stored in the records, so
pass the same flags to `validate` that you passed to `build`:

```bash
regllm validate my-records.jsonl --provisions out --grounding-threshold human=0.1
```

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
