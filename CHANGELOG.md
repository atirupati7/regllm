# Changelog

All notable changes to this project are recorded here.

## [Unreleased]

### Added

- `regllm build --records-from DIR` imports finished JSONL records through corpus checks, position labelling and split assignment, with input origin metadata. Python callers can provide a `RecordSource` instead of running generators (#78).
- Records can be labelled as human-written with `generator: human` or `human:<role>`. The grounding threshold is set per generator kind with `--grounding-threshold KIND=SHARE` on `build` and `validate`, or `BuildConfig.grounding_thresholds`; `human` defaults to 0 (no minimum), `template` (0.6) and `llm` (0.3) are unchanged, and the build summary prints the thresholds used (#82).
- Compliance checks accept explicit verdict labels in metadata; local and exported graders support multi-label decisions and the verdict gate (#80).
- Local provision files (Markdown front matter, JSON and JSONL) can set an optional ISO 8601 `timestamp` on a provision, stored in `provisions.jsonl` and validated with the same extended rule as `--split-at` (unquoted YAML dates load as text, as for `retrieved_at`). `regllm build` copies it into `metadata["timestamp"]` on every record generated from that provision, so `--split-by time` works on a folder of dated local files; a record citing several provisions gets the latest date only when every cited provision has one, and the key is left unset when any cited provision has no date or the dates mix timezone-aware and naive values. An existing `metadata["timestamp"]` is never overwritten. No built-in source fills a provision's `timestamp` today; local provision files can set it (#196).
- `regllm export --to pydantic-evals` writes the eval split as a Pydantic Evals `Dataset` file and `RegllmScore`, an `Evaluator` that scores exactly like `regllm.graders.grade`, so a Pydantic AI agent can be scored with `dataset.evaluate(...)` (#175).
- `regllm build --split-by time|group:<field>` assigns train/eval splits in `metadata["timestamp"]` order (with `--split-at DATE` or an `--eval-fraction` quantile that never splits equal timestamps, warning when tied timestamps push the eval share far from the requested fraction) or keeps every record sharing a `metadata[<field>]` value in the same split. `time` and custom `group:` fields apply only to records that already carry that metadata key (no built-in source fills a provision's `timestamp` today; built-in group keys are `instrument` and `template`), and unlike the default `citation` split they do not keep the per-provision guarantee: the same provision can appear in both train and eval. Timestamps use the same extended ISO 8601 forms on Python 3.10 to 3.13, rejecting date-only values with `Z` or an offset and Python 3.11+ forms such as `20240101`; a blank group field and a malformed `--split-at` (checked when `BuildConfig` is created, before generation) fail clearly, as do missing or malformed timestamps and group fields, empty splits and a single group; the default citation split is unchanged (#81).
- The README quickstart includes the uv install and `git clone` steps, and explains why the sample answers score 0.497 (#171).
- Compliance-check grading can score a wrong Yes/No verdict as 0 with `--verdict-gate` (#174).
- The README documents the `regllm build` options `--templates`, `--closed-book`, `--eval-fraction` and `--max-items`, and that the train/eval split is per provision (#158).
- South Korea, Australia and New Zealand are on the jurisdiction roadmap as Planned (not supported): README.md and docs/legal-positions.md set out what regllm would fetch, what it would read only from your copies, and the legal basis for each source (#164, #165, #166).

### Fixed

- Sentences such as "This means that ..." no longer produce a definition record for the term "This" (#182).
- A file named directly with `--path` must have one of the source's accepted suffixes, as files in a `--path` folder already must. `--source mas` and `--source fca` therefore refuse a PDF (with the conversion help) or other unsupported file instead of reading it as text (#199).
- The README written by the TRL exports loads only the files that `--split` wrote, so the snippet no longer points at a missing `eval.jsonl` or `train.jsonl` (#202).
- `regllm export` refuses an output folder that is the folder holding the records, instead of writing there and suggesting the records be deleted (#203).
- The sentence splitter no longer breaks after "U.S.C." and "C.F.R." in citations such as "15 U.S.C. Section 78o" (#181).
- The `fetch` and `build` help now lists the `lexcore` source, and the help test asserts every source in the registry appears in the help (#183).
- `RecordIndex.resolve` finds the record when the prompt is a single user message object, not only a list of messages (#187).
- `--source uk-legislation --url` accepts upper-case hosts and explicit default ports (`:443`, `:80`), while still rejecting other hosts and ports (#188).
- A `text:` key in Markdown front matter is used when the body is empty, and is an error when a body is also given, instead of being silently dropped (#186).
- A provision whose jurisdiction or language code ends in a newline ("US\n") is rejected instead of being stored with the newline (#137).
- eCFR `--select` rejects a key given twice (part=240,part=241) and a title outside 1 to 50, instead of keeping the last value or failing later at the server (#163).
- `--closed-book` now applies to scenario records from the optional model step too; before, they always included the provision text (#141).
- `regllm fetch` stops with an error when `<source>.jsonl` from an earlier fetch is already in the output folder, instead of replacing it silently. Pass `--overwrite` to replace it, or use a different `-o` folder to keep both (#161).
- Reward code reads a message whose content is a single content-part object (`{"type": "text", "text": ...}`) instead of scoring the object's keys as the answer (#157).
- The grader and exported graders treat a plain-string or JSON-encoded `citations` value as citations instead of splitting it into characters, which inflated the citation score (#140).
- Compliance checks negate "is prohibited from" as "is not prohibited from" and
  "are prohibited from" as "are not prohibited from" (#123).
- Sources that read `--path` folders skip hidden folders (such as `.ipynb_checkpoints`) and README files, as `regllm build DIR` already does (#142).
- The `make try` test preserves Windows backslashes and spaces in temporary directory paths (#147).
- Model enrichment continues after provider errors and reports dropped calls by
  reason, including refusals and truncated replies. Builds save usable records
  before applying the default or `--llm-max-failures` exit policy (#85). Replies with a null, list or object question or answer are rejected instead of stored as text (#10).
- The grader no longer gives citation credit when the answer names a longer provision number that starts with the expected one (12 CFR 1005.20 for 12 CFR 1005.2) (#2).
- Comparison questions use "require" only when both provisions state obligations,
  "provide" when neither does, and "say" when only one does. Regenerating records
  changes the IDs of comparisons whose prompts changed (#124).
- `regllm build DIR -o DIR/out` no longer reads its own output back in when the output folder is inside a source folder, so rebuilding works (#144).
- The TRL GRPO reward scores only the last assistant turn of a chat completion and gives an empty answer when there is none, matching `regllm eval` (#119).
- `regllm stats` counts a record whose `metadata.jurisdiction` is a list under each jurisdiction it names, and any other non-text value as `unknown`, instead of crashing (#121).
- Sentence splitting keeps citations containing `Pub. L.`, `Fed. Reg.`, `Ch.`, `Sch.` and `Regs.` together (#122).
- `regllm validate --provisions` rejects duplicate provision IDs and reports both positions (#120).
- A record whose `metadata.source_urls` is a single string is exported as a one-item list in `provenance.jsonl`, instead of being split into characters (#125).
- The placeholder check rejects a reference ending in a Unicode ellipsis "…" as well as "..." (#126).
- regllm build keeps at least one provision for training when --eval-fraction is high, and names the flag when its value is out of range (#24).
- Preference exports drop the punctuation after the old verdict when they reverse it, so a reference starting "No," or "Yes:" no longer gives a rejected answer such as "Yes. , the firm ..." (#106).
- A provision id, title or other required text field that YAML or JSON reads as a number, true/false or a date fails with a message that shows the value and says to put it in quotes (#103).
- `regllm validate --provisions` accepts a build output directory and distinguishes a missing provisions file from an empty one, naming the resolved file in errors (#109).
- Provision files with non-string `text`, `text_ref` or `retrieved_at` values report a schema error naming the source file instead of a traceback or silently coercing the value (#104).
- Records must give `schema_version` as the integer 1: `true`, `1.0` and `"1"` are rejected, and the error shows the value as written (#107).
- regllm build, export and fetch report an output path that is a file in one line instead of a traceback, before any work is done; other file errors, such as a missing permission, are one line too (#105).
- Sentence splitting no longer treats the end of words such as "parts." and "charts." as the abbreviation "arts.", so the next sentence is split off correctly (#102).
- examples/try/README.md gives the right number of eval records, and a test keeps it in step (#26).
- regllm export warns when the output folder still holds files from an earlier export, so a stale eval file is not uploaded by mistake (#18).
- Missing-field errors for provision files and records list the field names instead of a Python message (#22).
- Records files with the same record id twice are rejected instead of being exported twice or scored against the wrong record (#19).
- regllm eval scores only the last assistant turn when an answer is a list of chat messages, instead of the prompt and the answer together (#3).
- Records whose message content is not text, or whose citations are not a list, fail with a clear schema error instead of a traceback or a misleading message (#21).
- Compliance-check generation flips capitalised obligation words (Shall, MUST), so those sentences get a "No" item too (#7).
- Records whose metadata is not a JSON object are rejected by the schema instead of crashing stats and export (#5).
- regllm build rejects `--max-items` below 1 and an empty `--templates` list instead of silently dropping records or blaming the source text (#6).
- Records, predictions and provision files saved with a UTF-8 byte order mark (common on Windows) are read normally instead of failing (#20).

### Added
- Tests for verdict parsing and citation scoring edge cases, including Markdown, word boundaries, partial citation recall and whitespace/case normalisation (#108).
- Installed packages can add sources through the `regllm.sources` entry-point group; `--help` lists them with their package name (#79).
- Tests for every id and answer key that regllm eval accepts; docs/integrations.md lists record_id too (#25).
- Four offline demo walkthroughs in `docs/demos`, with expected output; `scripts/demo.sh` runs demos 1 to 3 in CI and `tests/test_demos.py` covers demo 4.
- `lexcore` source: reads lexcore's pinned corpus from a local checkout into provisions, keeping lexcore's ids and refusing any row whose text does not match its lexcore sha256 pin (#31).
- Tests for the min_length check and the LLM grounding threshold (#12).
- Canonical schema (`regllm/schema.py`): `Provision` and `Record`, with
  citations and per-citation provenance hashes on every record, plus JSONL
  read and write helpers.
- Source-adapter protocol (`regllm/sources/base.py`) and `LocalTextAdapter`
  for markdown/text files with YAML front matter, JSON and JSONL.
- Deterministic, no-LLM template generation: requirement Q&A, definitions,
  yes/no compliance checks and comparisons, all built from the provision's own
  sentences.
- Optional LLM scenario enrichment through `litellm` (`llm` extra), off by
  default.
- Heuristic checks (schema, known citations, provenance, placeholders, length,
  grounding) that filter generated records.
- `regllm build`, `regllm validate` and `regllm stats` commands that exit
  non-zero on empty or fully rejected output.
- Example corpus of short US federal regulation provisions (public domain).
- CI with uv on Python 3.10 to 3.13: ruff, pytest and an end-to-end build.
- `regllm export RECORDS --to TARGET -o DIR [--split train|eval|all]` with
  targets for Azure AI Foundry (SFT, DPO, RFT with a `python` grader and a
  `score_model` rubric), AWS Bedrock (RFT with a reward Lambda and an optional
  RLAIF judge Lambda, Nova Converse SFT/DPO, prompt/completion SFT), Vertex AI
  Gemini (SFT, preference, RLFT reward function and Cloud Run service), TRL
  (SFT, DPO, GRPO `reward.py`), Together AI, Nebius Token Factory,
  Axolotl/Unsloth, Snowflake Cortex and an MLflow scorer. Each export writes a
  `README.md` with the upload and training steps and a `provenance.jsonl`
  sidecar. Eval records never go into train files.
- Generated graders embed a copy of the scoring core built from
  `regllm.graders` at export time; parity tests check each against `grade`.
- Deterministic DPO pairs from Yes/No compliance checks (the rejected answer
  is the reference with its verdict reversed).
- `regllm eval PREDICTIONS --records RECORDS` scores a model's answers per task.
- `docs/integrations.md`: per-service status, commands and grader contracts,
  including services whose vendors have retired fine-tuning.
- Source adapters for four jurisdictions, documented in `docs/sources.md`:
  `ecfr` (US eCFR API, gzip-aware, point-in-time dates), `eurlex` (EU acts by
  CELEX via CELLAR, split into articles and paragraphs, with DORA, MiFID II,
  MiFIR and AI Act shortcuts), `uk-legislation` (legislation.gov.uk
  `data.xml`, 5 second crawl delay), `sg-statutes` (Singapore Statutes Online,
  fetched only between 03:00 and 07:00 Singapore Time, or a saved copy), and
  `fca` and `mas`, which read user-supplied files only and never use the
  network. Each provision carries the source's attribution string.
- A standard-library HTTP client with an injectable fetcher, request spacing,
  backoff on 429/503 honouring `Retry-After`, and gzip decoding.
- `regllm fetch --source NAME ...` and the same source flags on
  `regllm build`; FCA and MAS output prints a redistribution warning.
- Offline test fixtures for eCFR, CELLAR, legislation.gov.uk and SSO; the test
  suite blocks network access.
- A redistribution `position` on every provision (`ships`, `fetch-for-user`,
  `user-files`, as in `docs/legal-positions.md`), set by each adapter and
  carried to records as `metadata.position`. `regllm stats` counts records by
  position, and `regllm build` / `regllm export` warn once when any record is
  not `ships`.
- Network sources honour `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY` and
  `SSL_CERT_FILE` / `SSL_CERT_DIR` (or `REQUESTS_CA_BUNDLE`).
- `--offline` (or `REGLLM_OFFLINE=1`) refuses all network access; `--path`
  reads saved eCFR XML, CELLAR XHTML and legislation.gov.uk `data.xml` files so
  air-gapped installations can run every source from local files.

- Source adapters for India, Brazil, Japan, the UAE and Saudi Arabia, with
  the positions in `docs/legal-positions.md`: `india-code` (fetch-for-user,
  DSpace discovery API, one request every 2 seconds); `sebi`, `rbi`, `ifsca`
  (your files only); `br-planalto` and `br-bcb` (ships; Planalto pages and the
  Banco Central `exibenormativo` JSON API, one provision per artigo with its
  §, incisos and alíneas, struck-out wording and editorial notes removed);
  `br-cvm` (ships, from your text files); `jp-egov` (ships; e-Gov law API v2,
  one provision per 条 with its 項, cited like 金融商品取引法第二十四条);
  `jp-fsa` (ships, your files) and `jp-jlt` (your files, labelled unofficial
  translation); `uae-federal` and `ksa-boe` (your files, with
  `--law-text-ships` to mark the law's own words `ships` and strip portal
  headings and notes); `cbuae`, `dfsa`, `difc`, `adgm`, `sama` (your files
  only); `uae-cma`, `vara` and `ksa-cma` (fetch-for-user HTML pages, host and
  robots.txt checks, PDFs refused with conversion instructions).
- Optional `language` (ISO 639-1) and `translation` fields on provisions,
  validated by the schema and carried into record metadata. Arabic is
  recorded as authoritative for UAE and Saudi sources and English versions as
  translations; English is authoritative for the DIFC, ADGM and DFSA.
- `--language` and `--law-text-ships` options on `regllm fetch` and
  `regllm build`.
- `docs/sources.md`: sections for each new jurisdiction, PDF conversion, a
  "Languages" section and a "Middle East" section with guidance for Gulf
  firms.

- NeMo Gym: the `regllm` resources server and environment are Supported.
  They were run inside Gym at `227e117`: `gym env validate`, `gym env test`,
  HTTP `/verify` calls and a `gym eval run` with an offline stub policy, with
  every reward equal to `grade`. `integrations/nemo-gym/gym/` now mirrors the
  Gym tree (`resources_servers/regllm`, `environments/regllm`), with a
  manifest, a row schema, verifier fixture cases and the server's tests.
  `install.py` replaces `make_data.py`: it copies the tree into a Gym checkout
  and writes the rows and the embedded scoring core. Its `--nvidia-header`
  option prepares the upstream contribution. Rows now carry `task_type`,
  `reference`, `citations` and `citation_hashes` as top-level fields instead
  of a nested `regllm_record`.

### Changed

- Text is normalised to Unicode NFC when read, and provenance hashes ignore
  the normalisation form.
- Sentence splitting handles Arabic (؟) and Japanese (。) punctuation and
  sentences that start with a non-ASCII capital or an uncased letter.
  `word_tokens` tokenises any script (each kana or kanji is a token), and the
  grounding score counts Japanese tokens.
- The definition and obligation patterns are English only: for provisions
  whose `language` is not English the definition and compliance-check
  templates are skipped instead of producing junk.
- The example corpus is now text fetched from the eCFR API with its
  attribution and retrieval date (same sections and citations).
- Definition detection recognises terms in typographic quotes (“term”,
  ‘term’), as written in eCFR and EUR-Lex text.
- `regllm/environments.py`: shared helpers for RL environments (split loading,
  rows that carry citations and the full record, reply extraction, reward
  metrics from `grade`).
- Community RL environment integrations under `integrations/`, each
  installable from a GitHub subdirectory and rewarded by `regllm.graders.grade`:
  a verifiers environment (`regllm-env`); Tinker SFT and rubric-RL data, a
  native cookbook `Env` and an RL training entry point; a NeMo Gym
  `verifiers_agent` config and a resources-server draft that embeds the
  generated scoring core; an AWS Nova Forge custom-environment bundler; an
  OpenPipe ART rollout; and an Eval Protocol evaluator.
- `tests/test_environments_smoke.py`: credential-free smoke tests that score
  the example corpus with fake policies through every integration.
- `docs/environments.md`: per-platform commands, status and the upstream code
  each integration was tested against.
- CI runs the integrations' pure-Python tests.

### Removed

- Web dashboard, REST API, Hugging Face hub sync and registry export,
  knowledge-base search (FAISS, BM25, graph), duplicate and placeholder
  modules, the FCA PDF downloader and the old documentation trees.

### Fixed

- Local sources skip files inside hidden folders (such as
  `.ipynb_checkpoints`) and README files in any letter case (#9).
