<p align="center">
  <img src="https://raw.githubusercontent.com/esploro-group/.github/main/profile/assets/logo.svg" alt="" width="88">
</p>

<h1 align="center">regllm</h1>

<p align="center"><b>Turn regulation into training data, test data and a grader for the fine-tuning service you already use.</b><br>
regllm prepares the data and scores the answers. Training runs on your chosen service, under your account.</p>

<p align="center">
  <a href="docs/">Docs</a> ·
  <a href="docs/scope.md">Scope</a> ·
  <a href="docs/integrations.md">Integrations</a> ·
  <a href="docs/legal-positions.md">Legal positions</a> ·
  <a href="docs/architects/overview.md">For architects</a> ·
  <a href="docs/demos/README.md">Demos</a>
</p>

---

regllm turns regulation into training and test data for AI models. You give
it the text of the rules. It gives you files that fine-tuning services such as
Azure AI Foundry, Amazon Bedrock and Google Vertex AI accept, plus a scorer
that marks a model's answers the same way on every service.

## How it works

```mermaid
flowchart LR
    A["Your regulation files<br/>or a public source"] --> B["regllm fetch<br/>regllm build"]
    B --> C["Records with provenance<br/>train and eval kept apart"]
    C --> D["regllm export<br/>one folder per service"]
    D --> E["Train on your service<br/>under your account"]
    E --> F["regllm eval<br/>same grader, same score"]

    classDef reg fill:#14324f,stroke:#0d2338,color:#fbfaf7
    classDef you fill:#fbfaf7,stroke:#9c8340,color:#14324f
    class B,D,F reg
    class A,C,E you
```

1. **Text in.** Point regllm at regulation files you hold, or at a public
   source it is allowed to read.
2. **Records out.** It writes question-and-answer records. Each one names the
   provision it comes from and carries a hash of the exact source text.
3. **Export.** It writes the files your fine-tuning service expects, with a
   `README.md` of upload steps and a grader in that service's format.
4. **Train.** You upload and train on the service, with its own tools.
5. **Score.** You run the tuned model on the test records, and `regllm eval`
   scores its answers with the same rule the grader used.

## Use it from Claude Code or Codex

You don't need to learn the commands. Open this repository in Claude Code or
Codex and ask in plain words. For example:

> Run `make try` in this repository, then explain in plain words what each
> step did and what the scores in the last table mean.

> Here are regulation files we downloaded ourselves, in `./our-rules`. Turn
> them into provision files like those in `examples/corpus`, build regllm
> records from them, and show me five records with their citations.

> Export the records in `./out` for Azure AI Foundry supervised fine-tuning,
> then walk me through the upload steps in the export's README. Do not start
> any training job.

The agent runs the same commands listed further down this page. Nothing is
uploaded or trained unless you do it yourself on your service.

## What it can and cannot do

It can:

- write question-and-answer records from the regulation text, with the same
  output every time for the same input;
- record where every piece of text came from, down to a hash of the source;
- write files for each major fine-tuning service and keep test data out of
  training data;
- score a model's answers per task with one simple, repeatable rule.

It cannot:

- train or host a model. Training runs on your chosen service, under your
  account;
- make a model compliant, or certify one. A high score shows the model cites
  and repeats the source well, not that it is right about the law;
- judge legal correctness. The scorer checks citations, key words and Yes/No
  verdicts;
- replace review by your compliance and legal teams.

Full list: [docs/scope.md](docs/scope.md).

## Try it in five minutes

You need git, make and [uv](https://docs.astral.sh/uv/). No cloud account or
credentials. To install uv on macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, see [uv's install page](https://docs.astral.sh/uv/getting-started/installation/).
Then get regllm and run the example:

```bash
git clone https://github.com/esploro-group/regllm.git
cd regllm
make try
```

This builds records from the example regulations, exports them for Hugging
Face TRL and scores a set of sample answers. The steps are in
[examples/try/README.md](examples/try/README.md).

The last table should show an overall score of 0.497. That is expected: the
sample answers are a deliberate mix of good and bad ones. The
[five-minute tour](docs/demos/01-five-minute-tour.md#5-read-the-score-table)
explains each column.

For guided walkthroughs with expected output, see [docs/demos](docs/demos/README.md).

## Where regllm sits

regllm slots in before and after training. The fine-tuning service does the
training. regllm never trains or hosts a model.

```mermaid
flowchart LR
    subgraph R1["regllm, in your environment"]
        direction TB
        B["Build records"] --> X["Export files<br/>and grader"]
    end
    subgraph S["Your fine-tuning service"]
        direction TB
        U["Upload"] --> T["Train"]
        T --> M["Tuned model"]
    end
    subgraph R2["regllm, in your environment"]
        V["Score answers"]
    end
    X -- "you upload" --> U
    M -- "model answers" --> V

    classDef reg fill:#14324f,stroke:#0d2338,color:#fbfaf7
    classDef svc fill:#fbfaf7,stroke:#9c8340,color:#14324f
    class B,X,V reg
    class U,T,M svc
```

Every rule-based grader regllm writes holds a copy of the same scoring
code, and tests check that each copy gives the same score. A score of 0.8 on Bedrock means the
same as 0.8 on Vertex AI or in `regllm eval`.

## Services

"Supported" means regllm's side is ready to use: a tested exporter or
environment, a command sequence you can run from start to finish, and docs.
Training itself runs on your account with the service. The vendors are named
here only as targets regllm writes files for. Details and steps:
[docs/integrations.md](docs/integrations.md) and
[docs/environments.md](docs/environments.md).

| Service | What regllm writes | Status |
| --- | --- | --- |
| Azure AI Foundry | SFT, DPO and RFT files, with a Python grader | Supported |
| Any OpenAI-format service | The same files as Azure AI Foundry | Supported (files); the steps depend on the service |
| Amazon Bedrock RFT | RFT files and a reward Lambda | Supported |
| Amazon Nova | Converse SFT and DPO files | Supported for Bedrock SFT; DPO files point to SageMaker AI or Nova Forge |
| Bedrock prompt/completion models | Prompt/completion files | Supported |
| Google Vertex AI Gemini | SFT, preference and RLFT files, with a reward function | Supported (RLFT is pre-GA at Google) |
| Hugging Face TRL | SFT, DPO and GRPO files, with `reward.py` | Supported |
| Together AI | SFT and DPO files | Supported |
| Nebius Token Factory | SFT files | Supported |
| Axolotl / Unsloth | Chat files and a config | Supported |
| Snowflake Cortex | `CORTEX.FINETUNE` files | Supported for FINETUNE; Cortex Training is Planned |
| Databricks / MLflow | Evaluation rows and a scorer | Supported for evaluation |
| Pydantic AI / Pydantic Evals | Eval Dataset and deterministic RegllmScore evaluator | Supported for evaluation |
| Thinking Machines Tinker | RL environment and SFT data | Supported |
| NVIDIA NeMo Gym | Resources server and environment | Supported |
| verifiers hosts, OpenPipe ART, Eval Protocol | RL environments | Supported |
| Alibaba Cloud Model Studio | Nothing yet | Planned |
| Together post-training, Microsoft Foundry Programmed Training, AWS Nova Forge multi-turn RL | RL environments | Planned |
| OpenAI self-serve fine-tuning, Cohere, Mistral, IBM watsonx.ai tuning, Databricks Foundation Model Fine-tuning, Fireworks managed jobs | No exporter | Retired by the vendor |

## Jurisdictions

regllm reads regulation from the United States, the European Union, the
United Kingdom, Singapore, India, Brazil, Japan, the United Arab Emirates and
Saudi Arabia. For each source it follows the source's own terms. Some sources
it may fetch. For others it never connects to the site, and reads only copies
you have obtained yourself.

| Jurisdiction | regllm can fetch | Read only from your own copies |
| --- | --- | --- |
| United States | eCFR, including SEC rules | |
| European Union | EUR-Lex | |
| United Kingdom | legislation.gov.uk | FCA Handbook |
| Singapore | Singapore Statutes Online, 03:00 to 07:00 Singapore time | MAS notices and guidelines |
| India | India Code, for your own use | SEBI, RBI, IFSCA |
| Brazil | Planalto, Banco Central do Brasil | CVM (the text may be shared) |
| Japan | e-Gov law search | FSA (the text may be shared), Japanese Law Translation |
| United Arab Emirates | UAE Capital Market Authority and VARA, for your own use | Federal laws, Central Bank of the UAE, DFSA, DIFC, ADGM |
| Saudi Arabia | Capital Market Authority, for your own use | Bureau of Experts laws, SAMA |

For most Gulf sources (the UAE and Saudi law portals, the Central Bank of the
UAE, DFSA, DIFC, ADGM and SAMA), and for the FCA, MAS, SEBI, RBI and IFSCA,
regllm never contacts the site and ships none of the text. You supply the
files. Sources marked "for your own use" are fetched on your request, and the
data built from them stays inside your firm. Every provision
records whether its text may be shared, and `regllm stats` shows which records
should stay inside your firm. This is our reading of each source's terms, not
legal advice: see [docs/legal-positions.md](docs/legal-positions.md) and
[docs/sources.md](docs/sources.md).

### Planned: South Korea, Australia and New Zealand

These three are on the roadmap. They are **not supported yet**: regllm has no
source for them today. The table shows what we plan, based on our reading of
each source's terms in December 2026. Each one has an open issue for its
source: South Korea (#165), Australia (#164) and New Zealand (#166).

| Jurisdiction | regllm would fetch | Read only from your own copies |
| --- | --- | --- |
| South Korea (planned) | Laws and Financial Services Commission rules from the Korean law portal (law.go.kr), in Korean, using your own free Open API key | Financial Supervisory Service material, English translations (unofficial) |
| Australia (planned) | Federal Register of Legislation, and APRA and ASIC documents that are openly licensed | Other ASIC material |
| New Zealand (planned) | New Zealand legislation, through the official legislation API with your own free key | Reserve Bank of New Zealand and Financial Markets Authority material |

In Korea and Australia the words of the law itself may be shared. For New
Zealand we expect the same, but have not yet read the terms first-hand.
Korea's Korean text is the official one; English versions are for reference
only.

Australia can already be reached in a small way through the `lexcore` source:
lexcore pins one part of the Corporations Act (section 911A, the need for a
financial services licence). regllm reads it, but keeps it inside your firm
until the Australian licence (CC BY 4.0) is added to
[docs/legal-positions.md](docs/legal-positions.md) as a source that may be
shared.

## For architects

If you are bringing regllm into a bank, insurer or asset manager, start here:

| Page | What it covers |
| --- | --- |
| [Overview](docs/architects/overview.md) | Where data goes, and exactly which code paths use the network |
| [Adoption checklist](docs/architects/checklist.md) | Try, review, mirror, pilot, train, evaluate |
| [Security review pack](docs/architects/security-review.md) | Egress, data at rest, secrets, licences, SBOM, grader limits |
| [Offline and mirrored install](docs/architects/install-offline.md) | Wheelhouse, internal package mirrors, proxies, git installs, container image |
| [AWS](docs/architects/deploy-aws.md), [Azure](docs/architects/deploy-azure.md), [Google Cloud](docs/architects/deploy-gcp.md), [On-prem](docs/architects/deploy-on-prem.md) | Pushing the exported files into your own tenant, and region choices |

regllm publishes no package or container image. You build it from source in
your own environment.

## For developers

Run every command from the repository root with `uv run`. `regllm <command>
--help` lists every flag.

| Command | What it does |
| --- | --- |
| `regllm fetch --source NAME ... -o DIR` | Fetch provisions from a named source into `DIR/<source>.jsonl`; `--overwrite` replaces that file if it exists |
| `regllm build DIR ... -o OUT` | Read provisions and write `records.jsonl`, `provisions.jsonl` and `rejected.jsonl` |
| `regllm validate OUT` | Run the schema and heuristic checks on a records file |
| `regllm stats OUT` | Count records by task, split, jurisdiction and redistribution position |
| `regllm export OUT --to TARGET -o DIR` | Write the files for one service, with a `README.md` of next steps |
| `regllm eval PREDICTIONS --records OUT` | Score a model's answers per task and overall |

```bash
regllm build examples/corpus -o out                        # records.jsonl + provisions.jsonl
regllm export out --to azure-foundry-sft -o export/azure   # files + README.md with the steps
# ... upload, train, collect the tuned model's answers ...
regllm eval predictions.jsonl --records out/records.jsonl  # score per task
```

### Build options

| Option | Default | What it changes |
| --- | --- | --- |
| `--records-from DIR` | none | Import finished records from `DIR/*.jsonl` instead of generating them; check against the loaded corpus and reassign splits ([input format](docs/schema.md#external-records)) |
| `--templates` | `requirement_qa,definition,compliance_check,comparison` | Comma-separated list of record types to generate |
| `--closed-book` | Off | Leave the provision text out of prompts |
| `--eval-fraction` | `0.2` | Set the share of provisions held out for evaluation (with `--split-by`, the share of records or groups) |
| `--max-items` | `3` | Cap definition and compliance-check items per provision |
| `--split-by` | `citation` | How splits are assigned: `citation` (per provision), `time` (in `metadata["timestamp"]` order) or `group:<metadata field>` (records sharing a value stay in one split). `time` records inherit `metadata["timestamp"]` from the `timestamp` of the provisions they cite: the latest when every cited provision has one, unset when any cited provision has none; no built-in source fills a provision's `timestamp` today, local provision files can set it. A custom `group:<field>` applies only to records that already carry that metadata key; the built-in group keys are `instrument` and `template` |
| `--split-at` | Off | With `--split-by time`: ISO 8601 cut-off; earlier records are train, the cut-off and later are eval (cannot be combined with `--eval-fraction`) |
| `--grounding-threshold` | `template=0.6`, `llm=0.3`, `human=0` | `KIND=SHARE`, repeatable: minimum share of answer words found in the cited text; also accepted by `regllm validate` ([details](docs/schema.md#grounding-thresholds)) |

By default splits are assigned per provision so that no held-out provision appears in a training record. `--split-by time` and `--split-by group:<field>` work on records instead, so the per-provision guarantee is dropped: the same provision can appear in both train and eval. `time` records get `metadata["timestamp"]` from the provisions they cite: the latest `timestamp` when every cited provision has one, unset when any cited provision has none (or the dates mix timezone-aware and naive values), and an existing `metadata["timestamp"]` is never overwritten. No built-in source fills a provision's `timestamp` today; local provision files can set it (Markdown front matter, JSON or JSONL), so `regllm build DIR --split-by time` works on dated local files while `regllm build examples/corpus --split-by time` still fails with missing timestamps. A custom `group:<field>` (anything other than the built-in metadata keys `instrument` and `template`) applies only to records that already carry that metadata key. `--split-by time` accepts the extended ISO 8601 forms `YYYY-MM-DD[(T| )HH:MM[:SS[.ffffff]]][Z|±HH:MM]` the same way on Python 3.10 to 3.13, and puts no eval record before any train record: a record whose timestamp equals `--split-at` goes to eval, and the `--eval-fraction` quantile never splits records sharing a timestamp (it warns when tied timestamps push the eval share far from the requested fraction). `--split-by group:<field>` never splits records that share `metadata[<field>]`. Missing or malformed timestamps and missing group fields fail the build with the count and first record ids; a cut-off or group value that leaves one split empty is an error.

```bash
uv run regllm build examples/corpus --templates requirement_qa,compliance_check --closed-book -o out
```

With the optional `llm` extra installed, `regllm build DIR --llm-model MODEL -o OUT`
adds model-written scenarios. Provider errors are counted per provision after
the provider client's retries; the build continues and saves usable template
and scenario records. The summary includes, for example:

```text
model step: 3 asked, 2 kept, 1 dropped (1 rate_limited)
```

Reasons include `rate_limited`, `server_error`, `timeout`, `connection_error`,
`provider_error`, `refused`, `truncated`, `not_json` and `missing_fields`.
`checks_failed` counts generated scenarios rejected by the heuristic checks;
their details are in `rejected.jsonl`. Counts refer to provision calls, excluding
internal retries. By default, the build exits non-zero if no model records are
kept. Use `--llm-max-failures N` to allow at most N dropped calls instead (`0`
makes any drop fail). All provisions are attempted and usable records are saved
before this exit policy is applied. Python callers can inspect
`BuildResult.llm_report` and `BuildResult.llm_failed`.

The same steps from Python:

```python
from regllm.export import export
from regllm.pipeline import build
from regllm.sources.local import LocalTextAdapter

result = build([LocalTextAdapter("examples/corpus")], out_dir="out")
export(result.records, "trl-sft", "export/trl-sft")
```

`make test` runs the test suite and `make lint` runs ruff.

## Related projects

regllm is part of [Esploro Group](https://github.com/esploro-group)'s open-source work on AI in regulated finance.

- **[lexcore](https://github.com/esploro-group/lexcore)**: regulation word for word, each provision pinned by a hash of its text. `--source lexcore` reads its corpus and refuses any provision whose text no longer matches ([#31](https://github.com/esploro-group/regllm/issues/31)).
- **[carveout](https://github.com/esploro-group/carveout)**: allow, block or escalate decisions that cite the exact clause. Its compliant and violation scenarios will become regllm eval cases ([#32](https://github.com/esploro-group/regllm/issues/32), planned).
- **[shadowdesk](https://github.com/esploro-group/shadowdesk)**: trading-desk software for your own account. `shadowdesk kb export-regllm` writes the lexcore provisions a desk has pinned, when lexcore stored their text, as regllm provision files, checking each text's SHA-256 against its pin first, so a team can build records for exactly the rules its desk cites.
- **[Governed by Design](https://github.com/esploro-group/governed-by-design)**: the open book series on AI agents in finance; regllm is on its [tools page](https://esploro-group.github.io/governed-by-design/tools/) under model risk and validation.
- **Curated lists:** [regulation as code](https://github.com/esploro-group/awesome-regulation-as-code) and [AI governance in finance](https://github.com/esploro-group/awesome-ai-governance-finance).

Read the [announcement](https://github.com/orgs/esploro-group/discussions/19) for the background, and ask questions in [Discussions](https://github.com/orgs/esploro-group/discussions).

## More documentation

- [Training integrations](docs/integrations.md): every service, its status and the steps
- [RL training environments](docs/environments.md): trainers where your code runs the rollouts
- [Sources](docs/sources.md): every source adapter, its flags and its limits
- [Record schema](docs/schema.md)
- [Legal position by jurisdiction](docs/legal-positions.md)

<!-- contributors:start -->
## Contributors

Thank you to everyone who has contributed:

<a href="https://github.com/charanreddy0006" title="charanreddy0006"><img src="https://github.com/charanreddy0006.png?size=96" width="48" height="48" alt="charanreddy0006"></a> <a href="https://github.com/laozhej" title="laozhej"><img src="https://github.com/laozhej.png?size=96" width="48" height="48" alt="laozhej"></a> <a href="https://github.com/dantebo3010" title="dantebo3010"><img src="https://github.com/dantebo3010.png?size=96" width="48" height="48" alt="dantebo3010"></a><a href="https://github.com/nurik0636" title="nurik0636"><img src="https://github.com/nurik0636.png?size=96" width="48" height="48" alt="nurik0636"></a><a href="https://github.com/Tanay1677" title="Tanay1677"><img src="https://github.com/Tanay1677.png?size=96" width="48" height="48" alt="Tanay1677"></a><a href="https://github.com/feige7007" title="feige7007"><img src="https://github.com/feige7007.png?size=96" width="48" height="48" alt="feige7007"></a><a href="https://github.com/sapeyasapeya-create" title="sapeyasapeya-create"><img src="https://github.com/sapeyasapeya-create.png?size=96" width="48" height="48" alt="sapeyasapeya-create"></a><a href="https://github.com/zjh2008" title="zjh2008"><img src="https://github.com/zjh2008.png?size=96" width="48" height="48" alt="zjh2008"></a><a href="https://github.com/5-Ar-k" title="5-Ar-k"><img src="https://github.com/5-Ar-k.png?size=96" width="48" height="48" alt="5-Ar-k"></a><a href="https://github.com/abdelrahmanwesamgad" title="abdelrahmanwesamgad"><img src="https://github.com/abdelrahmanwesamgad.png?size=96" width="48" height="48" alt="abdelrahmanwesamgad"></a><a href="https://github.com/Ganeshredd" title="Ganeshredd"><img src="https://github.com/Ganeshredd.png?size=96" width="48" height="48" alt="Ganeshredd"></a><a href="https://github.com/bashmohandes-ahmed" title="bashmohandes-ahmed"><img src="https://github.com/bashmohandes-ahmed.png?size=96" width="48" height="48" alt="bashmohandes-ahmed"></a><a href="https://github.com/briandicky09" title="briandicky09"><img src="https://github.com/briandicky09.png?size=96" width="48" height="48" alt="briandicky09"></a><a href="https://github.com/Rishigit222" title="Rishigit222"><img src="https://github.com/Rishigit222.png?size=96" width="48" height="48" alt="Rishigit222"></a><a href="https://github.com/yonyonyong-web" title="yonyonyong-web"><img src="https://github.com/yonyonyong-web.png?size=96" width="48" height="48" alt="yonyonyong-web"></a><a href="https://github.com/gaminbhoot" title="gaminbhoot"><img src="https://github.com/gaminbhoot.png?size=96" width="48" height="48" alt="gaminbhoot"></a><a href="https://github.com/jishnu1202" title="jishnu1202"><img src="https://github.com/jishnu1202.png?size=96" width="48" height="48" alt="jishnu1202"></a><a href="https://github.com/shivasync0" title="shivasync0"><img src="https://github.com/shivasync0.png?size=96" width="48" height="48" alt="shivasync0"></a><a href="https://github.com/GoodBoy20" title="GoodBoy20"><img src="https://github.com/GoodBoy20.png?size=96" width="48" height="48" alt="GoodBoy20"></a><a href="https://github.com/ayeshha-ak" title="ayeshha-ak"><img src="https://github.com/ayeshha-ak.png?size=96" width="48" height="48" alt="ayeshha-ak"></a><a href="https://github.com/Rewaskc02-lang" title="Rewaskc02-lang"><img src="https://github.com/Rewaskc02-lang.png?size=96" width="48" height="48" alt="Rewaskc02-lang"></a><a href="https://github.com/pizzaeaterman10" title="pizzaeaterman10"><img src="https://github.com/pizzaeaterman10.png?size=96" width="48" height="48" alt="pizzaeaterman10"></a><a href="https://github.com/AryaLolusare2712" title="AryaLolusare2712"><img src="https://github.com/AryaLolusare2712.png?size=96" width="48" height="48" alt="AryaLolusare2712"></a><a href="https://github.com/Lazorisnotgood" title="Lazorisnotgood"><img src="https://github.com/Lazorisnotgood.png?size=96" width="48" height="48" alt="Lazorisnotgood"></a><a href="https://github.com/aatif-hash" title="aatif-hash"><img src="https://github.com/aatif-hash.png?size=96" width="48" height="48" alt="aatif-hash"></a><a href="https://github.com/sultanofficial717" title="sultanofficial717"><img src="https://github.com/sultanofficial717.png?size=96" width="48" height="48" alt="sultanofficial717"></a><a href="https://github.com/gillimo" title="gillimo"><img src="https://github.com/gillimo.png?size=96" width="48" height="48" alt="gillimo"></a><a href="https://github.com/volkan-creator" title="volkan-creator"><img src="https://github.com/volkan-creator.png?size=96" width="48" height="48" alt="volkan-creator"></a><a href="https://github.com/Ayazdarjada" title="Ayazdarjada"><img src="https://github.com/Ayazdarjada.png?size=96" width="48" height="48" alt="Ayazdarjada"></a><a href="https://github.com/atirupati7" title="atirupati7"><img src="https://github.com/atirupati7.png?size=96" width="48" height="48" alt="atirupati7"></a><a href="https://github.com/ethan0714" title="ethan0714"><img src="https://github.com/ethan0714.png?size=96" width="48" height="48" alt="ethan0714"></a>

Want to join them? Pick a [good first issue](https://github.com/esploro-group/regllm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee), comment to claim it, and see [CONTRIBUTING.md](https://github.com/esploro-group/.github/blob/main/CONTRIBUTING.md).
Your merged work also counts toward **[Esploro talent](https://github.com/esploro-group/talent)**, the hub where organisations find and hire people who have shipped esploro-group projects.
<!-- contributors:end -->

## Licence

MIT. See [LICENSE](LICENSE).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/esploro-group/.github/main/profile/assets/wordmark-dark.png">
    <img src="https://raw.githubusercontent.com/esploro-group/.github/main/profile/assets/wordmark-light.png" alt="Esploro Group" width="200">
  </picture>
  <br>
  <sub>regllm is an open-source project of <a href="https://github.com/esploro-group">Esploro Group</a>.</sub>
</p>
