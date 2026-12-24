# regllm for architects: overview

regllm is a command-line tool that runs inside your own environment. It reads
regulation text, writes training and test files, and scores a model's answers.
It does not train or host models. Training happens on a fine-tuning service in
your own cloud account, or on your own hardware, under your own controls.

Read [What regllm can and cannot do](../scope.md) before planning a pilot.

## Where the data goes

```mermaid
flowchart LR
    subgraph yours["Your environment (laptop, VM, container)"]
        src["Regulation text<br/>(files you supply)"]
        reg["regllm build / export / eval"]
        out["JSONL training and eval files<br/>grader code<br/>provenance.jsonl"]
        src --> reg --> out
    end
    llm["Model API you choose<br/>(only with --llm-model)"]
    subgraph tenant["Your cloud tenant or on-prem cluster"]
        store["Your storage<br/>(S3, Blob, GCS, file share)"]
        ft["Fine-tuning service<br/>(Bedrock, Foundry, Vertex, TRL...)"]
        grader["regllm grader you deploy<br/>(Lambda, python grader, Cloud Run)"]
        store --> ft
        ft <--> grader
    end
    reg -. "opt-in only" .-> llm
    out -- "you upload, with the vendor's own CLI" --> store
    ft -- "tuned model answers" --> preds["predictions.jsonl"]
    preds --> reg
```

1. **Text in.** You point `regllm build` at regulation text. In this version
   the tool reads files from a local directory.
2. **Files out.** regllm writes JSON Lines files, a grader for the target
   service, a `README.md` with the next steps, and a `provenance.jsonl` file
   that ties every row to its source.
3. **Upload.** You copy the files into your own tenant with the vendor's own
   CLI or console. regllm never uploads anything and holds no cloud
   credentials.
4. **Train.** The vendor's service runs the job in your account.
5. **Score.** You collect the tuned model's answers and run `regllm eval`
   locally.

## Which code makes network calls

Checked by searching the source for HTTP, socket and SDK imports at the
commit that added this page.

| Code path | Network call | When |
| --- | --- | --- |
| `regllm fetch --source` `ecfr`, `eurlex`, `uk-legislation`, `sg-statutes`, `india-code`, `br-planalto`, `br-bcb`, `jp-egov`, `uae-cma`, `vara`, `ksa-cma` (and `regllm build` with the same flags, without `--path`) | To that source's official site only, with an honest `regllm` User-Agent, rate limits and, for Singapore, the 03:00 to 07:00 SGT window. Honours `HTTPS_PROXY`, `NO_PROXY`, `SSL_CERT_FILE` | Only when you name a network source and don't pass `--path` |
| `regllm fetch` / `build --source` `fca`, `mas`, `sebi`, `rbi`, `ifsca`, `br-cvm`, `jp-fsa`, `jp-jlt`, `uae-federal`, `cbuae`, `dfsa`, `difc`, `adgm`, `ksa-boe` or `sama`, or any `--path` | None. Reads your files | Always |
| `regllm build` on a local corpus (default) | None | Always. It reads local files and writes local files |
| `regllm build --llm-model <name>` | To the model API you name, through `litellm`. Provision text is sent to that API. See [running a local model](local-model.md). On import, `litellm` also fetches a model list from `raw.githubusercontent.com` unless you set `LITELLM_LOCAL_MODEL_COST_MAP=True` | Only when you pass `--llm-model` and have installed the `llm` extra |
| `regllm validate`, `stats`, `export`, `eval` | None | Always |
| Generated `lambda_grader/handler.py` | None | Runs in your AWS account |
| Generated `lambda_grader/rlaif_handler.py` | Calls Amazon Bedrock `converse` in your account, with the model in `JUDGE_MODEL_ID` | Only if you deploy this optional variant |
| Generated `cloud_run/main.py` | Listens for HTTP requests; makes no outbound calls | Runs in your Google Cloud project |
| Generated `grader.json` / `grader.py`, `reward.py`, `mlflow_scorer.py` | None | Run inside the training service or your own process |
| Tests | No outside network. The optional local-model test uses real LiteLLM against a loopback HTTP server; other sockets remain blocked | CI and local runs |

`--offline` or `REGLLM_OFFLINE=1` makes every network source refuse to
connect, so an air-gapped source fails loudly instead of trying the network.
These guards do not block model calls made with `--llm-model`; use endpoint
configuration and network controls as described in the [local-model guide](local-model.md).
Re-run the check below when you take a new version.

```bash
grep -rnE "urllib|requests|httpx|http\.client|socket|litellm|boto3|urlopen" regllm/
```

## Next pages

| Page | For |
| --- | --- |
| [checklist.md](checklist.md) | The adoption steps, in order |
| [security-review.md](security-review.md) | Your architecture and security review board |
| [install-offline.md](install-offline.md) | Mirrors, proxies, air-gapped installs and the container image |
| [deploy-aws.md](deploy-aws.md), [deploy-azure.md](deploy-azure.md), [deploy-gcp.md](deploy-gcp.md), [deploy-on-prem.md](deploy-on-prem.md) | Getting the exported files into your tenant |
