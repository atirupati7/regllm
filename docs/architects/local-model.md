# Run the scenario step on a model inside your network

`regllm build --llm-model` sends each provision's text to the server you
point it at, through the optional LiteLLM dependency. Run that server inside
your network when the corpus must stay there. The model step stays off unless
you pass `--llm-model`; the core package still needs only PyYAML.

**`--offline` and `REGLLM_OFFLINE=1` guard source downloads, not model calls.**
They do not prevent a model request to a public endpoint. The URL, server's
own configuration and network controls determine where the text goes.

## Choose a server and model

Any server implementing OpenAI-compatible `POST /v1/chat/completions` can
provide the interface regllm uses. Examples, without a preferred server:

| Server | OpenAI-compatible interface | Authentication |
| --- | --- | --- |
| [mullama](https://github.com/local-llm-net/mullama) | Its `/v1` routes | Enable bearer-token enforcement on the server |
| [llama.cpp `llama-server`](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) | Its `/v1` routes | Configure the server's API key |
| [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) | Its OpenAI-compatible server | Configure the server's API key |
| [Ollama](https://docs.ollama.com/api/openai-compatibility#local-server-usage) | The local server's `/v1` routes | The local endpoint ignores the client key; restrict access or put an authenticated proxy in front |

Download and approve the server, model weights and optional dependencies
before disconnecting. Review the model's licence, record revisions and
checksums, and use a local weights path rather than an automatic download.
A local server can itself forward requests to cloud models: check its model
configuration and deny its external egress too.

Pick an instruction-tuned model that follows JSON instructions, quotes the
provision and fits the provision plus prompt and answer in its context window.
Budget RAM/VRAM for weights, context and concurrent requests. Quantization
reduces memory use but can affect quality. Start with a fictional pilot,
measure usable scenarios and review grounding before choosing a size for your
hardware. A tiny model is a transport smoke test; expect it to drop most or
all items. More parameters alone do not prove compliance accuracy.

## Point regllm at the local endpoint

Install the `llm` extra using your [wheelhouse or mirror](install-offline.md).
For a source checkout with dependencies already available, this is the same
optional environment used in the check below:

```bash
uv sync --locked --extra llm
. .venv/bin/activate
```

Start your chosen server with a locally stored model. Bind it to `127.0.0.1`
when regllm runs on the same machine. For another machine use an approved
private address, authenticated TLS and a firewall allowing only the required
clients. Use that server's model identifier, as returned by `/v1/models`.
For the smoke test below, the server used port 18084 and the alias
`northmere-smoke`:

```bash
export OPENAI_API_BASE=http://127.0.0.1:18084/v1
export OPENAI_API_KEY=northmere-test-only
export LITELLM_LOCAL_MODEL_COST_MAP=True
export NO_PROXY=127.0.0.1
curl --fail --silent --show-error \
  -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_API_BASE/models"
regllm build --offline docs/demos/fictional-rules \
  --llm-model openai/northmere-smoke -o out/local-model
regllm validate out/local-model
regllm stats out/local-model
```

Replace the test token with the bearer token configured on your server.
`OPENAI_API_BASE` includes `/v1`, not `/chat/completions`. The `openai/`
prefix selects LiteLLM's OpenAI-compatible client; the rest is the served
model's exact name. Avoid proxy settings that send the private endpoint to an
external proxy; adapt `NO_PROXY` to your approved model host.

Set `LITELLM_LOCAL_MODEL_COST_MAP=True` **before the first LiteLLM import**,
including imports in notebooks or long-running Python processes. It uses the
bundled cost map instead of fetching it from the internet. It is not a
network firewall. Start a fresh process if LiteLLM was already imported.

Read the model summary separately from the total record count:

```text
model step: 3 asked, 0 kept, 3 dropped (3 not_json)
```

`asked` counts provisions sent for scenario generation, not provider retries.
`dropped` includes unusable replies and scenarios rejected by the heuristic
checks. `not_json` includes malformed JSON, `missing_fields` missing or empty
question/answer strings, `truncated` a length-limited reply, and `checks_failed`
a generated record that failed checks. Template records can still be kept
when every scenario is dropped. By default that case exits with status 1
**after writing the output files**; `--llm-max-failures` can set a stricter or
more permissive dropped-item limit. Investigate failures and model quality
before relaxing the limit.

## Prove the network boundary

An environment variable is not proof of isolation. Run regllm in a container
whose only peer is the model server, with external egress denied. Prebuild
images and stage weights before applying the boundary. Do not mount cloud
credentials, personal model configuration or the Docker socket into either
container.

The following Docker recipe uses a dedicated internal bridge in
[`isolated` gateway mode](https://docs.docker.com/engine/network/port-publishing/#gateway-modes).
That mode also removes the bridge's host address; plain `--internal` alone
can still expose host services. Use a Docker Engine supporting this mode,
choose an unused subnet, and attach only these two containers. No host ports
are published. The model listens on its container interface so its single
peer can reach it; this differs from the native loopback setup above.

With `MODEL_DIR` set to the approved model directory containing the GGUF
named below, run these commands from the regllm checkout. The image build
and pull need your approved package/image sources; the subsequent containers
have no external route. This is a reproducible tiny-model check, not a server
recommendation. The image digest identifies the exact official server image
used for this check.

```bash
SERVER_IMAGE=ghcr.io/ggml-org/llama.cpp@sha256:f023d5250214d4f28efa3edba6d095d8fe60cd8717d18f195135bf51827c4170
docker build --build-arg REGLLM_EXTRAS=llm -t regllm:local-model .
docker pull "$SERVER_IMAGE"
docker network create --internal --subnet 172.30.84.0/24 \
  -o com.docker.network.bridge.gateway_mode_ipv4=isolated regllm84-model
docker run -d --name regllm84-server --network regllm84-model --ip 172.30.84.2 \
  --cpus 1 --memory 512m --cap-drop ALL --security-opt no-new-privileges \
  --mount "type=bind,src=$MODEL_DIR,dst=/models,readonly" \
  "$SERVER_IMAGE" --model /models/SmolLM2-135M-Instruct-Q4_0.gguf \
  --host 0.0.0.0 --port 8080 --api-key northmere-test-only --alias northmere-smoke \
  --threads 1 --ctx-size 1024 --parallel 1 --batch-size 128 --gpu-layers 0 --n-predict 256
docker logs regllm84-server
```

Wait for the server log to report that the model is loaded. Probe the model
and the denied external route from the same image and network as the build.
This sends only a model-list request, with no corpus text, and attempts a TCP
connection to a public IP without sending any application data:

```bash
docker run --rm --network regllm84-model --dns 127.0.0.1 \
  --cpus 1 --memory 768m --cap-drop ALL --security-opt no-new-privileges \
  --entrypoint python regllm:local-model -c 'import socket, urllib.request
print(open("/proc/net/route").read())
request = urllib.request.Request("http://172.30.84.2:8080/v1/models",
    headers={"Authorization": "Bearer northmere-test-only"})
print(urllib.request.urlopen(request, timeout=5).read().decode())
s = socket.socket(); s.settimeout(2)
try:
    s.connect(("1.1.1.1", 443))
except OSError as exc:
    print("external connection blocked:", exc)
else:
    raise AssertionError("external egress was possible")
finally:
    s.close()'
docker run --name regllm84-build --network regllm84-model --dns 127.0.0.1 \
  --cpus 1 --memory 768m --cap-drop ALL --security-opt no-new-privileges \
  --mount "type=bind,src=$PWD/docs/demos/fictional-rules,dst=/corpus,readonly" \
  --mount type=volume,src=regllm84-out,dst=/work \
  -e OPENAI_API_BASE=http://172.30.84.2:8080/v1 \
  -e OPENAI_API_KEY=northmere-test-only -e LITELLM_LOCAL_MODEL_COST_MAP=True \
  regllm:local-model build --offline /corpus --llm-model openai/northmere-smoke -o /work/out
docker run --rm --network none --mount type=volume,src=regllm84-out,dst=/work \
  regllm:local-model validate /work/out
docker cp regllm84-build:/work/out out/local-model-container
```

The probe should show only the subnet route (no default gateway), an
authenticated model list, and a blocked external connection. The numeric
model address avoids external DNS; `--dns 127.0.0.1` prevents external DNS
forwarding. The build can exit 1 for this tiny model while writing usable
template rows. Copy those rows before removing the task containers and volume:

```bash
docker rm -f regllm84-build regllm84-server
docker network rm regllm84-model
docker volume rm regllm84-out
```

For a model on a separate approved host, have your network team provide the
equivalent default-deny policy allowing only its address and API port, including
DNS/proxy handling. Inspect routes and denied connections as well as model
access logs or packet captures during the fictional pilot. Enforce the same
boundary on the model server, and review prompt logging and retention. A
successful connection test alone does not prove isolation.

## What was checked

Checked on 2026-12-24 (UTC). The fictional
[Northmere corpus](../demos/fictional-rules/) was the only model input. No hosted model, real regulation or personal data was used.
The transport checks do not establish that a model produces useful datasets.

The native check used Python 3.12, LiteLLM 1.114.2, llama.cpp b13679 on
macOS arm64, two CPU threads, one slot, a 1024-token context and a 256-token
reply limit, with GPU offloading disabled. Its command, after setting
`LLAMA_SERVER` to the verified binary and `MODEL_PATH` to the local GGUF:

```bash
"$LLAMA_SERVER" --model "$MODEL_PATH" --host 127.0.0.1 --port 18084 \
  --api-key northmere-test-only --alias northmere-smoke \
  --threads 2 --threads-batch 2 --ctx-size 1024 --parallel 1 \
  --batch-size 128 --gpu-layers 0 --device none --no-op-offload --n-predict 256
```

The build reported `3 asked, 0 kept, 3 dropped (1 checks_failed, 2 truncated)`
and exited 1. Its 18 template records passed validation. Generation is
nondeterministic, so failure reasons can vary. This tiny model was deliberately
used to verify the path and visible failure reporting, not recommended for
production.

Weights: [bartowski's community Q4_0 quantization](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c)
of [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
(Apache-2.0), 91,893,088 bytes. SHA256 of
`SmolLM2-135M-Instruct-Q4_0.gguf`:
`bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`,
verified against the model repository's LFS metadata. The official
[llama.cpp b13679 macOS arm64 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13679)
archive was verified against its GitHub asset SHA256:
`31f03a50fc1ac03d5e8ce485efe79b732dd4e1052aab53807d0b4e0d70cf5126`.

The container check used Docker Engine 29.5.2 on Linux arm64 in an isolated
2-CPU, 2-GiB VM. The pinned server image reported build 13642, commit
`b580dc116`. The probe reached the model and failed the external connection
with `Network is unreachable`; the build reported `3 asked, 0 kept, 3 dropped
(1 not_json, 2 truncated)`, exited 1, and wrote 18 template records that passed
validation. Re-running the written container recipe produced three truncated
replies and again preserved 18 valid template records. No host ports were published. These are transport and failure
visibility results, not model-quality benchmarks.

CI uses a fake OpenAI-compatible HTTP server listening on `127.0.0.1` with
real LiteLLM in a fresh subprocess. The subprocess blocks all other socket
connections and DNS lookups before importing LiteLLM. It checks the endpoint,
bearer token and model name, writes real scenario records for valid replies,
and checks the dropped count and exit status for malformed JSON. The test
skips without LiteLLM; the development dependency group installs it for CI. This checks
client wiring without downloading a real model in CI.
