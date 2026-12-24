# Install behind a proxy, from a mirror, or air-gapped

regllm is a small Python package. Its only required dependency is PyYAML.
You can install it four ways inside a locked-down network. None of them needs
a package published by us: you build everything from the source you mirrored.

| Route | Network needed on the target | Use it when |
| --- | --- | --- |
| [Wheelhouse](#1-wheelhouse-air-gapped) | None | The target machines have no route to any package index |
| [Internal package mirror](#2-internal-package-mirror) | Your mirror only | You run Artifactory, Nexus or another PyPI mirror |
| [Git URL](#3-straight-from-git) | Your git server and your mirror | You mirror the repository into internal git |
| [Container image](#4-container-image) | None at run time | You deploy containers from an internal registry |

Checked with uv 0.12.5 and pip on Python 3.12.

For optional model-generated scenarios, include the `llm` extra and follow
[Run the scenario step on a model inside your network](local-model.md).
That guide covers the private endpoint, LiteLLM's import-time model-list
fetch and network isolation; `--offline` alone does not block model calls.

## 1. Wheelhouse (air-gapped)

On a machine that can reach PyPI or your mirror:

```bash
git clone <your-internal-mirror-of>/regllm.git && cd regllm
scripts/build-wheelhouse.sh wheelhouse                    # or: make wheelhouse
REGLLM_EXTRAS="llm" scripts/build-wheelhouse.sh wheelhouse  # include optional extras
```

The script:

1. builds the regllm wheel (`uv build --wheel`);
2. exports the runtime dependencies from `uv.lock` with their hashes
   (`uv export --frozen --no-dev --no-emit-project --format requirements.txt`);
3. downloads those wheels for the target platform with `pip download`
   (uv has no download command, so the script runs pip through `uvx`);
4. writes `SHA256SUMS` for every file.

| Setting | Default | Meaning |
| --- | --- | --- |
| `TARGET_PYTHON` | `3.12` | Python version on the target machines (3.10 to 3.13 are supported) |
| `TARGET_PLATFORMS` | `manylinux_2_28_x86_64 manylinux_2_17_x86_64` | pip platform tags the targets accept. pip does not widen a tag to older compatible ones, so list each. Use the `_aarch64` tags for Arm Linux, `win_amd64` for Windows |
| `REGLLM_EXTRAS` | none | `llm` (model-generated scenarios) |

Copy the directory across, then on the target:

```bash
cd wheelhouse && sha256sum -c SHA256SUMS && cd ..
python -m venv .venv && . .venv/bin/activate
pip install --no-index --find-links wheelhouse --require-hashes -r wheelhouse/requirements.txt
pip install --no-index --no-deps wheelhouse/regllm-*.whl
regllm --version
```

We tested this route end to end: the wheelhouse was installed and
`regllm build` ran inside a container started with `--network none`.

## 2. Internal package mirror

Point uv or pip at your mirror. Both read these variables:

| What | uv | pip |
| --- | --- | --- |
| Package index | `UV_DEFAULT_INDEX=https://<mirror>/simple` (`UV_INDEX_URL` still works but is deprecated) | `PIP_INDEX_URL=https://<mirror>/simple` |
| Proxy | `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY` | the same |
| Corporate CA bundle (TLS inspection) | `SSL_CERT_FILE=/path/corp-ca.pem`, or `UV_SYSTEM_CERTS=1` to use the operating system's store (older uv releases: `UV_NATIVE_TLS=true`) | `PIP_CERT=/path/corp-ca.pem` |
| No network at all | `UV_OFFLINE=1` | `--no-index` |

**Important:** `uv sync --frozen` downloads the exact files recorded in
`uv.lock`, which point at `files.pythonhosted.org`. It does not use
`UV_DEFAULT_INDEX` for those files (we checked this with uv 0.12.5). To install
through a mirror and keep the lockfile's pinned versions and hashes, go through
the exported requirements file instead:

```bash
export UV_DEFAULT_INDEX=https://<mirror>/simple
uv export --frozen --no-dev --no-emit-project --format requirements.txt -o requirements.txt
uv venv && uv pip install --require-hashes -r requirements.txt
uv pip install --no-deps .
```

The Dockerfile does the same thing.

## 3. Straight from git

Mirror the repository into your own git server and pin a commit:

```bash
uv tool install "regllm @ git+https://<internal-git>/regllm.git@<commit-sha>"
pip install "regllm @ git+https://<internal-git>/regllm.git@<commit-sha>"
pip install "regllm[llm] @ git+https://<internal-git>/regllm.git@<commit-sha>"   # with an extra
```

The public repository is `https://github.com/esploro-group/regllm`. A git
install builds the wheel, so your mirror also needs the build backend
(`hatchling`). Versions installed this way are resolved by pip or uv, not
taken from `uv.lock`; use routes 1, 2 or 4 when you need the locked set.

## 4. Container image

We do not publish an image. Build it from the `Dockerfile`, then push it to
your registry:

```bash
docker build -t regllm:0.1.0 .
docker tag regllm:0.1.0 <your-registry>/<team>/regllm:0.1.0
docker push <your-registry>/<team>/regllm:0.1.0
```

| Build argument | Default | Use |
| --- | --- | --- |
| `PYTHON_IMAGE` | `python:3.12-slim-trixie@sha256:d3483490…` | Point at your registry's copy of the base image |
| `UV_IMAGE` | `ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844…` | Point at your registry's copy of the uv image |
| `UV_DEFAULT_INDEX` | public PyPI | Your package mirror |
| `REGLLM_EXTRAS` | none | `llm` |

```bash
docker build \
  --build-arg PYTHON_IMAGE=<your-registry>/python:3.12-slim-trixie@sha256:<digest> \
  --build-arg UV_IMAGE=<your-registry>/astral-sh/uv:0.12.5@sha256:<digest> \
  --build-arg UV_DEFAULT_INDEX=https://<mirror>/simple \
  --build-arg HTTPS_PROXY=$HTTPS_PROXY \
  --secret id=ca,src=/path/corp-ca.pem \
  -t regllm:0.1.0 .
```

If you copy the base images into your registry with a tool that rewrites the
manifest, the digest changes; use the digest your registry shows. If your
build host's Docker network cannot resolve DNS, add `--network host` to
`docker build`.

The image runs as user 10001, has `regllm` as its entrypoint and needs no
network at run time. The example corpus is under `/opt/regllm-examples`:

```bash
docker run --rm --network none -v "$PWD/out:/work" <your-registry>/<team>/regllm:0.1.0 \
  build /opt/regllm-examples/corpus -o /work/records
```

The mounted directory must be writable by uid 10001, or add
`--user "$(id -u):$(id -g)"`.

## Software bill of materials

Produce it yourself, offline, from the lockfile:

```bash
make sbom      # uv export --frozen --no-dev --format cyclonedx1.5 -> out/sbom.cdx.json
```

uv's CycloneDX export is marked experimental by uv. It lists names, versions
and package URLs but not licences. For licences, scan the installed
environment with your firm's usual tool. See [security-review.md](security-review.md).
