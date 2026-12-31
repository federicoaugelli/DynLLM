# DynLLM

Agnostic OpenAI-compatible proxy for dynamic model loading and unloading.

DynLLM sits between your OpenAI-compatible client (OpenWebUI, LangChain, curl, …) and
your OpenAI-compatible HTTPS providers or local inference backends (llama.cpp, OpenVINO Model Server, NeutronStar, plus an
in-process PII privacy filter). It automatically loads models on demand, tracks VRAM
usage, evicts models when memory is tight, and unloads idle models after a configurable
timeout.

---

## Features

- **[Authenticated chat gateway](#authenticated-chat-gateway)** – per-client aliases for local and online models, a shared catalog, streamed tool calls and optional privacy masking
- **OpenAI-compatible API** – `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech`, `/v1/images/generations`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone`, `/v1/models`
- **litellm guardrail API** – `/beta/litellm_basic_guardrail_api` for PII masking via the in-process privacy filter
- **Dynamic loading** – models are started on first request and stopped when idle
- **VRAM budgeting** – LIFO eviction keeps total GPU memory within a configured limit
- **VRAM loans** – a `lane: big` model with a `lease` (NeutronStar) stays on the GPU and lends spare VRAM to guest models (OCR, ASR, image generation, small LLMs) instead of being evicted; the VRAM is returned before the big model's next request
- **Multi-backend** – supports llama.cpp (GGUF), OpenVINO Model Server (IR: LLM, ASR, TTS, image generation and CV), the `privacy_filter` PII-masking backend, and NeutronStar (`ns-server`, MoE inference for Intel Arc)
- **Per-model idle timeout** – override the global timeout per model, or set `inf`/`-1` to never auto-unload
- **Startup preloading** – specify models to load when DynLLM starts
- **Safe mid-generation** – idle and memory-pressure eviction skip active requests, including streams. The [lender priority rule](#vram-loans-big-model--guests) applies when a lender reclaims VRAM
- **Persistent state** – SQLite database survives restarts; stale states are healed on startup
- **systemd integration** – ships with a ready-made unit file and installer script

---

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- For [remote chat only](#authenticated-chat-gateway), supply an HTTPS provider and credentials. Local inference needs the corresponding backend installed.
  - **llama.cpp** – build `llama-server` from [ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)
  - **OpenVINO Model Server** – see the [OVMS installation guide](https://docs.openvino.ai/2024/ovms_docs_deploying_server.html). ASR, TTS and image generation require a recent OVMS build (Kokoro TTS needs 2026.3+).
  - **Privacy filter** (optional, `backend: privacy_filter`) – needs the `transformers` and `torch` Python packages
  - **NeutronStar** (optional, `backend: neutronstar`) – build `ns-server` from the NeutronStar
    project (`cargo build --release --bin ns-server`, optionally `scripts/deploy.sh`); it needs
    the OpenVINO runtime and Intel GPU compute-runtime on the host
  - **Strata** (optional, `backend: strata`) – SYCL engine for Intel Arc; build it under `/opt/strata`
    and point `backend.strata_binary` at its `run-server.sh`, which sources oneAPI's `setvars` and
    puts the vendored Level Zero loader first (the stock 1.16 loader segfaults the 2026.2 runtime)

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/youruser/DynLLM
cd DynLLM
uv sync

# 2. Create a config
cp config.example.yaml config.yaml
# Edit config.yaml – set total_vram_mb, add your models

# 3. Run
uv run dynllm
# or with an explicit config path:
uv run dynllm --config /path/to/config.yaml
```

The proxy starts on `http://0.0.0.0:8000` by default.

---

## Authenticated chat gateway

Existing local configurations keep their direct model names and endpoints.
For a cloud-only server, save the following as `gateway.yaml`. The upstream ID,
limits and capabilities illustrate the mapping. Check them against your plan.

```yaml
server: {host: 127.0.0.1, port: 8000}
providers:
  tokenplan:
    type: openai_compatible
    base_url_env: TOKENPLAN_BASE_URL
    api_key_env: TOKENPLAN_API_KEY
remote_models:
  - name: deepseek-v4.1-flash-1214
    alias: deepseek-v4-flash
    provider: tokenplan
    context_window: 200000
    max_output_tokens: 16384
    allow: [chat, streaming, tools, usage]
  - name: glm-5.4
    provider: tokenplan
    operation: chat
    context_window: 200000
    max_output_tokens: 16384
    allow: [chat, streaming, tools, usage]
clients:
  interactive:
    credential_env: DYNLLM_CLIENT_KEY
    aliases: [deepseek-v4-flash, glm-5.4]
    allow: [chat, streaming, tools, usage]
```

Set `TOKENPLAN_BASE_URL` to the provider's HTTPS API root including its version
prefix (for example `https://provider.example/v1`). DynLLM appends
`/chat/completions`. Supply `TOKENPLAN_API_KEY` and an independent
`DYNLLM_CLIENT_KEY` through the server environment. Give the client only its
own key. Use a protected transport for access beyond loopback.

For a private environment file, add `gateway_env_file: gateway.env` at the
top level. Use a file readable only by the service account (mode `0600`)
with one `NAME=value` per line. Relative paths resolve beside the YAML file.
Process environment variables take precedence. File values stay in the
gateway and shell expansion is disabled.

```bash
uv run dynllm --config gateway.yaml
```

Run these commands in a second shell with the client key set. Discovery makes
no inference requests. The final command sends a prompt to the configured provider.

```bash
curl -H "Authorization: Bearer $DYNLLM_CLIENT_KEY" http://127.0.0.1:8000/v1/catalog
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $DYNLLM_CLIENT_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

### Routing and access

See the [versioned endpoint matrix and acceptance tests](docs/gateway-v2.md),
[isolated staging example](examples/gateway-stage.yaml) and
[optional Pi integration](pi/README.md).

- Each local or remote model has one public ID by default. If `alias` is set,
  it replaces `name` in discovery and chat. Otherwise clients use `name`.
  The remote provider receives `name` unless `upstream_model` overrides it.
  Supply the provider's raw model ID without a transport prefix.
- Give each entry in `clients` its own bearer credential and list the
  permitted **public IDs** under `clients.<id>.aliases`. This grants access to
  `GET /v1/models`, `GET /v1/models/{id}`, `GET /v1/catalog` and `POST /v1/chat/completions` for its
  assigned models. A hidden physical name cannot be used to bypass an alias.
- The optional top-level `aliases` mapping still supports several explicit
  profiles for a shared worker. These replace its default ID. Combining
  this mapping with an inline alias for the same target is rejected.
- Set `admin_credential_env` for `/admin/*` and `local_credential_env` for
  existing non-chat services such as System One, audio and KServe. Each is
  a separate optional key. Omitted keys leave the corresponding routes
  inaccessible. In exclusive mode LLMs require an explicit list of
  `service_operations` on the physical local model for the service credential.
  For example, `[responses, kserve]` allows those two operations for an
  OpenVINO LLM under its public model ID. Chat keys grant neither operation.
- To include a local model, grant its public ID to a client. The target
  must be enabled with `model_type: llm`. Multiple profiles share
  the physical worker and its VRAM accounting. Configure `context_window`
  and `max_output_tokens` on the alias or under the local model's `chat`
  section. The gateway also respects llama.cpp `context_size` and NeutronStar
  `ns_max_seq`. See [the mixed example](config.example.yaml).
- For an existing trusted LAN installation, `legacy_local_api: true` preserves
  the original local API alongside authenticated remote chat. Local inference
  and administration remain open to anyone who can reach the server unless
  separate service or admin credentials are configured. Local chat stays
  public in this mode. Keep the port private. Clients without a valid chat
  key see only local models in `/v1/models`. An authorized client also sees
  its remote models. The protected `/v1/catalog` covers remote profiles only.
  Leave this option off (the default) to enforce gateway policies on local chat.
- Catalog metadata includes the alias, location, capabilities, effective
  limits and an opaque revision. Cache privately per endpoint and identity
  with `ETag` and `If-None-Match`. Send the optional `X-DynLLM-Revision`
  with chat to reject a stale view before forwarding. Revisions change on
  restart and after each successful gateway reload. Refresh the catalog on 409.

### Gateway hot reload

The gateway rereads its original YAML path and `gateway_env_file` on explicit
reload. Replace completed files atomically before requesting a reload.
Process environment variables still take precedence over file values.
Check the configuration and credential references offline with
`uv run dynllm --config gateway.yaml --check-config`. This does not start
workers, access the database or call a provider.

For a running gateway with `admin_credential_env` configured, the following
commands validate changes against the live configuration and then apply them.
Both require the current admin bearer key, including on legacy LAN installations.

```bash
curl -fsS -X POST -H "Authorization: Bearer $DYNLLM_ADMIN_KEY" http://127.0.0.1:8000/admin/gateway/check
curl -fsS -X POST -H "Authorization: Bearer $DYNLLM_ADMIN_KEY" http://127.0.0.1:8000/admin/gateway/reload
```

On Unix, the single-process `dynllm` CLI also accepts `SIGHUP` when the gateway
is enabled. This works without an HTTP admin key. Send the signal only to a
running version that supports it. Check the service log for the result.

Reload covers providers, keys, remote models, aliases, client permissions,
privacy selection and timeout, and local LLM chat profiles outside legacy
mode. Server settings, physical workers and changes to legacy mode require
a restart. A reload that would remove access controls from legacy admin or
service endpoints also requires a restart. Choose a new cloud alias when
migrating a local model. DynLLM reserves local names in the SQLite table
`gateway_local_ids`, including after removal and restart. Keep the same
persistent `db_path` across migrations. A fresh database or `:memory:`
cannot protect names used before startup.

Failed validation or pool initialization leaves the active configuration
intact. Validation does not test upstream credentials against a live provider.
Requests in progress finish on their original configuration and connection
pools. New requests use the updated permissions and credentials immediately.
Metrics remain accessible across reloads while the client ID and key stay
the same.

### Chat options

The gateway accepts text messages and function calls. A target enables
`chat` and `streaming` by default. List the full set in `allow` to opt into
`tools`, `usage` (stream options) or `reasoning` with verified
`reasoning_efforts`. Put these fields on the remote model or under a local
model's `chat` section. The alias and client can narrow access. An omitted
alias `allow` inherits standard capabilities. For NeutronStar only, explicitly
allow `thinking_budget` on the target, alias and client and set
`max_thinking_tokens` on the target.

The separate `reasoning_history` grant allows replay of one assistant
reasoning field per message. It grants no control over effort. Limit
`reasoning_efforts` further on an alias or client as needed. Grant `images`
for user `image_url` input on a verified vision target. Set `interactive: false`
on specialist chat targets such as OCR to exclude them from the Pi selector.
These settings are enforced independently of the client's transport.

`store: false` passes through by default. Use `store_false: omit` only for
targets where omission guarantees the same behavior. The gateway rejects
`store: true`. Check the provider's separate retention policy before sending
sensitive data.

The smallest configured limits apply. The gateway enforces the output cap,
including when omitted from the request. It advertises the context window
for client budgeting and leaves prompt tokenization to the engine. Either
`max_tokens` or `max_completion_tokens` is accepted. Set the remote model's
`output_token_field` to the spelling the provider requires (default
`max_tokens`). Target and alias `defaults` support temperature, top_p,
max_tokens, reasoning_effort and thinking_budget. Authorized request values
override alias defaults, which override target defaults. Unknown options
and ambiguous duplicates are rejected.

Each provider has an independent HTTP pool. Unfiltered cloud calls bypass
local model acquisition. DynLLM keeps the public alias in JSON and SSE
responses, forwards `429` and `Retry-After`, and never retries a turn,
follows redirects or switches providers. Gateway errors use `error.code`
with HTTP 400 for invalid options, 401 for invalid credentials, 403 for
denied capabilities, 404 for hidden models, 409 for stale revisions,
502 for transport failures, 503 for temporary unavailability and 504 for
upstream timeouts. Once streaming starts, transport failures produce an
SSE error payload. Individual SSE events are limited to 4 MiB.

### Chat metrics

Chat responses carry a server-generated `X-Request-ID`, including for SSE.
Use the same bearer credential to fetch the record after the response ends.
The server keeps up to 1,024 completed requests per process for 15 minutes.
Restarting clears the measurements. The store holds timings, identifiers,
counts and outcomes only. Prompts, replies, credentials, tool arguments and
PII replacements stay out of telemetry.

| Endpoint | Scope |
|---|---|
| `GET /v1/metrics/{request_id}` | Single request for the current identity. Expired and other clients' IDs return 404. |
| `GET /v1/metrics` | Per-model averages, token totals, sample counts and outcomes for the current identity |
| `GET /admin/metrics` | Aggregate anonymous local traffic under the existing admin access rules |

The gateway measures elapsed time through the end of the response. `wait_ms`
includes local model acquisition and loading. `privacy_ms` includes filter
acquisition, classification and release. `first_visible_ms` measures time to
the first outgoing text, refusal or tool call. Reasoning-only deltas are
excluded. For buffered JSON this measures delivery of the completed message.
`tokens_per_second` divides reported completion tokens by total request time
and includes network and preparation time. Timing averages use successful
requests. Token totals count available samples, including partial usage.
Absent usage stays `null`. For providers that support it, request
`"stream_options": {"include_usage": true}` when streaming. Outcomes include
`ok`, `error`, `cancelled` and `incomplete` even when HTTP headers were sent
before the stream ended.

### Automatic cloud privacy filter

Enable the `privacy_filter` backend and declare the local classification
model once under `models`. All gateway chat models automatically discover
it in `capabilities.privacy_filter`. When several filters are enabled, cloud
chat requires `privacy_filter_model` to select one by physical name. Discovery never
loads weights. The first filtered request loads the selected worker unless
it is already resident. The usual idle and eviction settings govern unloading.

With the default `privacy: auto`, cloud chat uses the filter whenever one
is configured and enabled. Local chat and gateways without a filter keep
masking off by default. The catalog reports the effective policy. Send
`X-DynLLM-Privacy: on` or `X-DynLLM-Privacy: off` for one request.

The target, alias or client can override `auto`. The strongest explicit
policy wins in this order.

| Policy | Behavior |
|---|---|
| `required` | Always filter. Reject `off` with 403. |
| `enabled` | Filter unless the request specifies `off`. |
| `optional` | Filter only when the request specifies `on`. |

`required` and `enabled` require a configured filter. A requested filter
that is missing, ambiguous, incomplete or timed out (default 30 seconds)
stops the request before inference. Local chat under `legacy_local_api`
rejects an explicit `on` and retains its original transport.

For cloud chat, each detected value gets a random placeholder reused within
that request. The gateway restores exact matches in visible assistant text,
including across SSE deltas. It clears the in-memory mapping when the
response ends or disconnects. Modified placeholders and those from other
turns stay unchanged. Values classified as secrets are redacted permanently.
Reasoning, error bodies and generated tool arguments remain masked to avoid
automatically passing personal data to tools. Filtered local gateway chat
uses the original one-way masks.

Input coverage includes system messages, text history, tool results, string
values in JSON function arguments, reasoning history, refusals, stop strings
and the user field. Simple function definitions support descriptions, titles,
types, properties, items, required fields and boolean `additionalProperties`.
Logs such as `[INFO] Build ok` are filtered as text. Valid structured tool
results are parsed before masking escaped values. Ambiguous or malformed
structures, unsupported schemas and multimodal inputs are rejected while
filtering. Names, IDs and JSON
keys stay structural. Avoid placing private data in these fields. Detection
can miss sensitive data. This is pseudonymization, with no guarantee of
complete anonymity.

---

## Configuration

Copy `config.example.yaml` to `config.yaml` and adjust as needed.

### Top-level settings

| Key | Default | Description |
|---|---|---|
| `server.host` | `0.0.0.0` | Bind address |
| `server.port` | `8000` | Listen port |
| `total_vram_mb` | `8192` | VRAM budget in MB; eviction fires when exceeded |
| `idle_timeout_seconds` | `300` | Global idle auto-unload timeout (seconds) |
| `lease_hold_seconds` | `60` | How long a guest may keep VRAM borrowed from a lending `lane: big` model after its last request |
| `lease_wait_seconds` | `60` | How long a big-model request waits for busy guests before they are unloaded anyway |
| `host_ram_reserve_mb` | `2048` | Free host RAM that must remain after a guest declaring `ram_mb` is admitted |
| `enabled_backends` | `[llamacpp, openvino]` | Active backends (`llamacpp`, `openvino`, `privacy_filter`, `neutronstar`, `strata`) |
| `models_dir` | — | Optional base dir for relative model paths |
| `db_path` | `dynllm_state.db` | SQLite state database path |
| `log_level` | `info` | `debug` / `info` / `warning` / `error` |
| `preload_models` | `[]` | Model names to load on startup |

### Backend settings (`backend:`)

| Key | Default | Description |
|---|---|---|
| `llamacpp_binary` | `llama-server` | Path or name of the llama-server binary |
| `ovms_binary` | `ovms` | Path or name of the OVMS binary |
| `neutronstar_binary` | `ns-server` | Path or name of the NeutronStar `ns-server` binary |
| `strata_binary` | `/opt/strata/run-server.sh` | Strata server wrapper (sources oneAPI `setvars`, vendored L0 loader first) |
| `port_range_start` | `9100` | Start of port range for backend subprocesses |
| `port_range_end` | `9200` | End of port range for backend subprocesses |

### Model declaration fields

| Field | Required | Description |
|---|---|---|
| `name` | yes | Physical ID used for model loading, management and backend requests |
| `alias` | no | Public ID replacing `name` in discovery and inference requests |
| `path` | yes | Path to the `.gguf` file, OpenVINO IR directory, or local Hugging Face model directory |
| `backend` | yes | `llamacpp`, `openvino`, `privacy_filter`, `neutronstar`, or `strata` |
| `model_type` | no | `llm`, `decision`, `transcription`, `speech`, `image_generation`, `embedding`, `rerank`, `classification`, `detection`, `segmentation`, `ocr`. Default: `llm`. Note: `decision` (System One / JEV-compatible) is served by `backend: llamacpp`; `speech` (Kokoro TTS) and `transcription` (Whisper ASR) are served by `backend: openvino`; `classification` is reserved for `backend: privacy_filter` |
| `vram_mb` | yes | Estimated VRAM in MB when loaded (used for eviction math) |
| `target_device` | no | OpenVINO target device (`CPU`, `GPU`, `NPU`). Default: `CPU` |
| `n_gpu_layers` | no | llama.cpp only – GPU layers (`-1` = all). Default: `-1` |
| `context_size` | no | llama.cpp only – context window size. Default: `4096` |
| `mmproj` | no | llama.cpp only – path to a multimodal projector GGUF (`--mmproj`); needed for vision/audio decision models such as Clef |
| `extra_args` | no | llama.cpp / NeutronStar / Strata / OpenVINO – extra raw backend-server arguments as a list (e.g. `["--batch-size", "2048"]`) |
| `ovms_shape` | no | OpenVINO only – shape hint (e.g. `"auto"`) |
| `ovms_binary` | no | OpenVINO only – per-model OVMS executable override (e.g. a newer OVMS release for one model) |
| `ovms_env` | no | OpenVINO only – extra environment variables for the OVMS subprocess (e.g. `{ATTENTION_BACKEND: "SDPA"}`) |
| `tool_parser` | no | openvino LLM only – parser for tool-call extraction (`llama3`, `hermes3`, `phi4`, `mistral`, `gptoss`, `qwen3coder`, `devstral`, `lfm2`) |
| `reasoning_parser` | no | openvino LLM only – parser for reasoning-content extraction (`qwen3`, `gptoss`) |
| `enable_tool_guided_generation` | no | openvino LLM only – guide generation to follow the tool-call schema |
| `draft_model` | no | openvino LLM only – path to a smaller OpenVINO IR draft model for speculative decoding |
| `draft_model_vram_mb` | no | openvino LLM only – extra VRAM (MB) used by the draft model; added to `vram_mb` for eviction math |
| `kv_cache_precision` | no | openvino LLM only – KV cache precision (`u8` for 8-bit cache, halves memory) |
| `cache_size` | no | openvino LLM only – fixed KV cache size in GB (default: dynamic) |
| `enable_prefix_caching` | no | openvino LLM only – cache repeated prompt prefixes (default: enabled in OVMS) |
| `max_num_seqs` | no | openvino LLM only – max sequences processed together (default: 256) |
| `max_num_batched_tokens` | no | openvino LLM only – max tokens per scheduler step |
| `dynamic_split_fuse` | no | openvino LLM only – split prefill/decode across batches (default: enabled in OVMS) |
| `model_distribution_policy` | no | openvino LLM only – `TENSOR_PARALLEL` or `PIPELINE_PARALLEL` for multi-device setups |
| `ns_max_seq` | no | neutronstar only – KV capacity passed to `ns-server --max-seq` (server default: 16384) |
| `ns_env` | no | neutronstar only – `NS3_*` tuning variables exported to the `ns-server` subprocess (e.g. `{NS3_MAX_SEQ: "8192"}`); `NS3_SPEC` is rejected |
| `strata_config` | no | strata only – engine JSON (`exe`, `args`, `env`, `sampling`) passed to `server_intel.py --config`; the model's `pack/` must sit under `path` |
| `strata_env` | no | strata only – extra environment variables for the Strata server subprocess |
| `unload_time` | no | Per-model idle timeout (seconds). Overrides `idle_timeout_seconds`. Use `-1`, `inf`, `infinity`, or `never` to never auto-unload |
| `lane` | no | `big`, `guest` (default) or `cpu`. `big` models are evicted only after every idle guest; `cpu` models (`vram_mb: 0`) are never evicted. See [VRAM loans](#vram-loans-big-model--guests) |
| `lease` | no | Lender only (`lane: big`): `neutronstar` lets the model lend spare VRAM to guests through `ns-server`'s `/v1/vram` endpoint instead of being evicted. `vram_mb` must be the model's full footprint |
| `lease_hold` | no | Guest only: per-model override of `lease_hold_seconds` |
| `lease_release` | no | Lender only: `request` (default – VRAM back before each big-model request) or `idle` (serve at the reduced pool until the guests have been idle for `lease_hold`) |
| `ram_mb` | no | Host RAM the model needs when loaded (OVMS servers need 2–3 GB). The model is admitted only if `MemAvailable − ram_mb ≥ host_ram_reserve_mb`; idle guests are evicted to make room |
| `cpu_cores` | no | `lane: cpu` only – CPU core IDs the backend process is pinned to (e.g. `[0, 1]`) |

### Example config

```yaml
server:
  host: "0.0.0.0"
  port: 8000

total_vram_mb: 7500
idle_timeout_seconds: 300

enabled_backends:
  - llamacpp
  - openvino
  - privacy_filter

backend:
  llamacpp_binary: "llama-server"
  ovms_binary: "ovms"
  port_range_start: 9100
  port_range_end: 9200

# Load this model immediately at startup
preload_models:
  - "llama3-8b-q4"

models:
  - name: "llama3-8b-q4"
    path: "/mnt/models/gguf/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"
    backend: llamacpp
    model_type: llm
    vram_mb: 5500
    n_gpu_layers: -1
    context_size: 4096

  - name: "phi3-mini-ov"
    path: "/mnt/models/openvino/phi-3-mini-4k-instruct-ov"
    backend: openvino
    model_type: llm
    target_device: GPU
    vram_mb: 4096
    ovms_shape: "auto"
    unload_time: -1   # keep this model loaded permanently

  - name: "whisper-large-v3-ov"
    path: "/mnt/models/openvino/whisper-large-v3-int8-ov"
    backend: openvino
    model_type: transcription
    target_device: CPU
    vram_mb: 0

  # Kokoro TTS via OVMS (text2speech task), exposed at /v1/audio/speech
  - name: "kokoro-ov"
    path: "/mnt/models/openvino/Kokoro-82M-int8-ov"
    backend: openvino
    model_type: speech
    target_device: CPU
    vram_mb: 0

  # In-process privacy filter for PII masking (litellm guardrail API)
  - name: "privacy-filter"
    path: "/mnt/models/privacy-filter"   # local copy of openai/privacy-filter
    backend: privacy_filter
    model_type: classification
    vram_mb: 1024
    unload_time: -1                      # keep loaded

  # OpenVINO LLM with speculative decoding and KV cache optimization
  - name: "codellama-7b-sd"
    path: "/mnt/models/openvino/codellama-7b-instruct-ov"
    backend: openvino
    model_type: llm
    target_device: GPU
    vram_mb: 12000
    draft_model: "/mnt/models/openvino/llama-135m-draft-ov"
    draft_model_vram_mb: 500
    kv_cache_precision: u8
    cache_size: 8
    enable_prefix_caching: true
    max_num_seqs: 128
```

---

## API Reference

DynLLM exposes a standard OpenAI-compatible REST API. Point any OpenAI client at
`http://<host>:<port>` and use the model `name` values from your local config. In [gateway mode](#authenticated-chat-gateway), use the authorized aliases and credentials described above.

### `GET /v1/models`

Returns configured models in local mode or the client's authorized chat aliases in gateway mode.

```json
{
  "object": "list",
  "data": [
    { "id": "llama3-8b-q4", "object": "model", "created": 1700000000, "owned_by": "dynllm" }
  ]
}
```

### `POST /v1/chat/completions`

OpenAI-compatible chat completions. Supports streaming (`"stream": true`).

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3-8b-q4",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### `POST /v1/responses`

OpenAI-compatible Responses API, proxied only for OpenVINO models and served
under OVMS `/v3/responses`. Supports streaming, including the streaming audio
events used by any-to-any models such as LFM3-Omni.

### `POST /v1/completions`

OpenAI-compatible text completions. Supports streaming.

### `POST /v1/audio/transcriptions`

OpenAI-compatible speech-to-text endpoint. DynLLM accepts the standard multipart request and proxies it to OVMS (`--task speech2text`). On a cold start (model not loaded yet) transient failures are retried automatically so the client does not see a 400/404/503 while the backend is still initialising.

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F "model=whisper-large-v3-ov" \
  -F "file=@speech.wav"
```

### `POST /v1/audio/translations`

OpenAI-compatible speech translation endpoint. This uses the same OpenVINO transcription models and maps to OVMS `/v3/audio/translations`. Cold-start retries apply as for transcriptions.

```bash
curl http://localhost:8000/v1/audio/translations \
  -F "model=whisper-large-v3-ov" \
  -F "file=@speech-es.wav"
```

### `POST /v1/audio/speech`

OpenAI-compatible text-to-speech endpoint. Served by OVMS (`--task text2speech`), currently Kokoro via `model_type: speech`. Voice names come from the model's `voices/` directory (e.g. `af_alloy`); use `language` for non-English phonemization (`en-us`, `en-gb`, `es`, `fr-fr`, `it`, `pt-br`, `hi`).

```bash
curl http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro-ov","voice":"af_alloy","input":"Hello from DynLLM"}' \
  -o speech.wav
```

### `POST /v1/images/generations`

OpenAI-compatible image generation endpoint. Supported via OVMS with `model_type: image_generation`.

```bash
curl http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model":"sd-xl-ov","prompt":"a cat wearing a hat","n":1,"size":"512x512"}'
```

### `POST /v1/embeddings`

OpenAI-compatible embeddings endpoint. Supported by llama.cpp (GGUF embedding models) and OVMS.

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3-gguf","input":"Hello world"}'
```

### `POST /v1/rerank`

Cohere-compatible reranking endpoint. Supported by llama.cpp (GGUF reranker models) and OVMS.

```bash
curl http://localhost:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-reranker-v2-gguf","query":"what is AI?","documents":["AI is...","ML is..."]}'
```

### `POST /v1/systemone`

System One decision-model endpoint (JEV-compatible), served by llama.cpp (`backend: llamacpp`) for models with `model_type: decision`. The request sends a `state` and typed `questions`; the backend returns a probability per option in a single scoring pass (no generated tokens).

```bash
curl http://localhost:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "clef",
    "state": "Customer message: I was charged twice and nobody replied.",
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "payments, refunds", "shipping": "delivery"}
      },
      "angry": {"type": "noul", "instructions": "Is the customer angry?"}
    }
  }'
```

Requires a llama.cpp build with decision-model support (PR #29818, merged 2026-10-02) and a decision-model GGUF. Use official `ggml-org` GGUFs (e.g. `ggml-org/Clef-GGUF`); some community conversions lack the custom `clef` architecture. Add `mmproj` for multimodal models that read images, and raise `--batch-size` via `extra_args` for many candidates.

### `POST /beta/litellm_basic_guardrail_api`

litellm [Generic Guardrail API](https://docs.litellm.ai/docs/proxy/guardrails) contract for PII masking. It accepts texts and returns masked versions through the in-process `privacy_filter` backend. Configure it as a litellm guardrail:

```yaml
# litellm config.yaml
guardrails:
  - guardrail_name: "dynllm-pii-filter"
    litellm_params:
      guardrail: generic_guardrail_api
      mode: pre_call
      api_base: "http://localhost:8000"
      additional_provider_specific_params:
        model: "privacy-filter"      # DynLLM model name
        mask_strategy: "replace"      # replace | redact | hash
        # categories: ["private_email"]   # optional subset of entities
```

The request is answered with `action: NONE` when no PII was found and `action: GUARDRAIL_INTERVENED` (with masked texts) otherwise.

### KServe API (`/v2/models/{name}/...`)

KServe v2 protocol passthrough for OpenVINO models. Supports detection, segmentation, OCR, embedding, and rerank models through OVMS. (`model_type: classification` is reserved for the `privacy_filter` backend.)

```bash
# Model metadata
curl http://localhost:8000/v2/models/resnet50-vm

# Readiness check
curl http://localhost:8000/v2/models/resnet50-vm/ready

# Inference
curl -X POST http://localhost:8000/v2/models/resnet50-vm/infer \
  -H "Content-Type: application/json" \
  -d '{"inputs":[...]}'
```

### `GET /admin/models`

Returns detailed internal state for every known model (status, port, PID, VRAM, lane, timestamps).

### `GET /admin/vram`

Returns the VRAM ledger: `total_vram_mb`, `used_mb`, `free_mb`, `loaned_mb`, the active
loan (`lender`, `reserve_mib`, `loaned_mib`, `borrowers`), `pending_refill` (a lender
still serving on a reduced pool after a failed grow-back) and `host_mem_available_mb`.

```json
{
  "total_vram_mb": 15000,
  "used_mb": 14019,
  "free_mb": 981,
  "loaned_mb": 3481,
  "loan": {"lender": "nemochonk", "reserve_mib": 2500, "loaned_mib": 3481, "borrowers": {"ocr": 2500}},
  "pending_refill": null,
  "host_mem_available_mb": 5123
}
```

### `POST /admin/models/unload`

Manually unload an idle model from VRAM. The endpoint returns HTTP 409 if the
model or any of its borrowers has an active request. Retry after they finish.

```bash
curl -X POST http://localhost:8000/admin/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3-8b-q4"}'
```

---

## How It Works

### Load on demand

Local model execution follows these steps for configured endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/audio/*`, `/v1/images/generations`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone`, `/v2/models/*`):
1. DynLLM looks up the model in the config by name.
2. Before evicting models, DynLLM checks the server executable, model paths and
   whether the model fits the total VRAM budget.
3. DynLLM borrows VRAM when possible or evicts idle models, guests first.
4. DynLLM selects a free backend port and starts the server. If startup or
   readiness fails, DynLLM stops the server and releases the reservation.
5. The proxy counts the request as active through the last response chunk,
   including cleanup after a disconnect. A backend connection failure before
   response headers returns HTTP 502. A timeout returns HTTP 504. The backend
   read timeout is 900 seconds between chunks.

### Idle auto-unload

The scheduler checks idle models every 30 seconds or more often for short VRAM
loans. The idle clock starts when the last request finishes. A per-model
`unload_time` overrides `idle_timeout_seconds`. The scheduler rechecks the
timestamp and active requests under the same lock used for model admission.

### Per-model `unload_time`

Set `unload_time: -1` (or `inf`, `infinity`, `never`) on a model to keep it
permanently in VRAM unless VRAM pressure forces eviction or you manually unload
it via `/admin/models/unload`.

### Startup preloading

List model names under `preload_models:` to have them loaded before the proxy
starts accepting traffic. This reduces first-request latency.

### Startup backend logging

At startup DynLLM logs the available torch execution backends detected in the runtime, for example `['cpu', 'xpu']` or `['cpu', 'cuda']`. This helps verify that the installed torch build matches the hardware backend you expect to use.

### VRAM eviction (LIFO)

DynLLM evicts idle guests first, then eligible big models. Within each lane,
the most recently loaded model goes first. If all eligible models are busy,
the new load returns HTTP 503. A model with `vram_mb: 0` cannot free GPU
memory, but an idle guest can still be evicted to free host RAM.

The `cpu` lane is exempt from pressure eviction. It requires zero VRAM,
including the draft model. For this lane, llama.cpp defaults to
`n_gpu_layers: 0`, OpenVINO requires `target_device: CPU` and the privacy
filter runs on CPU. The normal idle timeout still applies.

### VRAM loans (big model + guests)

A model declared with `lane: big` and `lease: neutronstar` is a **lender**: a large
model that should stay on the GPU while smaller **guests** (OCR, Whisper, FLUX, a small
LLM, …) come and go. Its `vram_mb` is the full GPU footprint it has when nothing else
is loaded, so a guest never fits beside it "for free".

When a guest needs VRAM and not enough is free, DynLLM asks the lender's engine
(`POST /v1/vram` on `ns-server`) to hand memory back — the model only drops cached
experts, keeps running and produces identical outputs (decode is ~5–30 % slower while
the loan lasts). The guest is then loaded in the borrowed memory and recorded as a
borrower. Several guests can share one loan; each new one borrows exactly the missing
amount.

What happens next:

- **Big-model request** (`lease_release: request`, the default) – the lender's VRAM is
  given back *before* the request is forwarded: guests that are idle are unloaded,
  busy guests get up to `lease_wait_seconds` to finish (then they are unloaded anyway –
  the big model has priority), and the pool is refilled (~1–7 s). With
  `lease_release: idle` the request is served at the reduced pool instead and the VRAM
  is only taken back once the guests have been idle for `lease_hold`.
- **Idle guests** – each borrower has its own timer, set by `lease_hold` or
  `lease_hold_seconds`. Guests that use spare space from a rounded allocation
  also count as borrowers.
- **Guest unload or failure** – after the last borrower leaves, DynLLM returns
  the VRAM as soon as the lender is idle.
- **Lender eviction** – a lender is never evicted for a guest. If another big model
  (e.g. a Strata model) needs the GPU, the lender is unloaded together with its
  borrowers, as before.
- **Limits** – the lender keeps a floor of resident experts and refuses to lend below
  it; the guest then gets `503` with `Retry-After` (or an idle guest is evicted first).
  A guest that declares `ram_mb` is also subject to the host RAM check
  (`host_ram_reserve_mb`), since the lender's pinned host tier leaves little RAM for
  guests.
- **Restart** – the loan lives in the engine, not in DynLLM's database. On startup
  DynLLM asks every lender for its pool state (`GET /v1/vram`) and returns any VRAM a
  previous proxy process had borrowed.

`GET /admin/vram` shows the ledger and the active loan.

### State persistence

All model state (status, PID, port, VRAM, timestamps) is stored in a SQLite database.
On startup, DynLLM clears entries for dead processes and in-process models.
On Linux with pidfd support, it verifies the saved PID against the backend's
log and port arguments before reconnecting. It stops verified processes left
mid-transition. If a live PID cannot be verified, DynLLM keeps the entry in
`unloading`, reserves its VRAM and avoids sending requests or signals to it.
Check the PID in the logs before retrying. A failed stop also keeps the
reservation until a subsequent unload succeeds.

---

## systemd Deployment

```bash
# Run as root
sudo bash systemd/install.sh
```

The installer:
1. Creates a `dynllm` system user
2. Copies the project to `/opt/dynllm`
3. Runs `uv sync --frozen`
4. Creates a default config at `/opt/dynllm/config.yaml`
5. Installs and enables the systemd unit `dynllm.service`

```bash
sudo systemctl status dynllm
sudo journalctl -u dynllm -f
```

GPU access is granted via `/dev/dri` (Intel/AMD). For NVIDIA, uncomment the relevant
lines in `systemd/dynllm.service`.

---

## Backend Notes

### llama.cpp

- Serves **GGUF** models only.
- One `llama-server` process per loaded model.
- Readiness is detected via `GET /health`.
- Supported `model_type`: `llm`, `decision`, `embedding`, `rerank`.
- `decision` models (System One / JEV-compatible) are exposed at `/v1/systemone`. Requires a llama.cpp build with decision-model support (PR #29818+) and a decision-model GGUF (e.g. `ggml-org/Clef-GGUF`).
- Relevant config fields: `n_gpu_layers`, `context_size`, `mmproj`, `extra_args`.

### OpenVINO Model Server (OVMS)

- Serves **OpenVINO IR** model directories only (not GGUF).
- One `ovms` process per loaded model.
- gRPC is disabled (`--port 0`); only the REST API is used.
- `ovms_binary` overrides the backend-wide executable for one model, `ovms_env` adds environment variables (e.g. `ATTENTION_BACKEND=SDPA`), and `extra_args` appends raw OVMS flags (e.g. `--allowed_media_domains`).
- How each `model_type` is started:
  - `llm` – OVMS **task mode** (`--task text_generation`) and exposes the OpenAI-compatible `/v3/` endpoints (`/v3/chat/completions`, `/v3/completions`). Tool-calling, reasoning, speculative decoding, KV-cache and batching options are passed as OVMS flags (see `tool_parser`, `reasoning_parser`, `enable_tool_guided_generation`, `draft_model`, `kv_cache_precision`, `cache_size`, `enable_prefix_caching`, `max_num_seqs`, `max_num_batched_tokens`, `dynamic_split_fuse`, `model_distribution_policy`).
  - `embedding` / `rerank` – standard single-model OVMS config flow (KServe v2 model registration) with the OpenAI-compatible `/v3/embeddings` and `/v1/rerank` endpoints.
  - `transcription` – OVMS **audio task mode** (`--task speech2text`), proxied at `/v3/audio/transcriptions` and `/v3/audio/translations`. Requires OVMS `2025.4+`.
  - `speech` – OVMS **text-to-speech task mode** (`--task text2speech`, Kokoro by default), proxied at `/v3/audio/speech`. Requires an OVMS build with Kokoro support (2026.3+). See the `speech` model examples in `config.example.yaml`.
  - `image_generation` – OVMS **image generation task mode** (`--task image_generation`), exposed at `/v3/images/generations` (OpenAI-compatible). Supports Stable Diffusion, SDXL, and FLUX.1 models in OpenVINO IR format.
  - `detection` / `segmentation` / `ocr` – standard OVMS config flow, served through the KServe v2 API (`/v2/models/{name}/infer`).
- `model_type: classification` is reserved for `backend: privacy_filter` and cannot be served via OVMS/KServe (see below).
- Readiness is detected by model type:
  - Config-flow models (embedding/rerank/CV) and LLM task-mode models: KServe Model Readiness endpoint (`GET /v2/models/{name}/ready`).
  - Audio (`transcription`): a silent WAV probe against `/v3/audio/transcriptions`.
  - `speech`: a tiny synthesis POST to `/v3/audio/speech`.
  - `image_generation`: an OPTIONS probe against `/v3/images/generations`.

### Privacy filter (in-process)

- Serves `model_type: classification` with `backend: privacy_filter`. Loads `openai/privacy-filter` (or a local copy) via the Hugging Face `token-classification` pipeline directly inside the proxy process.
- Detects PII entities (`private_person`, `private_email`, `private_phone`, `private_address`, `private_url`, `private_date`, `account_number`, `secret`, …).
- Mask strategies: `replace` (category tag such as `[EMAIL]`), `redact` (`[REDACTED]`), `hash` (`[REDACTED_<hash>]`).
- Consumed by litellm through `POST /beta/litellm_basic_guardrail_api`.
- Requires the `transformers` and `torch` packages in the DynLLM environment.

### NeutronStar

- Serves merged MoE GGUF models through `ns-server`, the NeutronStar inference engine for Intel Arc GPUs.
- One `ns-server --model <path> --alias <name> --port <dynllm-allocated>` process per loaded model; `path` may be a model workspace directory (containing `model.json`), a `model.json` file, or a bare merged `.gguf`.
- `ns-server` exposes only the OpenAI-compatible `POST /v1/chat/completions` (streaming SSE supported) and `GET /v1/models`; DynLLM rejects `/v1/completions`, `/v1/embeddings` and `/v1/rerank` for NeutronStar models with `400`.
- The port is bound only after the whole model is compiled and staged (≈40–70 s cold), so DynLLM gives NeutronStar a 300 s readiness budget.
- `ns-server` is a single-worker engine that consumes nearly the full GPU: set `vram_mb` high (e.g. the machine's VRAM budget) so LIFO eviction clears other models before it loads.
- With `lane: big` and `lease: neutronstar` the model becomes a VRAM **lender**: guests borrow its spare expert-cache memory through `ns-server`'s `/v1/vram` endpoint instead of evicting it (see [VRAM loans](#vram-loans-big-model--guests)). In that case `vram_mb` is the model's full footprint and the engine must have been built with the loanable expert store.
- Relevant config fields: `ns_max_seq` (KV capacity, `--max-seq`), `ns_env` (`NS3_*` tuning variables exported to the subprocess), `extra_args`. `NS3_SPEC` is rejected — `ns-server` aborts when it is set.
- The engine keeps a compile/prefix cache under `.cache/` relative to DynLLM's working directory; run the proxy from a stable directory (the shipped systemd unit does) to keep warm starts.
- Thinking models split the answer into `content`/`reasoning_content`: a too-small `max_tokens` leaves `content` empty, so budget generously (≥2048).

---

## License

See [LICENSE](LICENSE).
