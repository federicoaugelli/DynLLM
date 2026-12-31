# DynLLM API contract v2

Tested 2026-12-31 with a loopback gateway, simulated local workers and a simulated HTTPS provider. The catalog wire schema remains version 1. Its added fields are optional for older clients. The [staging file](../examples/gateway-stage.yaml) uses fixture paths and example limits. A successful protocol test does not certify a particular model's behavior, retention policy or context size.

## Endpoint matrix

**N** means native forwarding, **T** means validated translation, **V** means a neutral value is accepted and **–** means unavailable. Local columns refer to the exclusive gateway. A model must implement the selected operation. Grants never add engine support. The cloud adapter exposes chat only.

| Method and path | Credential | Local | Remote | Behavior |
|---|---|---|---|---|
| GET /v1/models | Chat | T | T | One public ID per granted profile |
| GET /v1/models/{id} | Chat | T | T | Same view as list, including IDs containing slashes. Hidden IDs return 404 |
| GET /v1/catalog | Chat | T | T | Optional, revision and per-alias target binding, controls, limits, ETag |
| POST /v1/chat/completions | Chat | T | T | JSON or SSE. OpenVINO uses /v3, other local engines use /v1 |
| POST /v1/completions | Service | N | – | Explicit LLM grant on OpenVINO or llama.cpp |
| POST /v1/embeddings | Service | N | – | Embedding model or explicit LLM grant |
| POST /v1/audio/transcriptions, /v1/audio/translations | Service | N | – | OpenVINO transcription, multipart model and file |
| POST /v1/audio/speech | Service | N | – | OpenVINO speech, binary response |
| POST /v1/images/generations | Service | N | – | OpenVINO image generation |
| POST /v1/rerank | Service | N | – | Local reranking or explicit llama.cpp LLM grant |
| POST /v1/systemone | Service | N | – | Decision model, state and questions |
| GET /v2/models/{id}, /ready and POST /infer | Service | N | – | OpenVINO KServe, explicit kserve grant for LLMs |
| POST /beta/litellm_basic_guardrail_api | Service | N | – | Text masking with the enabled privacy_filter. Unavailable filter returns 503 |
| GET /v1/metrics and /v1/metrics/{id} | Chat | T | T | Bounded and isolated by client ID and credential |
| /admin/* | Admin | T | T | State, unload and gateway checks/reload. Gateway check and reload always require an admin credential |

Service routes use the local model's public name or inline alias. Multiple chat profiles never implicitly grant access to the underlying model on a service route. The service key is privileged and independent of chat defaults, caps and privacy policies. Only distribute it to trusted consumers. No cloud API accepts a provider URL, authorization override or backend environment in the request.

### Responses

POST /v1/responses forwards to OpenVINO /v3/responses for a model with `service_operations: [responses]`. Use a service key and the public ID. The exclusive contract accepts `model`, `input` (text or a list of blocks) and `stream`. Extra top-level fields are rejected. There is no remote Responses adapter or translation into chat. Local legacy installations retain their existing OpenVINO pass-through. The SDK test verifies a buffered response including `error: null`. A live OpenVINO Responses stream remains an integration check.

### Chat fields

| Field | OpenAI-compatible cloud | Local OpenVINO or llama.cpp | NeutronStar | Notes |
|---|---|---|---|---|
| model | T | T | T | Public alias in responses. One physical worker for multiple profiles |
| messages | N | N | N | System, developer, user, assistant, tool. Preserve order and text blocks |
| image_url | N | N | – | User images only, explicit images capability. HTTPS or inline PNG, JPEG, GIF, WebP. Filtered requests reject images |
| max_tokens, max_completion_tokens | T | T | T | Exactly one spelling at most. Strict positive integer. An omitted value receives a bounded default. Explicit null rejected |
| store | N/V | N/V | N/V | Omit or send false. Explicit omit policy requires verified equivalent semantics. True rejected before inference |
| temperature, top_p, stop, seed | N | N | N | Optional nulls preserve defaults. Sampling remains engine-specific |
| frequency_penalty, presence_penalty, n | N | N | V | NS accepts only zero penalties and one choice |
| tools, tool_calls, tool_call_id | N | N | N | Function tools only, including null assistant content with calls and incremental arguments |
| tool_choice, parallel_tool_calls | N | N | V/– | NS accepts auto only and no explicit parallel setting. Named choices must refer to declared tools |
| reasoning_content, reasoning | N | N | N | One assistant history field, require reasoning_history. No effort privilege |
| reasoning_effort | N | N | N | Target declares verified levels and reasoning capability. Null acts like omission. Unknown level 400 for authorized clients, prohibited setting or level 403 |
| thinking_budget, thinking_token_budget | – | – | T | Explicit target, alias and client grants. Normalize once and send thinking_token_budget |
| response_format | N | N | N | text, json_object or matching json_schema. Reject schema mode while filtering. Confirm engine support |
| stream, stream_options.include_usage | N | N | N | Streaming and usage are separate grants. Usage can arrive in a final frame with empty choices |
| user | N | N | N | Masked when filtering. No authorization effect |
| Unknown options or duplicate JSON keys | – | – | – | Reject before forwarding. No arbitrary extra_body or engine settings |

Strata supports the existing chat path. Validate additional options on the installed engine before granting them. Alias and identity grants can narrow target capabilities. Server-only defaults may remain active even when the caller cannot override them. The filter rejects ambiguous tool JSON, unsupported schema keywords and incomplete classification. Structural names, keys, IDs and numeric values are outside text detection. Never retry by silently disabling privacy.

### Errors, streaming and telemetry

Chat failures use `error.message`, `type`, `param` and `code`. A field name is returned only when safe to disclose. Unknown provider messages and arbitrary error payloads are discarded. The gateway preserves HTTP 429 and Retry-After. A transport failure after headers produces a final SSE error without retry. A pre-header timeout returns 504. Chat responses carry a server-generated X-Request-ID. The gateway keeps the original response ID and ordered tool indices. Metrics distinguish errors, incomplete streams and disconnections even when the original status was 200.

The proxy reports elapsed time and effective tokens/s. These include client-facing delivery, queuing and filtering. Optional NeutronStar `usage.prompt_tokens_details.evaluated_tokens` and `cache_source` populate `ns_evaluated_tokens` and `ns_cache_source` only when supplied. Known source labels are none, live, ram, disk and mixed. Current NS usage can supply cached token counts without those extensions. Missing values remain null.

## Acceptance and return path

Use a separate checkout environment, temporary SQLite database, fake keys and loopback. Keep the existing service and Pi profiles untouched. The Python SDK is an optional test dependency. Invoke an absolute Pi release executable with its Node runtime on PATH. The test runner constructs a clean temporary HOME and agent directory. No real job, cloud provider or MCP hub is needed.

```bash
uv run ruff check dynllm tests
uv run pytest -q
# With the optional clients and local CPU classifier available
export DYNLLM_TEST_PI=/path/to/node_modules/.bin/pi
export DYNLLM_TEST_WEB_SEARCH=/path/to/extensions/web-search.ts
export DYNLLM_TEST_PII_MODEL=/path/to/local/privacy-filter
uv run --with openai==2.54.0 pytest -q tests/test_gateway_clients.py
```

Install the filter dependencies in the dedicated test environment before the opt-in CPU run. Leave the filter variable unset to skip loading weights. Run these tests sequentially. The default suite skips optional SDK, Pi and classifier cases when prerequisites are missing.

| Coverage | Reproducible checks |
|---|---|
| Direct HTTP, stock OpenAI Python SDK and unextended Pi | Both simulated paths, second tool turn, streamed usage, store present and omitted, refusal before send |
| Pi 1.10.0, 1.11.0, 1.12.0 | Separate processes and temporary profiles. Read-only tools, edit fixture and test, real web_search with loopback search backend, isolated stdio MCP, cancellation, resume, real CPU masking of a synthetic tool value |
| Pi extension and hot reload | Change upstream target, reduce context, add and remove aliases, require confirmation, handle stale catalog and revocation without restarting Pi. Separate open-stream test with key rotation |
| Legacy and exclusive modes | Local anonymous compatibility, separate admin and service keys, OCR, System One, KServe, audio, images, profile sharing and durable local IDs. See test_gateway_http.py and test_gateway_reload.py |

For an isolated transition, save the previous configuration, credential references, persistent database and per-installation Pi files. Start a separate instance with a test ledger and separate worker ports. Compare each authorized service operation and denial. Return to the previous listener and restore the matching models.json, auth.json and settings.json together, with original ownership and permissions. Start a new session. Keep the local-name ledger when switching real configurations.

Production changes require a separate decision. Verify real inference and the actual OpenBot launcher, selector and scheduled-job path with a simulated job before removing any transitional profiles. Inventory graph-agent/Kei, OpenCode, other callers and old gateway traffic before discussing shutdown. This suite does not establish parity for those installations. Shared host RAM coordination is deferred until DynLLM and NeutronStar merge.
