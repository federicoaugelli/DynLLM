# DynLLM provider for Pi

Use [dynllm.ts](dynllm.ts) with a gateway that exposes the v2 catalog fields. The provider ID is always `dynllm`. The extension uses Pi's built-in OpenAI Chat Completions transport. Standard HTTP and SDK users need no extension.

## Setup

Set `DYNLLM_URL` to a trusted HTTPS base URL ending in /v1. HTTP is accepted only on loopback. Supply `DYNLLM_CLIENT_KEY` through the process environment from that installation's chat credential, or place both in `<agent-dir>/dynllm.env` (`0600`) as a per-installation fallback (process environment variables take precedence). Never use a provider, service or admin key here. Start with a new agent directory containing no competing dynllm provider.

```bash
export DYNLLM_URL=http://127.0.0.1:8100/v1
pi --agent-dir "$(mktemp -d)" --no-extensions --no-mcp --tools read \
  -e "$PWD/pi/dynllm.ts" --list-models dynllm
```

The example uses a temporary agent directory and reads both variables
from the environment. For regular use, install the extension in your Pi
agent directory and configure a dedicated chat key there. Register the
`dynllm` provider only once.

## Runtime behavior

- Discovery uses the authorized /catalog endpoint at startup. The in-memory view belongs to this process, endpoint and chat key. Refresh uses ETag, a five-second timeout and cancellation. Refresh is available through Pi's `refreshModels`, every 60 seconds while idle and via `/dynllm-refresh`.
- Only streaming chat profiles marked interactive appear. OCR stays available over HTTP when explicitly granted. The server supplies input types, output cap and context window. Standard Pi thinking levels are mapped only to advertised values. The gateway applies inference defaults. Cost fields are zero placeholders and do not estimate billing.
- The model carries its selected revision. A stale turn gets 409 before forwarding. The extension requests an updated view on the next input. It never replays the rejected turn. If the target changes, the window shrinks, the output cap drops or automatic masking is removed, review the new settings before `/dynllm-accept`. A removed model requires another selection. Compact first when the next turn will not fit.
- An offline catalog shows a warning. A 401 or 403 clears the DynLLM view. Other providers remain registered. Change endpoint or identity by starting a fresh process with that installation's environment.
- `/privacy on`, `/privacy off` and `/privacy default` affect the current session. The status shows the effective setting. A required policy always wins. The server performs detection and restoration.
- `/dynllm-budget N` sets a thinking token budget within the advertised interval. `/dynllm-budget default` clears it. Model changes reset the override. `/dynllm-metrics` reads timings and token usage for the last completed request when Pi provided its request ID.

## Settings and saved sessions

The [settings fragment](../examples/pi-settings.json) selects `dynllm/pro`
and sets compaction budgets for the short model IDs in the
[example catalog](../examples/gateway-stage.yaml). Match them to your grants.

| Old Pi ID | New ID |
|---|---|
| dynllm/lfm3-1.7b | dynllm/nano |
| dynllm-mini/qwen4-35b-a3b | dynllm/mini |
| dynllm/qwen4-35b-a3b | dynllm/base |
| dynllm/nemochonk | dynllm/core |
| dynllm/deepseek-v4-flash | dynllm/flash |
| dynllm/glm-5.4 | dynllm/pro |
| dynllm/qwen4-max | dynllm/max |

When resuming a historical session, check the selected model and its location. Use `/dynllm-migrate` with the previous provider/model ID or let the command inspect the latest assistant turn. It also recognizes the matching litellm IDs. Confirm the destination before continuing. Unknown models require manual selection. No command rewrites historical messages.
