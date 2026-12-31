/** Pi 1.10–1.12. One installation, one trusted endpoint and one chat credential. */
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

const provider = "dynllm";
const levels = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
const migration: Record<string, string> = {
  "dynllm-mini/qwen4-35b-a3b": "mini",
  "dynllm/qwen4-35b-a3b": "base",
  "dynllm/lfm3-1.7b": "nano",
  "dynllm/nemochonk": "core",
  "dynllm/deepseek-v4-flash": "flash",
  "dynllm/glm-5.4": "pro",
  "dynllm/qwen4-max": "max",
  "dynllm/deepseek-v4.1-flash-1214": "flash",
};

type Entry = {
  id: string; target_revision: string; location: "remote" | "local";
  context_window: number; max_output_tokens: number;
  input: ("text" | "image")[]; privacy: "enabled" | "required" | "optional";
  operation: string; interactive: boolean; api: string;
  capabilities: {
    streaming: boolean; usage: boolean; privacy_filter: boolean; tools: boolean;
    reasoning_efforts?: string[]; thinking_budget?: { min: number; max: number };
  };
};
type Catalog = { schema_version: number; revision: string; models: Entry[] };
const opaque = (s: unknown) => typeof s === "string" && /^[a-zA-Z0-9._-]{1,128}$/.test(s);

function parse(data: Catalog) {
  if (data.schema_version !== 1 || !opaque(data.revision) || !Array.isArray(data.models))
    throw new Error("Unsupported catalog");
  const entries = new Map<string, Entry>();
  for (const m of data.models) {
    if (m.operation !== "chat" || m.api !== "openai-completions" ||
        m.interactive !== true || m.capabilities?.streaming !== true) continue;
    if (!opaque(m.target_revision) || typeof m.id !== "string" || !/^[\w.\/-]+$/.test(m.id) ||
        entries.has(m.id) || !Number.isSafeInteger(m.context_window) ||
        !Number.isSafeInteger(m.max_output_tokens) || m.max_output_tokens <= 0 ||
        m.context_window < m.max_output_tokens || !["remote", "local"].includes(m.location) ||
        !Array.isArray(m.input) || !m.input.includes("text") ||
        !m.input.every(x => x === "image" || x === "text") ||
        !["enabled", "required", "optional"].includes(m.privacy) ||
        !Array.isArray(m.capabilities.reasoning_efforts ?? []))
      throw new Error("Invalid chat metadata");
    entries.set(m.id, m);
  }
  return entries;
}

function definition(m: Entry, revision: string) {
  const efforts = m.capabilities.reasoning_efforts ?? [];
  const thinkingLevelMap = Object.fromEntries(levels.map(level => {
    const value = level === "off"
      ? (efforts.includes("none") ? "none" : efforts.includes("off") ? "off" : null)
      : (efforts.includes(level) ? level : null);
    return [level, value];
  }));
  const reasoning = Object.values(thinkingLevelMap).some(Boolean);
  return {
    id: m.id, name: m.id + " · " + m.location,
    contextWindow: m.context_window, maxTokens: m.max_output_tokens, input: m.input,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    headers: { "X-DynLLM-Revision": revision },
    reasoning, ...(reasoning ? { thinkingLevelMap } : {}),
    compat: {
      supportsReasoningEffort: reasoning, supportsUsageInStreaming: m.capabilities.usage === true,
      supportsStore: true,
    },
  };
}

function resolveAgentDir(): string {
  for (let i = 0; i < process.argv.length; i++) {
    const arg = process.argv[i];
    if (arg === "--agent-dir" && process.argv[i + 1]) return process.argv[i + 1];
    if (arg.startsWith("--agent-dir=")) return arg.slice("--agent-dir=".length);
  }
  return process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
}

function loadBootstrap(): { url?: string; key?: string; keyFromEnv: boolean } {
  let url = process.env.DYNLLM_URL;
  let key = process.env.DYNLLM_CLIENT_KEY;
  const keyFromEnv = Boolean(key);
  if (!url || !key) {
    try {
      const raw = readFileSync(join(resolveAgentDir(), "dynllm.env"), "utf8");
      for (const line of raw.split(/\r?\n/)) {
        const m = line.match(/^\s*(?:export\s+)?(DYNLLM_URL|DYNLLM_CLIENT_KEY)\s*=\s*(.+?)\s*$/);
        if (!m) continue;
        let val = m[2];
        if ((val.startsWith("'") && val.endsWith("'")) || (val.startsWith('"') && val.endsWith('"')))
          val = val.slice(1, -1);
        if (m[1] === "DYNLLM_URL" && !url) url = val;
        if (m[1] === "DYNLLM_CLIENT_KEY" && !key) key = val;
      }
    } catch {
      // Optional agent-local bootstrap file absent.
    }
  }
  return { url, key, keyFromEnv };
}

export default async function (pi: ExtensionAPI) {
  const { url, key, keyFromEnv } = loadBootstrap();
  if (!key || !url) return;
  const endpoint = new URL(url);
  if (endpoint.username || endpoint.password || endpoint.search || endpoint.hash ||
      !(endpoint.protocol === "https:" || (endpoint.protocol === "http:" &&
        ["127.0.0.1", "[::1]", "localhost"].includes(endpoint.hostname))))
    throw new Error("Use HTTPS or a loopback DynLLM URL.");
  const baseUrl = endpoint.href.replace(/\/+$/, "");
  let entries = new Map<string, Entry>();
  let revision = "", etag = "", warning = "", pending = "", lastRequest = "";
  let privacy: "on" | "off" | "default" = "default";
  let budget: number | undefined;
  let timer: ReturnType<typeof setInterval> | undefined;
  let current: ExtensionContext | undefined;
  let controller: AbortController | undefined;
  let retry = false;
  let restored = "";
  let selectedRevision = "";
  const definitions = () => [...entries.values()].map(m => definition(m, revision));
  const selected = (ctx: ExtensionContext) => ctx.model?.provider === provider ? entries.get(ctx.model.id) : undefined;
  const status = (ctx: ExtensionContext) => {
    const m = selected(ctx);
    const mode = privacy === "default" ? (m?.privacy === "optional" ? "off" : "on") : privacy;
    const label = m ? "PII " + mode + (budget === undefined ? "" : " · budget " + budget) : "";
    ctx.ui.setStatus(provider, [label, warning, pending].filter(Boolean).join(" · ") || undefined);
  };
  function invalidate() {
    controller?.abort();
    entries.clear();
    etag = revision = lastRequest = "";
    warning = "DynLLM access revoked";
    budget = undefined;
    privacy = "default";
  }
  async function fetchModels(signal?: AbortSignal) {
    controller?.abort();
    const task = controller = new AbortController();
    const signals = [task.signal, AbortSignal.timeout(5000)];
    if (signal) signals.push(signal);
    try {
      const response = await fetch(baseUrl + "/catalog", {
        redirect: "error", signal: AbortSignal.any(signals),
        headers: { Authorization: "Bearer " + key, ...(etag ? { "If-None-Match": etag } : {}) },
      });
      if (controller !== task) return definitions();
      if (response.status === 401 || response.status === 403) {
        invalidate();
      } else if (response.status === 304 && revision) {
        warning = "";
      } else {
        if (!response.ok) throw new Error("Discovery unavailable");
        const data = await response.json() as Catalog;
        const next = parse(data);
        if (controller !== task || signal?.aborted) return definitions();
        const old = current && selected(current);
        const replacement = old && next.get(old.id);
        if (old && (!replacement || replacement.target_revision !== old.target_revision ||
            replacement.location !== old.location || replacement.context_window < old.context_window ||
            replacement.max_output_tokens < old.max_output_tokens ||
            (old.privacy !== "optional" && replacement.privacy === "optional"))) {
          pending = replacement ? "Model changed to " + replacement.location + " · " +
            replacement.context_window + " context · " + replacement.max_output_tokens +
            " output. Confirm with /dynllm-accept" : "Model removed. Select another model.";
          privacy = "default";
        }
        if (revision !== data.revision) budget = undefined;
        entries = next;
        revision = data.revision;
        etag = response.headers.get("etag") ?? "";
        warning = "";
      }
    } catch {
      if (task === controller && !signal?.aborted) warning = "DynLLM catalog offline or stale";
    }
    if (current) status(current);
    return definitions();
  }
  const apiKey = keyFromEnv
    ? "$DYNLLM_CLIENT_KEY"
    : key.replace(/\$/g, () => "$$").replace(/^!/, () => "$!");
  const register = () => pi.registerProvider(provider, {
    api: "openai-completions", baseUrl, apiKey,
    models: definitions(),
    async refreshModels({ signal }) {
      if (current && !current.isIdle()) return definitions();
      return fetchModels(signal);
    },
  });
  await fetchModels();
  register();

  async function sync(ctx: ExtensionContext, force = false) {
    if (!ctx.isIdle() && !force) return;
    const before = revision;
    await fetchModels();
    if (before !== revision || force) register();
    if (!pending && ctx.model?.provider === provider && selected(ctx) &&
        selectedRevision !== revision && ctx.isIdle()) {
      const updated = ctx.modelRegistry.find(provider, ctx.model.id);
      if (updated && await pi.setModel(updated)) selectedRevision = revision;
    }
    status(ctx);
  }

  pi.on("session_start", async (_, ctx) => {
    current = ctx;
    selectedRevision = revision;
    privacy = "default";
    lastRequest = "";
    budget = undefined;
    pending = "";
    restored = "";
    // On resume Pi may have fallen back to a different default provider/model.
    // Never infer consent from that fallback or rewrite the saved transcript.
    for (const entry of ctx.sessionManager.getBranch().slice().reverse()) {
      if (entry.type === "message" && entry.message.role === "assistant") {
        restored = entry.message.provider + "/" + entry.message.model;
        break;
      }
    }
    if (restored && /^(dynllm(-mini)?|litellm)\//.test(restored) &&
        restored !== ctx.model?.provider + "/" + ctx.model?.id) {
      pending = "Resumed model differs. Select a model or use /dynllm-migrate.";
      ctx.ui.notify(pending, "warning");
    }
    if (timer) clearInterval(timer);
    timer = setInterval(() => { if (ctx.isIdle()) void sync(ctx).catch(() => {}); }, 60000);
    timer.unref();
    if (warning) ctx.ui.notify(warning, "warning");
    status(ctx);
  });
  pi.on("session_shutdown", () => {
    clearInterval(timer);
    controller?.abort();
    current = undefined;
  });
  pi.on("model_select", (event, ctx) => {
    if (event.source !== "restore") {
      pending = "";
      selectedRevision = revision;
    }
    budget = undefined;
    status(ctx);
  });
  pi.on("input", async (_, ctx) => {
    if (pending && restored && ctx.model?.provider !== provider) {
      ctx.ui.notify(pending, "warning");
      return { action: "handled" };
    }
    if (ctx.model?.provider !== provider) return;
    if (retry) { retry = false; await sync(ctx, true); }
    const model = selected(ctx);
    if (!model || pending || !revision) {
      ctx.ui.notify(pending || warning || "Select an authorized DynLLM model.", "error");
      return { action: "handled" };
    }
  });
  pi.on("before_provider_headers", (event, ctx) => {
    if (ctx.model?.provider !== provider) return;
    // The pinned revision comes from the registered model. Pi can hide its
    // resolved headers on ctx.model. Never replace them with a newer revision.
    if (pending || !selected(ctx) || !revision) event.headers["X-DynLLM-Revision"] = "blocked";
    if (privacy !== "default") event.headers["X-DynLLM-Privacy"] = privacy;
  });
  pi.on("before_provider_request", (event, ctx) => {
    const m = selected(ctx);
    if (m?.capabilities.thinking_budget && budget !== undefined)
      return { ...(event.payload as object), thinking_budget: budget };
  });
  pi.on("after_provider_response", (event, ctx) => {
    if (ctx.model?.provider !== provider) return;
    lastRequest = event.headers["x-request-id"] ?? "";
    if (event.status === 409) retry = true;
    if (event.status === 401 || event.status === 403) {
      invalidate();
      register();
      retry = true;
      status(ctx);
    }
  });

  pi.registerCommand("dynllm-refresh", {
    description: "Refresh the DynLLM catalog",
    async handler(_, ctx) {
      await ctx.waitForIdle();
      await sync(ctx, true);
      ctx.ui.notify(warning || pending || "DynLLM models " + [...entries.keys()].join(", "));
    },
  });
  pi.registerCommand("dynllm-accept", {
    description: "Confirm an updated DynLLM target or smaller context",
    async handler(_, ctx) {
      const m = selected(ctx);
      if (!m || !pending) return ctx.ui.notify("Select an available model.", "warning");
      if ((ctx.getContextUsage()?.tokens ?? 0) + m.max_output_tokens > m.context_window)
        return ctx.ui.notify("Compact the context or start a new session.", "error");
      const next = ctx.modelRegistry.find(provider, m.id);
      if (next && await pi.setModel(next)) {
        pending = "";
        selectedRevision = revision;
      }
      status(ctx);
    },
  });
  pi.registerCommand("dynllm-migrate", {
    description: "Select the current alias for a historical provider/model ID",
    async handler(args, ctx) {
      const source = (args.trim() || restored).replace(/^litellm\//, "dynllm/");
      const id = migration[source] ?? source.replace(/^dynllm\//, "");
      const m = entries.get(id);
      const next = m && ctx.modelRegistry.find(provider, id);
      if (!next || !m) return ctx.ui.notify("No authorized compatibility mapping.", "warning");
      if (await ctx.ui.confirm("Switch to " + m.id + " (" + m.location + ")?", "Existing messages will be sent on the next turn."))
        await pi.setModel(next);
    },
  });
  pi.registerCommand("privacy", {
    description: "DynLLM privacy on, off or default",
    async handler(args, ctx) {
      const m = selected(ctx);
      const value = args.trim();
      if (!m || !["on","off","default"].includes(value) ||
          (value === "on" && !m.capabilities.privacy_filter) ||
          (value === "off" && m.privacy === "required"))
        return ctx.ui.notify("Privacy setting unavailable.", "warning");
      privacy = value as typeof privacy;
      status(ctx);
    },
  });
  pi.registerCommand("dynllm-budget", {
    description: "Change the authorized thinking budget or reset with default",
    async handler(args, ctx) {
      const range = selected(ctx)?.capabilities.thinking_budget;
      const n = Number(args);
      if (args === "default") budget = undefined;
      else if (range && /^\d+$/.test(args) && Number.isSafeInteger(n) && n >= range.min && n <= range.max) budget = n;
      else return ctx.ui.notify(range ? "Allowed tokens " + range.min + "–" + range.max : "Budget unavailable.", "warning");
      status(ctx);
    },
  });
  pi.registerCommand("dynllm-metrics", {
    description: "Show gateway timings and tokens for the last request",
    async handler(_, ctx) {
      if (!opaque(lastRequest)) return ctx.ui.notify("No DynLLM request ID.", "warning");
      try {
        const response = await fetch(baseUrl + "/metrics/" + lastRequest, {
          redirect: "error", signal: AbortSignal.timeout(5000), headers: { Authorization: "Bearer " + key },
        });
        if (!response.ok) throw new Error();
        const data = await response.json();
        ctx.ui.notify("Gateway " + data.duration_ms + " ms · first " + (data.first_visible_ms ?? "?") +
          " ms · input " + (data.prompt_tokens ?? "?") + " · output " + (data.completion_tokens ?? "?"));
      } catch { ctx.ui.notify("Metrics unavailable.", "warning"); }
    },
  });
}
