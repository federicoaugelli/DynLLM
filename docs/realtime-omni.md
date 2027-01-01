# DynLLM · Contratto Realtime Omnimodale (`ns-omni` & `/v1/realtime`)

**Specifica di integrazione · 2026-12-31**

Questo documento definisce il contratto fra **DynLLM** e il worker nativo NeutronStar **`ns-omni`** (MiniCPM-o 5.5 full-duplex su Intel Arc Pro B50) per servire nello stesso processo sia chat OpenAI standard (`POST /v1/chat/completions`) sia sessioni audio/video full-duplex a slot da 1 secondo (`WS /v1/realtime`).

## 1. Backend `ns_omni`

| Proprietà | Valore |
|---|---|
| `BackendType` | `ns_omni` (`backend.ns_omni_binary`, default `ns-omni`) |
| `model_type` | `llm` |
| Lane & VRAM lease | `lane: big`, `lease: neutronstar` (`GET/POST /v1/vram`) |
| CLI | `ns-omni --model <llm.strata> --host 127.0.0.1 --port <port> --alias <name> [--max-seq N] [extra_args...]` |
| Auto-discovery | `tokenizer.json` e `*-Sidecars*.strata` nella stessa directory del file `--model` (sovrascrivibili via `extra_args` con `--sidecars` / `--tokenizer`) |
| Readiness | `GET /health` → `200 {"status": "ok", "mode": "omni-full-duplex", "sidecars_loaded": true, "realtime_active": false, "vram": {...}}` |
| Variabili consentite | `ns_max_seq`, `ns_env` (escluso `NS3_SPEC`, vietato come su `ns-server`) |

### Concorrenza del worker
`ns-omni` esegue il motore GPU (`OmniDuplexEngine`) su un singolo thread dedicato mentre ogni connessione TCP/WebSocket gira su un thread I/O leggero:
- `GET /health`, `GET /v1/models` e `GET/POST /v1/vram` rispondono tra uno slot e l'altro anche a WebSocket aperto.
- È ammessa **una sola sessione `/v1/realtime` attiva per worker**; una seconda connessione concorrente riceve HTTP `503` (`realtime_busy`) prima dell'upgrade.

## 2. Configurazione e permessi nel gateway

- La capacità **`realtime`** (`Capability`) è opt-in e **non** fa parte di `STANDARD`.
- Come per `thinking_budget`, un client può aprire `/v1/realtime` su un alias solo se `realtime` è presente nell'intersezione di:
  1. `models[].chat.allow` (solo su modelli locali con `backend: ns_omni`),
  2. `aliases.<name>.allow`,
  3. `clients.<id>.allow`.
- In `GET /v1/catalog` il modello autorizzato espone `capabilities.realtime: true`.
- Lo stesso alias resta utilizzabile anche per `POST /v1/chat/completions` (con `tools`, `streaming`, `reasoning` e `reasoning_history`).

```yaml
enabled_backends:
  - ns_omni

backend:
  ns_omni_binary: "/root/NeutronStar/target/n7/release/ns-omni"

models:
  - name: "minicpm-o-5.5"
    path: "/root/NeutronStar/models/MiniCPM-o-5_5/MiniCPM-o-5_5-Compact-v1.strata"
    backend: ns_omni
    model_type: llm
    vram_mb: 15000
    lane: big
    lease: neutronstar
    ns_max_seq: 32768
    ns_env:
      NS3_Q35_KV: "f16"
    chat:
      max_output_tokens: 8192
      allow: [chat, streaming, tools, usage, reasoning, reasoning_history, realtime]
      reasoning_efforts: ["off", low, high, xhigh]
      defaults: {reasoning_effort: low}
      store_false: omit

aliases:
  realtime:
    target: minicpm-o-5.5
    context_window: 32000
    allow: [chat, streaming, tools, usage, reasoning, reasoning_history, realtime]

clients:
  interactive:
    credential_env: DYNLLM_CLIENT_KEY
    aliases: [realtime]
    allow: [chat, streaming, tools, usage, reasoning, reasoning_history, realtime]
```

## 3. Endpoint WebSocket `GET /v1/realtime`

### Handshake, autenticazione e query
- URL: `ws://<host>:8000/v1/realtime?model=<alias>[&protocol=openai|omni][&api=ga|beta][&duplex=1]`
- Query ammesse:
  - `model` (obbligatorio): alias pubblico autorizzato (o `public_name` in modalità senza gateway).
  - `protocol` (opzionale, default `openai`):
    - `openai`: **dialetto OpenAI Realtime API** (compatibile con `gpt-live`, OpenAI Realtime SDK e `CPM-o-Desktop`); auto-rileva Beta (`OpenAI-Beta: realtime=v1` o subprotocol `openai-beta.realtime-v1`) vs GA (override opzionale con `&api=beta` o `&api=ga`).
    - `omni`: pass-through diretto del protocollo nativo a slot `ns-omni` (`session.ready` / `input.slot` / frame Binary PCM16 16 kHz).
  - `duplex` (opzionale, default `1`): inoltrato a `ns-omni`.
- Autenticazione (in modalità gateway):
  - Preferita: header `Authorization: Bearer <DYNLLM_CLIENT_KEY>` (stessa verifica di `POST /v1/chat/completions`, scope `chat`).
  - Browser fallback (quando `Authorization` è assente): subprotocol `Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.<KEY>` (anche con `openai-beta.realtime-v1`); il server risponde con `Sec-WebSocket-Protocol: realtime` senza mai restituire la chiave.
  - Header opzionale `X-DynLLM-Revision`: verificato contro `session.revision` prima dell'upgrade.
- Errori di autorizzazione, modello mancante, revisione obsoleta o capacità `realtime` assente vengono rifiutati **prima di `accept()`** (nessun caricamento GPU o allocazione VRAM).

### Dialetto OpenAI Realtime (`protocol=openai`, default)
| OpenAI Realtime (Client ↔ DynLLM) | Traduzione DynLLM ↔ `ns-omni` |
|---|---|
| Connessione `/v1/realtime?model=realtime` | `session.ready` → **`session.created`** (`audio` PCM16 24 kHz) |
| `session.update` (`instructions`, `tools`, `tool_choice`, `modalities`/`output_modalities`, `turn_detection`, `audio.input.format.rate`) | → `session.start` (abilita `<ai_non_spoken_slot>` se `tools` non è vuoto) + **`session.updated`** |
| `input_audio_buffer.append` (chunk base64 PCM16 24 kHz) | Bufferizzato in finestre da `1.0 s` (`48,000 B` @ 24 kHz) → `input.slot` (`sample_rate: 24000`, ricampionato a 16 kHz in `ns-omni`) |
| `input_audio_buffer.commit` / `input_audio_buffer.clear` | Flush residuo → `input.slot` / svuota buffer e slot in coda (`committed` / `cleared`) |
| `conversation.item.create` (`user` text/audio o `function_call_output` con `call_id`) | → `conversation.item.created` (+ `input.tool_response` nativo `<tool_response_event>` con `call_id`) |
| `conversation.item.truncate` | → `conversation.item.truncated` (ack pulito su barge-in client) |
| `response.create` | Flush testo/audio/tool pendenti + `input.slot` (`force_speak: true`, continua fino a `end_of_turn`) |
| `response.cancel` | Svuota buffer e slot in coda → `input.barge_in` + `response.done` (`status: "cancelled"`) |
| `slot.output` (`speak`, PCM16 24 kHz + `text` + eventuali `tool_calls`) | → `response.created` + `response.output_audio.delta` (GA) / `response.audio.delta` (Beta) + `transcript.delta` + `response.function_call_arguments.delta/done` + `response.done` |
| `slot.output` (`listen` durante un turno attivo, o con `tool_calls` silenti) | Barge-in naturale → `input_audio_buffer.speech_started` + `response.done` (`cancelled`), oppure solo `function_call` + `response.done` |

### Ciclo di vita VRAM e relay
1. Dopo validazione di identità, alias e capacità `realtime`, DynLLM esegue `accept()` e acquisisce il modello via `VRAMManager.acquire(model_cfg)` (evictando eventuali altri modelli `big` inattivi o ritirando prestiti VRAM).
2. Finché la WebSocket è aperta, `active_count(model.name) >= 1`:
   - `IdleScheduler` **non** scarica il modello durante una sessione;
   - `state.touch(model.name)` viene aggiornato periodicamente durante il traffico;
   - altri modelli `big` o prestiti `guest` non possono sottrarre VRAM a metà chiamata.
3. DynLLM apre la connessione locale `ws://127.0.0.1:{port}/v1/realtime?duplex=<duplex>` e inoltra bidirezionalmente tutti i frame **Text** (JSON) e **Binary** (PCM16 LE 16 kHz mono):
   - nel frame iniziale `session.ready`, DynLLM riscrive `model` con l'alias pubblico (l'ID fisico non viene esposto);
   - i frame `slot.output`, `session.started`, `barge_in.ack`, `session.reset.ack`, `pong` ed `error` vengono inoltrati senza alterare la latenza;
   - la dimensione massima dei frame supporta payload multimodali (audio 16/24 kHz + frame video RGB 448×448) fino a 64 MiB.
4. Alla chiusura di uno dei due lati (o su errore/cancellazione), DynLLM chiude l'altro lato e invoca `_finish_request(model.name, state, vram)` sotto `CancelScope(shield=True)` per aggiornare `last_used_at` e decrementare `active_count`.

### Codici di chiusura WebSocket (post-accept)
| Codice | Caso |
|---|---|
| `1000` | Chiusura normale |
| `1013` | Modello locale non disponibile, VRAM occupata o sessione `/v1/realtime` già attiva (`realtime_busy`) |
| `1011` | Errore di trasporto con il worker upstream |

## 4. Protocollo applicativo `ns-omni` (pass-through)

### Server → Client
- `session.ready`: `{"type":"session.ready","model":"realtime","sample_rate_in":16000,"sample_rate_out":24000,"sidecars_loaded":true,"vram":{...}}`
- `session.started`: `{"type":"session.started","system_tokens":N}`
- `slot.output`: `{"type":"slot.output","slot_index":i,"decision":"listen"|"speak","p_speak":0.0..1.0,"text":"...","end_of_turn":bool,"n_spoken_tokens":N,"n_audio_codes":M,"sample_rate":24000,"audio_pcm16_b64":"...","tool_calls":[...],"non_spoken_text":"...","timing_ms":{...}}` *(i campi `tool_calls` e `non_spoken_text` sono omessi quando vuoti)*
- `barge_in.ack`, `session.reset.ack`, `pong`, `error`

### Client → Server
- `session.start`: `{"type":"session.start","system_prompt":"...","tools":[...],"enable_non_spoken":false,"max_non_spoken_tokens":128,"generate_audio":true,"max_speak_tokens":16,"speak_threshold":0.5,"n_ode_steps":8}`
- `input.slot`: `{"type":"input.slot","audio_pcm16_b64":"...","sample_rate":16000,"video_rgb_b64":"...","video_width":448,"video_height":448,"text":"...","generate_audio":true,"force_listen":false,"force_speak":false}`
- Frame **Binary** grezzo: shortcut a zero overhead per 1 slot PCM16 LE mono 16 kHz.
- `input.barge_in`, `input.tool_response` (`{"type":"input.tool_response","call_id":"...","output":"...","force_speak":true}`), `session.reset`, `ping`
