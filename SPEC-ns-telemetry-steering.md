# SPEC — Integrazione DynLLM per Telemetria e Vector Steering di NeutronStar

**Data:** 2027-01-01  
**Specifica completa e autorevole (motore Rust + gateway Python + estensione Pi):**  
`/root/NeutronStar/SPEC-telemetry-steering.md`

---

## Riferimento rapido per il lavoro lato `/root/DynLLM`

Per evitare duplicazioni e disallineamenti tra i due repository su CT110, l'intero contratto wire (header, commenti SSE, schema JSON `ns-telemetry`, formato `.nsvec`, `steering_hash`, configurazione YAML, `/v1/catalog`, validazione `/v1/chat/completions` ed estensione `pi/dynllm.ts`) è mantenuto in un unico documento: **`/root/NeutronStar/SPEC-telemetry-steering.md`**.

### File di `DynLLM` interessati dall'implementazione

1. **Telemetria motore (`§2` della specifica principale):**
   - `dynllm/api/routes.py` e `dynllm/api/chat_response.py`: iniezione dell'header interno `X-NS-Telemetry: 1` verso `neutronstar` / `ns_omni` (dopo aver ripulito eventuali header `X-NS-*` esterni), lettura e stripping di `X-NS-Telemetry` sulle risposte JSON e della riga commento SSE `: ns-telemetry {...}` prima di `data: [DONE]`.
   - `dynllm/api/metrics.py`: popolamento dell'oggetto `neutronstar` in `ChatMetrics.report()` (`GET /v1/metrics/{request_id}`) e delle medie motore in `MetricsStore.summary()` (`GET /v1/metrics`).

2. **Configurazione, capability gating e validazione steering (`§3.5` della specifica principale):**
   - `dynllm/core/config.py` e `dynllm/backends/neutronstar.py`: campo opzionale `steering_dir` su `ModelConfig` passato come `--steering-dir <path>` a `ns-server` e verifica dei preset esposti da `GET /health`.
   - `dynllm/core/gateway_config.py` e `dynllm/core/gateway.py`: capability `"steering"`, allowlist `steering_presets`, `max_active_steering`, supporto `defaults.steering` sugli alias, pubblicazione di `capabilities.steering` e `controls.steering` in `GET /v1/catalog` e inclusione in `target_revision`.
   - `dynllm/core/chat.py`: campo opzionale `steering` in `_Chat`, normalizzazione oggetto singolo / lista / `strength == 0`, rifiuto `403 steering_forbidden` senza permesso e `400` per preset ignoti, duplicati o fuori range.

3. **Estensione Pi (`§4` della specifica principale):**
   - `pi/dynllm.ts`: comandi `/dynllm-steer`, `/dynllm-steer <preset> [strength]`, `/dynllm-steer off`, `/dynllm-steer default`, badge nella status bar, reset su cambio modello/revisione ed estensione di `/dynllm-metrics` con `cache`, `prefill tok/s`, `decode tok/s`, speculative hit rate e steering attivo.
