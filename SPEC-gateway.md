# DynLLM · Catalogo unico e instradamento locale e remoto

**Specifica di sviluppo · 2026-12-31 · v2**

**Risultato atteso.** Dopo un solo collegamento iniziale per installazione, cambiare modello, limiti, alias, parametri predefiniti o permessi in DynLLM deve aggiornare Pi su portatile, CT110 e OpenBot. Il normale uso di un modello continua a passare dalle API OpenAI compatibili. Una nuova capacità di NeutronStar può essere concessa a un client senza esporla agli altri.

**Ordine di lavoro.** Prima chiudere i problemi di compatibilità OpenAI in DynLLM e completare il percorso locale con le sue autorizzazioni. Nel frattempo i tre Pi usano configurazioni statiche di transizione. Poi introdurre discovery ed estensioni per le capacità aggiuntive. Per ultimi valutare graph-agent su openbot.run e OpenCode, se ancora in uso. Lo spegnimento di LiteLLM richiede una decisione operativa separata. Questa specifica non autorizza modifiche al deploy.

**Fuori perimetro.** Nuovo coding agent, replica di Team e subagent, migrazione HappyWan/video, credenziali delle subscription Codex e Antigravity, steering dinamico, editing di layer e nuove primitive di checkpoint. Conservare la compatibilità dei decision model locali.

## 0. Prima consegna · Compatibilità OpenAI del gateway

L'obiettivo è che un client generico possa indicare URL, chiave e modello e usare le operazioni dichiarate senza conoscere DynLLM. Nessun requisito di estensioni Pi, header proprietari, chiamata preliminare a `/v1/catalog` o identificativo di revisione. Lo stesso contratto si applica a destinazioni locali e remote. Le capacità specifiche richiedono autorizzazione e restano facoltative.

**Come verificare la compatibilità.** Mantenere una matrice versionata per endpoint, campo e target. Distinguere supporto nativo, traduzione senza perdita, valore neutro accettato e opzione non disponibile. Includere `GET /v1/models`, recupero di un modello per ID, Chat Completions e una sezione separata per Responses, incluse le route locali preesistenti. Censire anche gli altri endpoint OpenAI esposti. Provare ogni contratto dichiarato con richieste HTTP e client standard. Il superamento dei soli test Pi o della sola chat testuale non dimostra compatibilità completa.

### Regressioni da chiudere prima delle estensioni

Riproduzioni del 2026-12-31 con Pi 1.11.0 e copia di DynLLM, upstream e classificatore simulati. Ripetere sui sorgenti correnti. Iniziare dai test che falliscono.

| Caso | Comportamento richiesto e prova |
|---|---|
| `store: false` produce 400 in `core/chat.py` | Accettare omissione e `false` anche con SSE e strumenti. Non attivare memorizzazione. Tradurre o omettere il campo solo se il target garantisce la stessa semantica. Per `true` richiedere supporto e policy espliciti oppure restituire errore puntuale prima dell'invio. Mantenere lo schema tipizzato. |
| `reasoning_effort: low` produce 403 con il profilo corrente | Il divieto esplicito resta valido. Separare supporto del target, autorizzazione a impostare il livello e ripetizione della cronologia dell'assistente. Distinguere opzione assente, nulla, livello invalido e livello vietato. Verificare per target i livelli consentiti e la corretta prosecuzione dopo `reasoning_content` e tool call. Niente promozioni di privilegio per compatibilità. |
| Secondo turno con `role: tool` e testo `[INFO] Build ok` produce 400 `privacy_unsupported` in `api/privacy.py` | Trattare log, diff, prefissi `[` e `{` come possibili testi. Filtrare l'intero testo se classificato come tale. Il primo carattere da solo non determina il tipo. Preservare lo schema per JSON valido e fallire in modo sicuro per strutture obbligatorie malformate, ambigue o non coperte. Testare PII sintetiche, stringhe con escape, JSON annidato, chiavi duplicate, timeout e correlazione degli ID. Mai riprovare con filtro spento. |
| Payload di client diversi | Verificare `max_tokens` e `max_completion_tokens`, conflitti, limiti, parametri opzionali nulli, system/developer, blocchi testuali, `content: null` con tool call, `tools`, `tool_choice`, chiamate parallele, `response_format`, `stream_options.include_usage` e immagini sui target abilitati. Rifiutare opzioni semanticamente non rappresentabili con errore esplicito, senza inoltrare campi arbitrari. |
| JSON e SSE | Verificare ID e alias della risposta, fini turno, argomenti tool a frammenti e più indici, frame usage finale anche con `choices: []`, UTF-8, `[DONE]`, interruzione prima e durante lo stream, 429 e timeout. Formato `error` coerente con `message`, `type`, `param` e `code`, senza dati privati. Verificare rilascio delle risorse e metriche anche sugli errori. |

**Accettazione della prima consegna.** Eseguire le stesse fixture con HTTP diretto, SDK OpenAI senza personalizzazioni del trasporto e Pi senza estensioni proprietarie, con upstream locali e remoti simulati. Includere almeno una conversazione a due turni con tool e filtro reale su dati sintetici in ambiente dedicato. Verificare richieste ricevute a valle e assenza di invio sui rifiuti. Coprire le versioni Pi dei tre ambienti, con e senza gli adattamenti transitori compatibili con i permessi. Dopo le correzioni rimuovere dai profili soltanto gli adattamenti divenuti inutili.

### Uscita da `legacy_local_api`

È la modalità di coesistenza fra la vecchia API **locale di DynLLM** e il gateway. Funziona anche con CT108 spento. L'adattatore `/beta/litellm_basic_guardrail_api` è una dipendenza separata. Oggi, con il flag attivo, `/v1/models` include i modelli locali e gli alias remoti autorizzati. Gli ID locali usano il percorso storico di chat, fuori dal catalogo per identità e dalle sue policy di filtro e revisione. Con le credenziali di servizio locali e admin non impostate, le route storiche corrispondenti ammettono accessi senza chiave. Il controllo e il reload del gateway richiedono comunque l'identità admin.

- [ ] Separare fin da subito accesso amministrativo, operazioni locali di servizio e chat. Prevedere identità revocabili per portatile, CT110 e automazione. Verificare che un token chat non consenta unload o reload e che accessi anonimi, alias alternativi e ID fisici non aggirino le policy in modalità esclusiva.
- [ ] Registrare alias e profili locali, includere i target autorizzati nel catalogo e rendere coerenti elenco, risoluzione, errori e permessi per operazione. Provare due profili sullo stesso modello senza secondo caricamento. Impedire il passaggio implicito di un nome locale al cloud anche dopo riavvio completo.
- [ ] Preservare MiniCPM-OCR con `image_url` e il contratto delle route secondarie. Nella prova esclusiva lo schema di chat accetta solo testo e `_require_model` esclude target `llm` su route come OpenVINO/KServe e Responses. Verificare le operazioni effettivamente supportate e i relativi permessi senza ripristinare accessi indiscriminati. Coprire `/v1/systemone`, audio, immagini e servizi locali esistenti.
- [ ] Confrontare le due modalità in ambiente isolato, provare il rientro e documentare le credenziali necessarie. Disattivare il flag in produzione solo dopo la parità delle operazioni in uso. Lo spegnimento di LiteLLM si valuta indipendentemente.

## 1. Profili Pi durante la transizione

Profili dei tre ambienti al 2026-12-31. Distinguere il test del binario Pi dal lancio attraverso l'applicazione e dai job reali.

| Ambiente | Profilo Pi osservato | Differenze da verificare |
|---|---|---|
| Portatile | `~/.pi/agent` | Pi 1.11.0, Omarchy, web search/fetch, MCP hub, thinking predefinito low |
| CT110 | `/root/.pi/agent` | Pi 1.10.0, web tools presenti. Lista MCP vuota, OpenCode configura l'hub e una voce locale diretta a Qwen4 |
| openbot.run su VM122 | `/var/lib/openbot-svc/.pi/agent` | Web tools e hub configurati. Runtime Pi 1.12.0 presente. Verificare il launcher effettivo e l'eventuale catalogo separato dell'interfaccia |

**Profilo transitorio.** Default `dynllm/glm-5.4` (Pro), sette voci con i nomi brevi e gli ID attuali. `dynllm-mini/qwen4-35b-a3b` distingue Mini a 32k da `dynllm/qwen4-35b-a3b` a 64k. È lo stesso endpoint. Conservare le soglie di compattazione per Nano, Mini e Base. Per ora le tre installazioni usano l'unico profilo chat disponibile, con metriche e revoca condivise. Prevedere credenziali distinte prima di differenziare i permessi.

**Verifica del 2026-12-31.** I tre binari hanno caricato il default e i sette profili via RPC. Con la chiave chat le GET HTTPS reali restituiscono 15 ID su `/v1/models` e tre remoti su `/v1/catalog`. Su copie temporanee con URL di loopback e chiave fittizia sono passate 21 prove di richiesta e risposta SSE simulata, una per profilo e versione di Pi. Restano da verificare inferenza reale, secondo turno degli strumenti e launcher dei job.

Pi omette `store`. Sui tre remoti usa i limiti del catalogo (200.000 in contesto, 16.384 in uscita) e omette la selezione del reasoning. Il client non forza la policy privacy. Nessuna modifica allo storico. Una sessione aperta o ripresa con un vecchio ID richiede di verificare il modello selezionato prima di trasmettere altri contenuti, soprattutto se la conversazione era locale.

- [ ] Sulla stessa revisione di un progetto di prova, verificare Pi con DynLLM come client Chat Completions standard. Provare pianificazione senza scritture, modifica breve con test, ricerca web, MCP autorizzati, annullamento di uno stream e ripresa della sessione. Misurare tempo, qualità, token e chiamate fallite.
- [ ] In modalità piano controllare anche shell, MCP e strumenti indiretti. Se serve sola lettura garantita, usare un ambiente con permessi adeguati. Valutare esplicitamente quali strumenti abilitare su CT110.
- [ ] In OpenBot eseguire la prova attraverso il launcher e il selettore usati dai job. Se ignorano le estensioni Pi o impongono un elenco statico, documentare il vincolo e valutare separatamente l'integrazione con lo stesso catalogo. Conservare temporaneamente il percorso funzionante.
- [ ] Mantenere OpenCode disponibile durante la valutazione. Team e delega non bloccano la migrazione.

## 2. Stato del progetto e invarianti

Lavorare nella copia del progetto su CT110 preservando modifiche e file non tracciati. Usare fixture e configurazione di test separate dal servizio. Al 2026-12-31 esistono già registro, provider remoti, autorizzazioni, reload, catalogo, metriche e filtro. Le sezioni successive descrivono il risultato da verificare e completare.

| Componente | Vincolo da verificare |
|---|---|
| `dynllm/core/config.py` e registro | Preservare la configurazione locale e validare provider, alias, limiti, policy e credenziali prima della pubblicazione |
| `dynllm/api/gateway.py`, `gateway_runtime.py`, `dynllm/core/chat.py` | Stessa risoluzione per catalogo e chat, generazione fissata fino a fine richiesta, normalizzazione e permessi prima di acquisire risorse |
| `dynllm/api/routes.py`, `proxy.py`, `remote.py`, `chat_response.py` | Preservare le operazioni locali. Mantenere la lista positiva degli header, il rilascio su disconnessione e la semantica di JSON e SSE |
| `dynllm/core/vram_manager.py`, `leases.py`, `scheduler.py` | Nessun PID, prenotazione o timer locale per un alias o provider remoto. Contabilizzare a parte le risorse di un eventuale filtro locale |
| `dynllm/api/privacy.py`, `dynllm/backends/privacy_filter.py` | Verificare le regressioni del §0. Conservare l'adattatore `/beta/litellm_basic_guardrail_api` finché ha consumer |

## 3. Un solo registro con due percorsi di esecuzione

Mantenere un registro immutabile per revisione. Il catalogo pubblico e il resolver delle richieste usano lo stesso registro e la stessa funzione di autorizzazione. Ogni richiesta mantiene la revisione acquisita fino alla fine dello stream.

```text
Pi / OpenBot / graph-agent / client OpenAI
        │
        ├── GET catalog   → vista autorizzata, senza caricare modelli
        └── POST inferenza
              → identità → alias → capacità e limiti → privacy
                 ├── locale → acquisizione risorse → backend → rilascio
                 └── remoto → adattatore HTTP OpenAI compatibile
              → risposta e metriche comuni
```

Separare tre concetti.

1. **Target fisico.** Una sola configurazione per motore, pesi e risorse, oppure per provider e identificatore remoto.
2. **Alias pubblico.** Un nome stabile e un profilo di utilizzo. Pi invia l'alias. DynLLM risolve il target per ogni richiesta. Due alias sullo stesso target condividono processo, memoria e contatori.
3. **Identità del client.** Una credenziale distinta per installazione e per automazione, associata a permessi. Il nome del client dichiarato nel payload non conferisce privilegi.

### Mappa obiettivo degli alias

| Alias | Target | Finestra iniziale esposta a Pi | Note |
|---|---|---:|---|
| nano | lfm3-1.7b | 32.000 | OpenVINO, output 8.192 |
| mini | qwen4-35b-a3b provvisorio | 32.000 | In attesa di un modello da 15B. Oggi usa Base con output 8.192 |
| base | qwen4-35b-a3b | 64.000 | NeutronStar, output 8.192 |
| core | nemochonk | 100.000 | NeutronStar, capacità configurata 102.400 |
| flash | deepseek-v4.1-flash-1214 | 200.000 | ID pubblico attuale `deepseek-v4-flash` |
| pro | glm-5.4 | 200.000 | Token Plan |
| max | qwen4-max | 200.000 | Token Plan |
| decision-flash | clef-flash | — | Mantenere `POST /v1/systemone` |

Gli alias brevi sono obiettivi di configurazione. Oggi Pi usa gli ID esposti da DynLLM. Quando sarà disponibile il 15B cambiare la destinazione di `mini` nel solo registro, aggiornando capacità e limiti. Non introdurre un failover automatico verso cloud. I numeri riproducono le dichiarazioni dei client. Convalidare limiti reali, output, tool call e reasoning per target prima di pubblicarli. Verificare gli usi di `decision`, `deepseek-v4-pro` e degli ID fisici da parte di altri servizi prima della dismissione. Il supporto del protocollo decision locale è già presente.

### Esempio parziale di configurazione futura

Esempio concettuale parziale. Lo schema effettivo è quello del parser del progetto. Non copiare questo esempio direttamente nel deploy. Validare con il comando di check. I valori di output sono illustrativi.

```yaml
providers:
  tokenplan:
    type: openai_compatible
    base_url_env: TOKENPLAN_BASE_URL
    api_key_env: TOKENPLAN_API_KEY

remote_models:
  - name: ds-flash
    provider: tokenplan
    upstream_model: deepseek-v4.1-flash-1214
    operation: chat
    context_window: 200000
    max_output_tokens: 16384

aliases:
  core:
    target: nemochonk
    context_window: 100000
    max_output_tokens: 16384
    defaults: {reasoning_effort: low}
    allow: [chat, streaming, tools, reasoning, thinking_budget, usage]
  mini: {target: qwen4-35b-a3b, context_window: 32000, max_output_tokens: 8192}
  base: {target: qwen4-35b-a3b, context_window: 64000, max_output_tokens: 8192}
  flash: {target: ds-flash}

clients:
  interactive:
    credential_env: PI_INTERACTIVE_KEY
    aliases: [core, mini, base, flash]
    allow: [chat, streaming, tools, reasoning, thinking_budget, usage]
  automation:
    credential_env: BOT_KEY
    aliases: [core, flash]
    allow: [chat, streaming, tools, usage]
```

Rifiutare collisioni, riferimenti mancanti, catene di alias, limiti incoerenti, URL o credenziali mancanti per provider abilitati e combinazioni incompatibili. Gli alias senza `allow` ereditano il set standard compatibile, senza privilegi nativi. Nessun segreto in YAML, catalogo, log o esempi. Il bootstrap dei client contiene solo URL fidato, riferimento alla credenziale e ID stabile del provider Pi.

## 4. Capacità per client e isolamento di NeutronStar

**Regola centrale.** Calcolare i permessi effettivi come intersezione di capacità implementate dall'adattatore, opzioni abilitate per il modello, profilo dell'alias e permessi dell'identità per quell'operazione. Per i limiti numerici usare il minimo applicabile. Una capacità assente è disabilitata. L'alias può avere default interni che il chiamante non può sovrascrivere.

| Richiesta a `core` | Pi interattivo autorizzato | Automazione dell'esempio | Amministrazione |
|---|---|---|---|
| Chat standard e tools | Sì | Sì | Permesso separato |
| Impostare `thinking_token_budget` | Sì, nel limite configurato | No | Permesso separato |
| Configurare VRAM, scaricare modelli | No | No | Solo canale amministrativo |
| Attivare steering | Fuori v1 | Fuori v1 | Fuori v1 |

- Identità verificata dal server. Usare credenziali revocabili e trasporto protetto. Impedire accessi diretti ai worker e alle route amministrative da client di inferenza. Conservare il canale di gestione separato. La restrizione vale al confine dell'API. Un processo con accesso root su CT110 può raggiungere file e worker locali. Per un isolamento effettivo usare utenti e permessi distinti.
- Esporre funzioni semantiche comuni. L'adattatore NS traduce `thinking_budget` nel campo `thinking_token_budget` solo dove implementato. NemoChonk e Qwen4 hanno livelli di reasoning differenti. Pubblicare solo i valori verificati per modello. Le funzioni di processo, le variabili `NS3_*` e `/v1/vram` restano interne.
- Usare uno schema di opzioni ammesse per operazione. Normalizzare prima della verifica anche eventuali campi equivalenti, rifiutare duplicati ambigui e parametri sconosciuti con effetto sul motore. Validare il **body effettivamente inoltrato**. Vietare accessi indiretti tramite ID fisico, alias alternativo, campi extra, endpoint secondari o header. Lasciare intatti ordine dei messaggi, tool call e argomenti JSON non modificati.
- Parametri espliciti autorizzati prevalgono sui default dell'alias, poi del target e del backend. Un valore fuori limite genera un errore indicativo. Un parametro non autorizzato viene rifiutato, mai ignorato silenziosamente.
- Risposte di errore OpenAI compatibili con codice stabile. Usare 401 per autenticazione mancante o errata, 404 per modello non visibile, 403 per operazione vietata su modello visibile, 400 per opzione incompatibile, 503 con `Retry-After` per indisponibilità temporanea.

## 5. Discovery e aggiornamenti dei tre Pi

Conservare `GET /v1/models` come elenco compatibile, filtrato per identità. Usare `GET /v1/catalog` per i metadati completi del client. La discovery elenca anche i modelli configurati che non risiedono in memoria. Nessuna inferenza, prenotazione GPU o chiamata cloud durante la lettura.

Esempio di vista interattiva, con limiti di esempio.

```json
{
  "schema_version": 1,
  "revision": "r42",
  "models": [
    {
      "id": "core",
      "name": "Core · NemoChonk",
      "location": "local",
      "operation": "chat",
      "api": "openai-completions",
      "input": ["text"],
      "context_window": 100000,
      "max_output_tokens": 16384,
      "capabilities": {
        "streaming": true,
        "tools": true,
        "reasoning_efforts": ["none", "low", "high", "max"],
        "thinking_budget": {"min": 0, "max": 4096},
        "usage": true
      },
      "defaults": {"reasoning_effort": "low"}
    }
  ]
}
```

1. Generare il catalogo dal registro. Pubblicare soltanto metadati tipizzati, mai configurazione grezza, path, URL upstream, codice, comandi, credenziali o header arbitrari. Per l'automazione dell'esempio omettere i controlli di reasoning riservati.
2. Distinguere `operation` da `backend` e `model_type`. Pi deve proporre nel selettore le sole chat abilitate per uso interattivo. Un OCR configurato come `llm` richiede scelta esplicita. Mappare decision e immagini sui tipi Pi dedicati solo con adattatore verificato. Audio, filtri, detection e segmentazione mantengono le proprie API.
3. Distribuire una sola estensione riusabile. Usare `pi.registerProvider` con ID fisso `dynllm`, catalogo iniziale e `refreshModels` con timeout e cancellazione. Riutilizzare il trasporto Chat Completions di Pi. Tradurre metadati in `contextWindow`, `maxTokens`, input, supporto reasoning e livelli validi. Mostrare i controlli compatibili con il modello selezionato. Le impostazioni di inferenza rimangono sul server quando Pi non deve inviarle.
4. Aggiornare all'avvio e a intervalli limitati mentre Pi è inattivo, con aggiornamento manuale disponibile. Gestire `ETag` e `If-None-Match` sulla vista autorizzata. Isolare l'eventuale cache per endpoint e identità, senza segreti. Se il server è irraggiungibile segnalare dati scaduti e lasciare utilizzabili gli altri provider. Su 401/403 invalidare la vista. Non riutilizzare il catalogo di un'altra identità.
5. Applicare atomicamente configurazioni validate. Prevedere un comando amministrativo di verifica e ricarica per mapping, profili e default. Se la validazione fallisce, resta attiva la revisione precedente. Le modifiche fisiche ai backend possono richiedere drenaggio e riavvio controllato. Documentarne l'effetto.
6. Al cambio di revisione ricalcolare i limiti prima del turno successivo. Se il modello sparisce, fermarsi e richiedere una scelta. Mai spostare una conversazione locale sul cloud automaticamente. Vincolare alias e destinazione con un identificatore opaco di revisione inviato da Pi. Se la revisione inviata è obsoleta, rispondere 409 prima dell'inoltro. Ricaricare il catalogo e ottenere conferma per cambi di target o riduzioni incompatibili del contesto. Per client standard senza revisione vietare il cambio implicito da locale a remoto sullo stesso alias.
7. Al passaggio dai profili statici agli alias, rimappare default e compattazione, incluso `dynllm-mini`. Considerare anche i riferimenti storici `litellm/*`. Preservare la ripresa delle vecchie sessioni con una mappa di compatibilità, senza riscrivere lo storico. Derivare le soglie dai limiti correnti o da profili centrali, verificando il comportamento della versione Pi effettiva. Rimuovere le definizioni statiche concorrenti dopo il collaudo.

Per evitare di ripubblicare l'estensione a ogni novità, descrivere i controlli autorizzati con tipi, intervalli, valori ammessi, unità e default. Pi può renderizzare i tipi noti con un controllo generico e ignorare quelli sconosciuti. La traduzione nei campi nativi e la validazione spettano all'adattatore del server. Versionare le modifiche incompatibili allo schema.

**Accettazione.** Cambiare una sola volta in DynLLM la destinazione di `flash` e il limite di `core`, aggiungere un alias e rimuoverne un altro. I tre client rilevano la nuova vista entro un ciclo di refresh, senza toccare `models.json`, senza riavviare Pi e senza cambiare uno stream in corso. Testare anche la UI e un job simulato di OpenBot. Nuovi tipi di operazione possono richiedere una nuova versione dell'estensione.

Riferimenti per il client · [provider Pi](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/custom-provider.md) e [tipi di modello](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md). Il 2026-12-28 è stato verificato offline il refresh a sessione aperta in Pi 1.11.0 con dati simulati. È ancora da verificare l'integrazione end-to-end.

## 6. Cloud e filtro privacy

### Adattatore OpenAI compatibile

Verificare `POST /v1/chat/completions` con e senza SSE. Usare un client asincrono riutilizzabile per provider, pool e scadenze separati. Costruire URL e autorizzazione solo dal provider configurato. Validare TLS, escludere redirect non autorizzati, usare una lista positiva degli header e togliere le credenziali dei client anche sul percorso locale. Il client non può fornire URL o chiavi upstream.

Riscrivere `model` verso il target, mantenere l'alias pubblico nelle risposte normali e negli eventi SSE che contengono il campo. Preservare tool call incrementali, reasoning, usage, errori e `[DONE]`. Gestire frammentazione UTF-8, commenti SSE e frame divisi senza bufferizzare l'intera generazione. Chiudere l'upstream su timeout o disconnessione, anche se il client abbandona prima del primo evento. Propagare 429 e `Retry-After`. Evitare duplicazioni di richieste già accettate o parzialmente trasmesse. Nessun fallback automatico fra domini di privacy. Verificare quali fallback di LiteLLM servono davvero.

### Privacy esplicita, applicata prima dell'invio

Proposta per Pi · comando di sessione `/privacy on|off|default`, indicatore visibile e header `X-DynLLM-Privacy: on|off`. L'assenza usa la policy configurata. Per client standard usare un default per client, alias o destinazione. Un requisito `required` prevale sempre e il tentativo di disattivarlo restituisce 403. In produzione con un solo backend di filtro e policy `auto`, il filtro è attivo di default sui remoti. Preservare la policy durante la migrazione e misurarne costo ed effetti.

- Selezionare esplicitamente il backend `privacy_filter`. Verificare anche l'adattatore beta finché necessario. Evitare chiamate HTTP ricorsive e la selezione accidentale di un classificatore generico.
- Applicare il filtro abilitato anche ai messaggi di sistema, alla cronologia, ai risultati degli strumenti e agli argomenti testuali. Preservare validità JSON, correlazione e nomi strutturali. Definire una copertura esplicita per schemi, descrizioni, metadati, allegati e contenuti multimodali. Con filtro attivo rifiutare payload non coperti invece di inviarli in chiaro.
- Se il filtro richiesto non è disponibile, va in timeout o non completa l'analisi, interrompere prima dell'upstream. Segnalare l'esito senza registrare contenuto o dati personali. Un filtro PII non garantisce il riconoscimento di tutti i segreti.
- Misurare il costo RAM e la latenza del filtro locale. Rilasciare le sue risorse prima dell'acquisizione del modello di chat. Una richiesta remota senza filtro resta indipendente dal manager locale. Una richiesta filtrata può dipendere dalla disponibilità del filtro, con timeout limitato.

Riferimenti · [streaming HTTPX](https://www.python-httpx.org/async/), [HTTP e proxy](https://www.rfc-editor.org/rfc/rfc9110.html), [credenziali bearer](https://www.rfc-editor.org/rfc/rfc6750.html).

## 7. RAM di sistema, uso manuale e metriche

Il proprietario riferisce che il 2026-12-26 il carico di DynLLM si è sovrapposto all'uso manuale di NeutronStar. La saturazione della RAM del nodo ha bloccato anche LiteLLM. Il prestito di VRAM fra modelli gestiti non copre un worker esterno. Nei due target grandi manca `ram_mb`, per cui `_host_ram_ok` salta quel controllo.

- Prima di fare prove concorrenti introdurre una prenotazione condivisa fra DynLLM e i launcher manuali NS, benchmark e laboratorio. Acquisire atomicamente prima del carico, mantenere fino alla chiusura effettiva del worker e recuperare in caso di crash. Rispettare il modello residente anche tra due richieste. La modalità manuale esclusiva deve consentire il drenaggio senza interrompere uno stream. I job in conflitto ricevono 503 con attesa limitata e riprogrammazione. Un processo esterno che ignora il protocollo resta un rischio da segnalare.
- Stimare picco di caricamento e regime per modello, memoria pinned, contesto e filtro. Riservare margine per Proxmox e gli altri guest. Controllare sia il cgroup del CT sia il margine del nodo tramite un dato affidabile o un budget conservativo imposto dall'host. Trattare esplicitamente stime mancanti e telemetria scaduta. Nessun accesso amministrativo a Proxmox nel client Pi.
- Conservare prestiti VRAM e contatori attuali. Un cloud non filtrato deve rispondere anche con il lock GPU occupato. L'OOM di sistema può comunque fermare entrambi i percorsi. Misurare la memoria restituita spegnendo CT108 prima di aumentare i budget.
- Raccogliere ID richiesta, alias, revisione, backend, stato, attesa, primo contenuto visibile o prima tool call, durata, token input/output/cache, annullamenti ed errori. Separare token/s osservati da Pi, tempi del proxy e telemetria interna del motore. Valori assenti restano ignoti. Aggiungere metriche NS opzionali come prefill effettivo e origine della cache, senza imporle agli altri backend.
- Propagare un ID server su risposte normali e SSE. Usare `usage` standard quando presente. Pi può mostrare i dati ulteriori su richiesta tramite una vista autorizzata per identità e ID, con conservazione limitata. Evitare eventi SSE proprietari per i client generici. Nessun prompt, risposta, argomento di tool o credenziale nelle metriche.

## 8. Consegne incrementali e test

| Ordine | Consegna verificabile | Prova minima |
|---|---|---|
| 0 | Compatibilità OpenAI e filtro | Eseguire la matrice del §0 sui due percorsi. Nessun client standard dipende dall'estensione. Regressioni su store, reasoning, output tool, SSE, errori, cancellazione e timeout coperte |
| 1 | Parità locale e isolamento | Provare il passaggio fuori da legacy in staging. Alias e ID fisici rispettano le policy. OCR, System One, KServe e altri endpoint in uso funzionano. Testare revoca, reload e riavvio |
| 2 | Risorse prima delle prove concorrenti | Simulare uso manuale più job, riavvio, prestiti, rilascio e misure mancanti. Nessun test OOM sul nodo. Questo lavoro può iniziare in parallelo al §0 |
| 3 | Catalogo comune, poi estensione Pi | Eseguire la checklist dei tre profili, aggiornare in sessione, isolare identità e cache, simulare offline, revoca, riduzione del contesto e cambio di modello. Verificare metriche e opzioni NS autorizzate |
| 4 | Ultimi consumer e dismissione | Solo dopo il collaudo Pi valutare graph-agent su openbot.run e OpenCode se mantenuto. Verificare gli altri consumer, traffico residuo e rientro prima dello stop |

**Prima modifica consigliata nel repository.** Aggiungere le riproduzioni del §0 ai test di contratto. Correggere la normalizzazione delle richieste e il trattamento dei risultati tool nel gateway comune. Mantenere i test negativi per le capability negate. Verificare poi il passaggio al registro locale con i backend speciali e un client OpenAI generico prima di lavorare all'estensione Pi.

Usare il workflow Python/uv del progetto e aggiungere fixture locali e test asincroni. Estendere i test di streaming, lifecycle, lease e System One già presenti. Eseguire `uv run pytest` e `uv run ruff check dynllm tests` in una copia di sviluppo. Documentare in README e configurazione di esempio la sintassi effettivamente implementata, inclusi errori e compatibilità.

**Passaggi successivi da concordare.** Conservare le copie delle tre configurazioni Pi e il servizio precedente durante la prova. Collaudare il launcher di OpenBot senza avviare job reali. Evitare duplicazione di traffico e invio dei prompt locali al cloud. Per il rientro ripristinare insieme `models.json`, `auth.json` e `settings.json` del profilo interessato, preservando proprietario e permessi, quindi aprire una nuova sessione. A fine percorso censire graph-agent/Kei, OpenCode, job periodici e altri consumer del vecchio URL.

**Criterio di dismissione.** Tutti i consumer necessari funzionano senza dipendere da CT108, i job periodici hanno completato un ciclo rappresentativo, il vecchio gateway non riceve più traffico applicativo necessario e il rientro è stato verificato. Provare prima lo stop reversibile di CT108 e misurare memoria e latenza. L'eliminazione del CT resta un'operazione distinta.
