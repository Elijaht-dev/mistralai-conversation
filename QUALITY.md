# Quality and architecture

This document describes the integration's runtime guarantees, verification and
release requirements. User configuration is covered in [README.md](README.md).

## Architecture

| Area | Responsibility |
| --- | --- |
| Home Assistant entities | Thin Conversation, AI Task, STT and TTS adapters |
| Configuration | One account entry with typed feature subentries and versioned migrations |
| Provider boundary | Official Mistral SDK and generated request/message types |
| Shared state | Typed `ConfigEntry.runtime_data` and coordinator-managed discovery/availability |
| Model selection | Curated menus, custom IDs, capability validation, aliases and retirement repairs |
| Conversation engine | Message conversion, streaming, native reasoning replay and bounded tool execution |
| Media | Bounded attachments, image downloads and local speech normalization |
| Support | Translated errors, reauthentication, repairs and redacted diagnostics |

### Lifecycle and compatibility

Home Assistant 2026.7.4 is the supported minimum. The runtime pins Mistral SDK
3.12.0. CI tests the current primary Home Assistant baseline (`requirements_test.txt`,
currently HA 2026.12.3 with Core's HTTPX2 2.14.0 pin) alongside older compatibility
baselines. Older HA versions install HTTPX2 through the SDK's dependency. CI
tests those baselines with HTTPX2 2.16.0, which resolved in clean installations.

HA 2026.11 supplies the shared HTTPX2 client. Older supported versions use an
owned HTTPX2 client per account with HA's verified TLS context. Setup failures,
cancellation and unload release owned resources without closing HA's shared
transport. SDK construction, synchronous cleanup and blocking media work run
in the executor. Services and SDK imports are prepared before requests.

Realtime STT and TTS use a separate verified WebSocket per request. Session
configuration must be acknowledged before input upload. Input and response
tasks are supervised and cancelled on failure or entity removal. TTS also
closes requests when its audio generator is closed, including paused consumers.

Configuration migration 1.5 preserves explicit model choices and materializes
previous implicit defaults before new entities adopt Voxtral 3 and Large 4.
Saved voices and normalization options are preserved; TTS requires an explicit
voice selection.
Configuration migration 1.6 materializes Standard synthesis mode for existing
TTS entities without changing models, voices, audio options or subentry IDs.
Configuration migration 1.7 materializes the legacy STT language setting:
pipeline language in Batch and automatic detection in Realtime. Explicit saved
language choices, model selections, modes and subentry IDs are preserved.
Configuration migration 1.8 records Global for accounts without a processing
region and preserves explicit choices. The SDK server is restricted to Global,
EU or US for both credential validation and the shared client. Realtime STT and
TTS derive their WebSocket hosts from that client. An invalid server value
stops client creation. Regional failures never trigger a retry on Global.
Configuration migration 1.9 materializes `web_search: "off"` for existing
Conversation subentries while preserving any explicit saved value.
Configuration migration 1.10 materializes `custom_vocabulary: ""` and
`assist_vocabulary: False` for existing STT subentries only, preserving
explicit values, subentry IDs and non-STT subentries. All four entity config
forms group less common controls inside a collapsed `advanced` section while
persisting flat subentry data, preserving omitted sections and expanding
`advanced` automatically on nested validation errors.
Configuration migration 1.11 materializes `additional_languages: ""` on
existing STT and TTS subentries only without altering saved models, voices,
languages, normalization, vocabulary or subentry IDs.

### Token usage tracking

- Every Conversation, AI Task, STT and TTS entity exposes four attributes
  (`last_input_tokens`, `last_output_tokens`, `total_input_tokens`,
  `total_output_tokens`) via `MistralBaseEntity.extra_state_attributes` without
  adding sensor entities.
- Accounting reads only explicitly reported non-negative integers (checking
  Pydantic `model_fields_set` and sanitizing raw SSE JSON before coercion) so
  omitted SDK defaults (`0`) remain `None` while explicit zeros are preserved.
- Each request uses a local accumulator so concurrent invocations stay isolated,
  tool rounds sum once per request, repeated stream snapshots replace rather
  than sum per direction, confirmed counts survive later tool or image-download
  failures, pre-call validation errors and HA TTS cache hits leave counters
  unchanged, and speech audio-sample counts (`SpeechStreamDone.usage`) are
  discarded.
- Cumulative totals persist per account in Home Assistant storage
  (`mistral_conversation.<entry_id>.usage`, storing only identifiers and
  counters), restore before initial entity state publication, coalesce writes,
  flush on unload and shutdown (`EVENT_HOMEASSISTANT_FINAL_WRITE`), protect
  newer storage schema versions from destructive overwrites, and remove records
  when subentries or the account entry are deleted.

### Models, conversation and tools

- Discovered capabilities are authoritative for known models. Unknown custom
  and fine-tuned IDs remain configurable.
- Exact model IDs take precedence over aliases. Documented model-specific
  reasoning rules are shared by configuration and runtime.
- New Conversation and AI Task data entities use Mistral 5 Nano with low
  reasoning and temperature 1. Legacy migrations and missing settings keep
  the previous Small defaults. Nano and Flash, including their 5.0 IDs,
  require temperature 1 and accept automatic, low, high or maximum reasoning.
  Configuration, repair and request validation reject incompatible settings.
- Repairs use discovery metadata for each configured model, including the
  independent AI Task image tool. The SDK deprecation date is distinct from
  retirement. Only explicit confirmation changes a setting. Known replacements
  must support the saved options. Debug logs identify the model IDs, setting,
  date and provider suggestion without logging entity titles or the catalog.
- Automatic reasoning leaves the choice to Mistral. Unsupported reasoning
  parameters are omitted or rejected locally, according to model capabilities.
- Provider-native signed reasoning is replayed in its original format.
  Signatures are never altered, exposed or logged.
- Home Assistant owns tool schemas, validation and execution. Malformed,
  incomplete or ambiguous streamed calls are rejected before execution.
- Conversation requests use a deterministic SHA-256 prompt-cache key derived
  from the domain, account entry ID, subentry ID and configured model. It is
  stable across conversations, tool rounds and reloads and contains no prompt,
  credential or user data. AI Task retains its per-conversation key.
- Prompt-cache keys group requests with matching provider prefixes. Every
  request sends the complete HA-provided prompt and tools; HA remains
  responsible for prompt preparation, exposure and permissions.
- Stream usage traces retain total input/output counts and add
  `cached_input_tokens` only for a provider-reported integer between zero and
  the total input count. The integration filters invalid optional counts before
  SDK validation and distinguishes a reported zero from a missing count.
  Usage-only events are supported. Traces exclude cache keys and prompts.
  Integration debug logging reports the same numeric counts without request or
  response content.
- Conversation replay omits external tool calls and their matched results
  while preserving user messages, replies and ordinary tool exchanges.
  Home Assistant's original chat log is not modified.
- Conversation web search is opt-in (`off` by default) and available only on
  Global. Leaving it disabled keeps Chat Completions and prompt caching
  unchanged. When set to `standard` or `premium` on Global, Conversation routes
  through `client.beta.conversations.start_stream_async` with `store=False`,
  appends plain-spoken guidance once per request (without modifying saved
  prompts or `ChatLog`), reserves one of the 128 declared tool slots for the
  connector, replays stateless entries (excluding external tool pairs and
  signed Chat Completions `ThinkChunk` payloads), enforces unambiguous call
  identities, `FunctionCallEvent` confirmation status and terminal
  `ResponseDoneEvent` completion before executing streamed/parallel Home
  Assistant `FunctionTool` calls, ignores non-text citation chunks, fails
  closed on blank or reasoning-only replies, and traces numeric
  `connector_tokens`/`web_search_calls` without logging queries, search
  results or unknown connector names. Incompatible settings (`safe_prompt=True`
  or known unsupported Ministral 3 models) fail closed locally. On regional
  endpoints, saved web-search choices are preserved and inactive without
  retrying on Global.
- Structured AI Task data uses native JSON-schema output.
- AI Task evaluation is available on HA 2026.11 or newer and uses the entity's
  configured data model. Each request runs without tools or shared chat history.
  Evaluation uses native JSON-schema output and validates the complete set of
  answers and probabilities locally. Choice and score are derived from the
  returned distributions. Probabilities are model estimates.
- The integration keeps evaluation inputs and replies out of its logs and
  conversation history. Provider failures use translated errors without provider
  text. Cancellation and unload close active evaluation streams.

### Voice and image handling

New STT and TTS entities default to Voxtral Mini Transcribe Realtime 3.1 and
Voxtral Mini TTS 3.1. No migration changes previously selected models or voices.
Both 3.0 and 3.1 Realtime transcription IDs retain WebSocket routing when
discovery metadata is unavailable.

STT Automatic resolves discovered capabilities before documented IDs. Explicit
modes cannot bypass known incompatibilities. Unknown IDs use Batch unless
Realtime is selected. Assist owns end-of-speech; Realtime turn events are
advisory and the final transcript is required. Failures do not trigger a retry
through another endpoint.

Realtime STT groups incoming PCM into 3,200-byte frames (100 ms) and sends
the final partial frame before flushing and ending input. Only a nonempty
final transcript received after a successful upload can reach Assist. The
entity tracks the request through WebSocket closure. Unload cancels active
requests and waits for pending closures. A late cleanup failure cannot
invalidate a delivered transcript.

Documented Voxtral Realtime models (`3-1`, `3-0`, `3`, `2602` and their
documented aliases) request a 720 ms streaming delay. The session must
confirm that value before the first audio frame. Unknown and custom models
omit the parameter.

New STT entities follow the Assist pipeline language in both modes. Each entity
can instead use automatic language detection or a fixed supported language.
Assist language resolution follows a strict precedence order (STT discovery
metadata, then documented model tables, then conservative fallback optionally
extended by Advanced additions scoped to `(model, region, operation)`).
Explicit empty discovery lists (`languages: []`) disable language pinning while
keeping automatic mode available; malformed model cards retain previously
discovered metadata. Compatible regional tags are expanded offline from a
pinned Unicode CLDR 49.0.0 index (`scripts/generate_cldr_locales.py`, carrying
the Unicode License V3 notice inside the packaged integration), preserving
script/region restrictions, `zh`/`yue` separation and explicit Assist-to-provider
parameter mapping. Language support is revalidated immediately before provider
submission; invalid saved settings fail before reading audio. Realtime sends
the resolved language through the SDK session update and requires
acknowledgement of a pinned language before uploading audio; missing or
mismatched values close the request. TTS resolves documented/fallback/scoped
languages dynamically, keeps the configured voice first in `async_get_supported_voices`
and preserves the saved voice across regional locales. Diagnostics redact
`additional_languages` and `additional_languages_scope` while exposing public
`audio_transcription_languages` metadata.

STT model discovery parses `BaseModelCard.audio_transcription_capabilities`
using Pydantic `model_fields_set` so an omitted or null `context_bias` stays
unknown rather than collapsing to the SDK's `False` default. Vocabulary hints
(`context_bias`) are sent only when enabled and support is confirmed for the
active model, transport mode and account region. Explicit negative capabilities
always override any fallback; missing metadata pauses vocabulary until confirmed.
Paused STT entities keep transcription working without hints, skip Assist
exposure lookups, retain saved settings and raise one non-fixable warning issue
per affected entity (`stt_vocabulary_paused_<subentry_id>`), updated on setup,
reconfiguration, model replacement and discovery refresh, independent of model
deprecation repairs.

When vocabulary is enabled and supported, typed custom phrases are normalized
and validated against local safeguards (256 unique phrases, 256 UTF-8 bytes per
phrase, 8 KiB total). When the Assist switch is enabled, current Assist exposure
(`async_should_expose`) and ordered aliases (`intent.async_get_entity_aliases`
with `allow_empty=True`) are collected freshly right before sending hints,
skipping disabled, unexposed, stale, cleared-alias and ID-only registry-less
entities. Deduplication compares NFKC-normalized casefolded keys while keeping
original spelling, prioritizing custom phrases, then preferred entity names,
then extra aliases in a stable order; oversized automatic phrases are skipped so
smaller eligible phrases still fit. Empty or paused lists omit `context_bias`
from both Batch file requests and Realtime pre-audio `session.update` messages.
Provider failures on biased requests retain error classification without
retrying across modes or regions and keep provider text out of logs and errors.

TTS normalization measures provider WAV audio and applies a second FFmpeg pass.
Gain and peaks are bounded; silence and short/unmeasurable clips are not
amplified. Audio stays in process pipes. Timeout, cancellation and unload reap
subprocesses. Normalization failure does not return unprocessed audio or mark
the provider unavailable. Resampling and lossy encoding can shift decoded peaks.

TTS Standard preserves the buffered HTTP path. Explicit Realtime mode bridges
HA's incremental text/audio interface to the official SDK speech protocol in
`responsive` mode. It requires normalization to be disabled, including service
overrides. Known speech modes and output formats are validated against discovery;
missing metadata does not prohibit custom models. Voice selection is explicit.

Realtime TTS validates its session acknowledgement. When Mistral echoes a
voice identifier, UUID/slug aliases are verified against the official voice
record and unrelated voices are rejected before text upload. When Mistral
resolves a requested preset or saved voice internally into reference audio
(`is_ref_audio=True` with no voice identifier), that acknowledgement is
accepted without replacing the saved selection; contradictory states
(`is_ref_audio=True` alongside a voice string, or `is_ref_audio=False` with
no voice) still fail closed. Metadata lookup shares the 10-second setup
deadline and preserves authentication, rate-limit and transport error
classification. Sanitized debug logs record Realtime STT/TTS setup and failure
categories without voice IDs, prompts, transcripts, audio or provider error
text.
It decodes each base64 delta strictly and requires a final speech event after
input completion. It then closes the one-generation connection from the client
side, following the SDK contract. The provider may end TCP without a WebSocket
close frame after its final event.
Missing or premature final events still fail closed. A coalescing byte buffer
decouples protocol reads from a slow HA converter or audio consumer. It is
bounded by the cumulative 25 MiB output limit; fast readers receive audio
immediately. The WebSocket frame queue is also bounded. Text/audio limits are
cumulative and the request deadline runs independently of consumer speed. Provider failures
never cause an HTTP retry. A late failure invalidates the result but cannot
withdraw already played audio. Protocol errors contain only integration-owned
messages; provider event payloads and close-frame reasons are not logged.
WebSocket control frames and keepalive continue to be processed while HA's audio
consumer is paused. The overall 300-second deadline still closes stalled
provider requests independently of the consumer.

Container audio allows HA to convert for satellite playback. Raw Mistral PCM
remains float32 little-endian mono at 24 kHz and must not be labelled as Assist
16-bit PCM. Local TLS and mocked incremental-stream tests cover transport and
HA conversion; a physical satellite and measured playback latency are separate
release validation requirements.

Regional endpoints do not support the image tool or Files API. Regional AI Task
entities omit image generation from their advertised features and hide its
model setting while preserving the saved value. Image attachments for data
tasks remain subject to model capabilities.

On Global, image generation uses Mistral's Conversations API with only the
image-generation tool and `store=False`. It creates no saved agent. Known models must advertise
vision for references, which use supported image formats.
The first valid image is returned through HA's native media result; a text-only
answer is an error.

Files API IDs take priority over URLs. URL-only results must come from the
image tool's structured result, never assistant text. Only HTTPS Mistral file
hosting and signed Azure Blob storage URLs are accepted. Downloads reuse the
account transport without forwarding authentication, default headers or cookies;
redirects are rejected. Both formats share the byte, decoding and timeout bounds.

Cleanup attempts deletion of deduplicated generated file IDs returned by the
request. A cleanup failure does not discard an image already retrieved.
URL-only results cannot be deleted through the Files API. Neither deletion,
signed-link expiration nor `store=False` guarantees zero provider retention.
Home Assistant owns its local media copy.

### Failures and privacy

Account setup and reconfiguration validate the key through model discovery in
the selected region before saving either setting. Reconfiguration can reuse the
stored key. Reauthentication always uses the saved region. Failed validation
preserves the active configuration. A successful change reloads the same entry
with its existing subentries and entity IDs. Password fields start empty.
Client initialization logs only the region and SDK endpoint at debug level.
Diagnostics read SDK package metadata in the executor.

Authentication starts reauthentication. Timeout, connection, rate-limit and
provider failures remain distinct. Connection failures update availability and
schedule discovery recovery; validation and rate-limit errors do not mark the
account offline.

Empty streams, explicit stream errors, unsupported content, malformed media and
exceeded limits fail closed. Diagnostics redact credentials, prompts, voice IDs
and custom STT phrases. Integration traces and integration-owned logs exclude
prompt, attachment, audio, vocabulary, unrecognized protocol event strings and
signed storage URL content (keep third-party SDK and WebSocket transport debug
loggers disabled in normal operation). Provider error text is bounded and
normalized, and omitted from biased STT failure logs. See
[SECURITY.md](SECURITY.md) for deployment guidance and private vulnerability
reporting.

## Limits

| Bound | Value |
| --- | --- |
| Declared tools / tool rounds | 128 / 10 per request |
| Configured response tokens | 32,768 maximum |
| Attachments | 10 files, 20 MiB each |
| Generated image | 20 MiB; 2,048-token text-output limit |
| STT input / TTS output | 25 MiB per request |
| STT vocabulary hints | 256 unique phrases, 256 UTF-8 bytes per phrase, 8 KiB total (local safeguard) |
| TTS input text | 5,000 characters |
| Setup / provider request timeout | 10 / 300 seconds |
| Realtime / image generation and download | 300-second overall deadline |
| Generated-file cleanup | Separate 10-second deadline |
| Voice discovery | 1,000 rows maximum |
| Speech normalization | 30 seconds including queue time; two jobs per account |
| Loudness target / maximum upward gain | Whole-number -24 to -12 LUFS / 20 dB |
| Normalization true-peak ceiling | -2 dBTP during processing |
| FFmpeg diagnostic output | 64 KiB |

## Automated assurance

CI runs formatting, lint, dependency checks, HA-native tests, coverage, offline
HACS validation and Hassfest. Public repositories also run the official HACS
validator. Strict mypy runs on the primary HA baseline. Branch coverage must
remain at or above 85%.

CI runs one pinned environment per HA baseline. The primary environment tracks
matching PyPI `homeassistant` and `pytest-homeassistant` releases through
Dependabot (`requirements_test.txt`) without hardcoding the version in
`.github/workflows/validate.yml`. Older baselines use their matching fixture
packages. Fresh-process tests enable HA's blocking-call detector and exercise
the real SDK with mocked HTTP and local TLS transports.
Normal tests and CI never call the live Mistral API.

The primary test baseline is currently HA 2026.12.3 with `pytest-homeassistant==2026.12.3`.
Test environments pin mypy 2.5.0, Ruff 0.17.8 and Mutagen 1.48.1.
The test environment pins PyTurboJPEG 2.6.1. A real JPEG encode/decode test uses
checksum-verified libjpeg-turbo 3.2.1. Setup and commands are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Recorded validation

### Version 1.8.0 validation

Automated validation completed on 2026-12-31 under Python 3.14.7 with Mistral
SDK 3.12.0. Ruff formatting and lint, strict mypy on the primary baseline,
dependency checks, English/French translation parity, offline Unicode CLDR
49.0.0 generator verification (`scripts/generate_cldr_locales.py --check`),
offline HACS validation and release zip packaging passed.

| Home Assistant | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- |
| 2026.12.3 | 1,047 / 0 | 95.00% | 91.49% |
| 2026.10.4 | 1,003 / 44 | 93.34% | 89.81% |
| 2026.7.4 | 1,003 / 44 | 93.39% | 89.81% |

Older HA baselines skip the 44 AI Task evaluation tests because that API
requires HA 2026.11. Automated suites cover three-state STT language discovery
(published list, explicit empty `languages: []`, omitted/null and malformed
payload retention/invalidation), offline CLDR 49.0.0 regional expansion and
Assist-to-provider parameter mapping (`en-GB`, `pl-PL`, `fr-CA`, `pt-BR`,
`zh`/`yue`, `no`/`nb`, `tl`/`fil`, script/region restrictions), scoped
**Additional language codes** overrides and migration 1.11, self-clearing STT
language conflict repairs, TTS configured-voice ordering, Standard/Realtime
TTS cancellation and unload teardown, per-entity token usage tracking and raw
integer validation across Conversation, AI Task, STT and TTS, concurrent
request isolation, per-account storage persistence/shutdown flush/pruning and
diagnostics redaction.

Live verification covered:

- **Home Assistant 2026.12.4 (Global, backed up with SHA-256 rollback)**:
  exercised 9 temporary subentries and 6 non-default Assist pipelines after
  `ha core check` and a full Core restart. Migration `1.9 -> 1.11` preserved
  all existing entities and Assist pipelines. Live `/v1/models` exposed 59
  STT languages on Voxtral 3.1 (`445` Assist STT tags including `en-GB`,
  `pl-PL`, `yue-HK`, `nb-NO`, `fil-PH`), `380` Assist TTS tags and explicit
  `languages: []` on `voxtral-mini-transcribe-realtime-2602` (rejecting
  language pinning while allowing automatic mode).
- **Live entities and persistence**: verified Standard (normalized) and
  Realtime (unnormalized) TTS on `en-GB` and `pl-PL` (configured voice sorted
  first, HA cache hit, sample counts excluded from token attributes); Batch
  and Realtime STT including cancellation/follow-up and Realtime partial
  input accumulation (`prompt_tokens` without `audio_tokens`); Conversation
  ordinary turns, local-intent bypass, read-only `GetDateTime` tool round
  trip and Global standard web search; AI Task structured data, HA 2026.12
  evaluation, text-only and reference image generation; sibling isolation;
  config-entry reload, full Core restart persistence with pending shutdown
  flush, subentry-deletion storage pruning and diagnostics redaction. The
  instance was restored to its byte-identical 1.6.0 state and `1.9` config
  entry afterwards with zero integration errors, warnings or blocking calls.

The live Home Assistant 2026.12.4 run exercised the pre-hardening candidate
before the final malformed-discovery, Standard/Realtime TTS cancellation and
unload, and bounded CLDR tag-caching refinements, which were verified across
all three HA test baselines and independent code reviews. Synthetic audio was
used for STT; physical microphones, speakers and Assist satellites, and
custom fine-tuned models without discovery metadata, were not tested live.

### Version 1.7.0 validation

Automated validation completed on 2026-12-30 under Python 3.14.7 with Mistral
SDK 3.11.0. Ruff formatting and lint, strict mypy on the primary baseline,
dependency checks, English/French translation parity and offline HACS
validation passed.

| Home Assistant | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- |
| 2026.12.3 | 976 / 0 | 95.84% | 92.57% |
| 2026.10.4 | 933 / 43 | 93.77% | 90.39% |
| 2026.7.4 | 933 / 43 | 93.85% | 90.47% |

Older HA baselines skip the 43 AI Task evaluation tests because that API
requires HA 2026.11. Automated suites cover tri-state `context_bias` capability
discovery (`model_fields_set`), Batch multipart serialization and Realtime
post-`session.created` vocabulary resolution, priming cancellation/timeout and
iterator cleanup, Assist exposure/alias collection and NFKC deduplication,
local phrase/byte limits, automatic pause/recovery warnings and unload
cleanup, `coordinator.mark_connected()`, migration 1.10, diagnostics redaction,
and collapsed **Advanced options** forms with simultaneous error surfacing
across Account and all four entity types.

Live and UI verification covered:

- **Home Assistant 2026.12.4 (Global, backed up with SHA-256 rollback)**: all
  29 candidate runtime files matched by SHA-256, `ha core check` and full
  restart succeeded, migration `1.9 -> 1.10` materialized `custom_vocabulary`
  and `assist_vocabulary` on the STT subentry only while preserving all four
  subentries and byte-identical Assist pipelines, with zero integration
  warnings, errors, blocking calls or repair issues.
- **Live Mistral `/v1/models` and Batch `context_bias` A/B**: Global, EU and US
  model discovery confirmed `context_bias: true` on Voxtral 3 and 3.1 Batch and
  Realtime models and `context_bias: false` on Realtime `2602`/latest aliases.
  With synthetic French audio, Batch transcription without hints misheard the
  invented term `Kalyndor` as `Calendar`/`calendar`, whereas Batch with
  `context_bias` transcribed `Kalyndor` and `Zephira` accurately on Global
  (`voxtral-mini-transcribe-3-1` and `voxtral-small-transcribe-3-1`), EU and US
  (`voxtral-mini-transcribe-3-1`), with zero false substitutions on an ordinary
  command and HTTP 200 acceptance up to 256 phrases (8,397 UTF-8 bytes) and
  comma/accented phrases. The instance was restored to its byte-identical 1.6.0
  state afterwards.
- **Home Assistant 2026.11.1 UI checks (English and French, simulated provider
  responses)**: verified Account setup and all four entity forms (Conversation,
  AI Task, STT, TTS) collapsed by default, basic setup without opening
  **Advanced options**, collapsed preservation on rename, explicit clearing of
  custom phrases, instructions and Assist APIs across validation errors,
  visible error display and automatic expansion for single and simultaneous
  errors, `stt_vocabulary_paused` warnings and automatic recovery in Repairs,
  and diagnostics redaction.

Live Realtime 3.1 WebSocket `context_bias` sessions, live in-HA Assist STT
entity execution (rename/unexpose round trips), a full repeat of the
non-STT live smoke matrix from 1.6.0, and physical microphones, satellites and
speakers were not tested directly for this release.

### Version 1.6.0 validation

Automated validation completed on 2026-12-26 under Python 3.14.7 with Mistral
SDK 3.11.0. Ruff formatting and lint, strict mypy on the primary baseline,
dependency checks, English/French translation parity and offline HACS
validation passed.

| Home Assistant | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- |
| 2026.11.3 | 883 / 0 | 96.44% | 93.26% |
| 2026.10.4 | 840 / 43 | 94.07% | 90.72% |
| 2026.7.4 | 840 / 43 | 94.16% | 90.81% |

Older HA baselines skip the 43 AI Task evaluation tests because that API
requires HA 2026.11. Automated suites cover stateless Conversations web search
(standard and premium), plain-spoken hint scoping, connector tool-slot
reservation within the 128-tool cap, confirmation-status validation,
post-completion and truncated-stream rejection, unambiguous call identity and
fragmented-name assembly, recursive argument conflict detection, blank and
reasoning-only rejection, Chat Completions/Conversations history switching,
Global/EU/US round-trip preservation, migration 1.9, Realtime STT buffering and
720 ms delay, and Realtime TTS `is_ref_audio` voice acknowledgements.

After a native backup and SHA-256 rollback snapshot on Home Assistant 2026.12.3
(Global), all 28 installed runtime files matched the 1.6.0 candidate after a
full restart, preserving saved settings and Assist pipelines. Live in-HA checks
passed:

- Conversation web search (`mistral-5-nano`, `standard`): config flow rejected
  `safe_prompt=True` and `ministral-8b-2512`; live French search succeeded in
  4,266 ms with no source lines, raw URLs, markdown links or bracketed citation
  IDs in spoken text; stateless follow-up succeeded (2,031 ms); live read-only
  Assist `GetDateTime` tool round trip succeeded (2,734 ms).
- Conversation (Chat Completions): fresh turn, follow-ups after one and two
  local intents, read-only Assist tool round trip, structured AI Task data,
  native evaluation (`noul`, `choice`, `score`) and PNG/PDF evaluation media.
- Speech: Batch Mini/Small STT, Realtime STT on `voxtral-mini-transcribe-realtime-3-0`
  and `3-1` with cancellation and recovery, Standard and Realtime TTS with the
  saved voice (including early download close/recovery and native Assist
  streaming with first audio at 2.16 s before intent completion at 6.72 s), and
  Realtime TTS with `Marie - Neutral` WAV on `3-1` (16 kHz mono 16-bit
  ESPHome-style conversion) and `3-0`.
- Image generation: text-only and reference image generation with HA media
  retrieval.

Temporary entities, pipelines and media were removed, saved configuration and
pipelines matched their pre-test snapshots, and observed HA logs contained zero
integration warnings, errors or blocking-call lines. Independent ESPHome
satellite confirmation was reported on issues #126 (1.6.0b1 post-VAD latency
~0.20 s) and #129 (1.6.0b2 Realtime TTS playback); physical satellites,
microphones and speakers were not tested directly on this host, and US audio
requests were not tested.

### Version 1.6.0b2 validation

Local suites passed 826 tests on HA 2026.11.3 (96.03% total coverage, 92.39%
branch coverage) and 783 tests on each of HA 2026.10.4 (88.90% branch coverage)
and HA 2026.7.4 (89.01% branch coverage), with 43 evaluation skips on each
older version. Ruff formatting/lint, strict mypy on the primary baseline,
dependency checks and offline HACS validation passed.

In isolated live checks from the HA 2026.12.3 host using Python 3.14, SDK
3.11.0 and the patched transport on Global, Realtime TTS succeeded across all
three voice-acknowledgement shapes: `ref_audio` (`Marie - Neutral` WAV on
`voxtral-mini-tts-3-1` and `3-0`, and the saved preset MP3 on `3-1`),
UUID-to-slug `alias` MP3, and `exact` slug MP3, while an unknown voice ID
failed closed with WebSocket close code 1008. Realtime STT confirmed the 720 ms
streaming delay and transcribed synthetic French audio on
`voxtral-mini-transcribe-realtime-3-1`, `3-0`, `3`, `2602`,
`voxtral-mini-realtime-2602` and `voxtral-mini-realtime-latest`. Captured
integration debug logs excluded API keys, voice IDs, spoken text, transcripts
and provider close reasons.

After a native backup and verified rollback snapshot on HA 2026.12.3, all 27
runtime files matched the candidate after a full restart. Live in-HA checks
passed Realtime TTS with `Marie - Neutral` and ESPHome-style 16 kHz mono
16-bit WAV conversion on `voxtral-mini-tts-3-1`, `Marie - Neutral` WAV on
`voxtral-mini-tts-3-0`, Standard and Realtime TTS with the saved preset voice
including early download closure/recovery and native Assist streaming (first
audio at 1.83 s before intent completion at 4.74 s), Realtime STT on
`voxtral-mini-transcribe-realtime-3-0` and `3-1` including cancellation and
recovery, Mini and Small Batch STT, Conversation with local-intent follow-ups
and a read-only tool, structured AI Task data, evaluation with PNG and PDF
attachments, and image generation with and without a reference. Temporary
entities and pipelines were removed, saved settings and pipelines matched their
pre-test snapshots, and observed HA logs contained zero integration warnings,
errors or blocking-call lines. The instance was restored to 1.6.0b1 with
byte-identical files and settings. Physical satellites, microphones and
speakers were not tested.

### Version 1.6.0b1 validation

Local suites passed 810 tests on HA 2026.11.3 and 767 on each of HA 2026.10.4
and 2026.7.4, with 43 evaluation skips on each older version. Branch coverage
ranged from 88.56% to 92.16%.

On a backed-up HA 2026.12.3 instance, eight synthetic French commands went
through Assist using Voxtral Mini Transcribe Realtime 3.1 on Global. The median
time from `stt-vad-end` to `stt-end` fell from 1,232 ms to 197 ms. All eight
normalized transcripts matched the expected words in both runs. The baseline
was 1.4.0 with the same Realtime transport as 1.5.0. This measures the STT
stage only. Physical satellites, microphones and speakers were not tested.

In a separate comparison using 20 synthetic French phrases with simulated
noise and reverberation, the 720 ms setting produced 17 word edits across
122 reference words, compared with 23 at the provider default. Median time
from the last audio frame to the final result increased from 179 to 195 ms.
This small sample used a single synthetic voice.

Live checks also passed Mini and Small Batch transcription, Realtime
cancellation and recovery, Standard and Realtime TTS retrieval and decoding
with a saved voice, Assist streaming, local-intent follow-ups, a read-only
tool, structured data, evaluation and image generation with and without a
reference. A separate Files API check confirmed download and deletion.
Temporary entities and pipelines were removed. The saved settings and
pipelines matched their original snapshots.

### Version 1.5.0 validation

Local suites passed 796 tests on HA 2026.11.3 and 753 on each of HA 2026.10.4
and 2026.7.4, with 43 evaluation skips on each older version. Branch coverage
ranged from 88.38% to 92.04%.

On a backed-up HA 2026.12.3 instance, new speech entities saved Voxtral 3.1
when the model was omitted. Global and EU checks passed Mini and Small Batch
transcription, Realtime transcription with cancellation and recovery, and
Standard and Realtime synthesis with an existing voice. Audio was retrieved
and decoded without physical playback. The US catalog listed all four models.
US audio requests were not tested. German Assist pipelines on EU passed
with `de` in Batch and Realtime and `de-DE` in Realtime. Diagnostics showed
the selected region and a redacted key on both Global and EU.

Global checks also covered Assist streaming, local-intent follow-ups, a
read-only tool, structured data, evaluation and image generation with
and without a reference. A separate Files API check confirmed download
and deletion. Temporary entities and pipelines were removed. The saved
settings and pipelines matched their original snapshots.

### Version 1.5.0b1 validation

The regional inference prerelease passed 785 tests on HA 2026.11.3 and
742 tests on each of HA 2026.10.4 and 2026.7.4. The older versions skipped
43 evaluation tests. Branch coverage ranged from 88.38% to 92.04%.
Mocked transports exercised the real SDK's server selection for Global, EU
and US, including both Realtime audio endpoints. The release notes record
live checks and regional limitations.

### Version 1.4.0 validation

Local tests passed on Python 3.14.7 with SDK 3.11.0. HA 2026.11.3 passed
768 tests with 91.82% branch coverage. HA 2026.10.4 and 2026.7.4 each
passed 725 tests with 88.12% and 88.23% branch coverage respectively.
Both older baselines skipped 43 evaluation tests that require HA 2026.11.

On 2026-12-17, local HA 2026.11.3 fixtures and SDK 3.11.0 processed real
Mistral responses relayed through SSH. With low reasoning and temperature 1,
both models passed French chat, a synthetic read-only tool round trip, a
follow-up, structured data, evaluation, PNG color recognition and extraction
of a numeric code from a PDF. Both missed the color of an image inside a PDF.
Version 1.3.0 with Small 4 also missed the embedded color and passed the
standalone PNG and PDF text checks. The relay buffered the event stream,
so these checks do not measure live streaming latency.

A native backup and verified rollback files preceded installation on
HA 2026.12.2. After a configuration check and a full restart, all 27 runtime
files matched the candidate and saved settings were unchanged. A synthetic
Files API check confirmed retrieval, deletion and failed retrieval after
deletion. See the release PR for the remaining live checks.

### Version 1.3.0 validation

On 2026-12-12, the candidate passed Ruff formatting and lint, strict mypy on
the primary baseline, dependency checks, English/French translation parity
and offline HACS validation with Python 3.14.7 and Mistral SDK 3.11.0.
The extra 2026.12.2 run used the matching Core fixtures.

| Home Assistant | HTTPX2 | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.12.2 | 2.14.0 | 744 / 0 | 95.62% | 91.76% |
| 2026.11.3 | 2.14.0 | 744 / 0 | 95.62% | 91.76% |
| 2026.10.4 | 2.16.0 | 701 / 43 | 92.38% | 88.04% |
| 2026.7.4 | 2.16.0 | 701 / 43 | 92.49% | 88.15% |

The older baselines skip the AI Task evaluation API introduced in 2026.11.
The Home Assistant repairs manager test covers opening a warning before
the announced date, confirming a compatible replacement and clearing the
issue without changing other settings. Separate tests cover simultaneous
speech and image warnings and stale repairs.

A separate read-only model discovery check and local SDK replay confirmed
that only `voxtral-mini-latest` carried a deprecation date among the three
IDs in #119 for the account checked. The public model list also included
`mistral-medium-latest` among deprecated models. Repairs follow the API.

On 2026-12-13, a native backup and verified rollback files preceded
installation on Home Assistant 2026.12.2. After a full restart, all 27
installed files matched the Git archive. A temporary Batch STT entity
using `voxtral-mini-latest` produced the expected repair. The form rejected
a chat model and accepted the suggested replacement. The warning cleared
and the language and transcription mode stayed unchanged.

The following real-provider checks passed:

- Fresh Conversation, follow-ups after one and two local intents, a read-only
  date/time tool request, structured AI Task and all three evaluation question
  types, including PNG and PDF inputs.
- Batch and Realtime STT in all three language modes, plus Realtime
  cancellation and recovery.
- Standard and Realtime TTS using the saved voice, audio retrieval and decoding,
  early download closure and recovery, and native Assist streaming.
- Text-only and reference-image generation and HA media retrieval. A separate
  synthetic Files API probe verified download, deletion and failed retrieval
  after deletion. URL-only downloads have no provider deletion mechanism.
- Three separate conversations reported 0, 5,248 and 5,248 cached input tokens
  out of 5,343 per request. Reuse depends on the provider and the request.

Temporary entities, pipelines and generated test images were removed.
The saved account settings and pipelines matched the pre-test snapshots.
A final configuration check and restart cleared test logging. All files still
matched, and the observed integration logs contained no warnings, errors or
blocking-call reports.
Physical microphones, speakers and satellites were not tested.

### Version 1.2.0 validation

On 2026-11-18, the combined candidate included prompt caching, STT language
selection and account API-key reconfiguration. Python 3.14.7 and SDK 3.7.0
passed formatting, lint, strict typing, dependency checks and offline HACS
validation. All five complete pinned suites were rerun:

| Home Assistant | HTTPX2 | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.11.1 | 2.14.0 | 732 / 0 | 95.55% | 91.55% |
| 2026.10.4 | 2.14.0 | 689 / 43 | 92.21% | 87.68% |
| 2026.7.4 | 2.14.0 | 689 / 43 | 92.33% | 87.79% |
| 2026.10.4 | 2.16.0 | 689 / 43 | 92.21% | 87.68% |
| 2026.7.4 | 2.16.0 | 689 / 43 | 92.33% | 87.79% |

The older baselines skip evaluation tests because that API requires HA
2026.11. Reconfiguration tests cover failed validation, blank keys, duplicate
keys including concurrent configuration, preservation of entity/subentry IDs,
replacement-client cleanup and exactly one reload after a changed key.

A fresh native backup and verified rollback files preceded installation on
HA 2026.11.2. All 27 installed runtime files matched the candidate after a full
restart. With the subscribed account, the formerly blocked audio endpoints
accepted requests. The following real-provider checks passed:

| Live check | Result |
| --- | --- |
| Account Reconfigure form, empty password, blank-key rejection and saved-key revalidation | Passed |
| Batch STT: pipeline language, fixed French overriding an English pipeline and automatic detection | Passed |
| Realtime STT: the same three language choices | Passed |
| Realtime STT cancellation and subsequent successful transcription | Passed |
| Fresh Conversation and follow-ups after one/two local intents | Passed |
| Read-only Assist tool round trip and structured AI Task | Passed |
| AI Task evaluation: all three question types, PNG and PDF inputs | Passed |
| Stable prompt-cache routing, cached-token parsing and native usage traces | Passed |
| Standard TTS with normalization and Realtime TTS using the saved voice | Passed |
| Audio retrieval/decoding, early Realtime download close and subsequent recovery | Passed |
| Native Assist text/audio streaming with a temporary pipeline | Passed |
| Image generation, reference image, HA media retrieval and temporary-media cleanup | Passed |
| Private synthetic Files API upload, integration download, deletion and failed retrieval after deletion | Passed with the pinned SDK in a separate test process |

In one native Assist request, the first audio bytes arrived after 1.70 seconds,
before text generation completed at 3.56 seconds. The audio transfer completed
after 16.64 seconds and decoded successfully. These are measurements from one
synthetic request, not a general latency claim or physical playback validation.

Temporary entities, pipelines and synthetic image files were removed. A final
configuration check and full restart cleared temporary debug logging. Saved
account settings and pipelines matched their original snapshots, installed
files still matched the candidate, and final observed integration logs had no
warning/error or blocking-call lines. Physical microphones, satellites and
speakers were not tested. Public HACS/Hassfest CI remains required on the final
commit before publication.

### Version 1.2.0b1 combined validation

On 2026-11-13, prompt caching and STT language selection were tested together
with Python 3.14.7 and SDK 3.7.0. The primary HA baseline and its official
fixtures were updated to 2026.11.1; mypy, Ruff and Mutagen were updated to
2.4.1, 0.17.5 and 1.48.1 respectively. Formatting, linting, strict typing,
dependency checks and offline HACS validation passed.

| Home Assistant | HTTPX2 | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.11.1 | 2.14.0 | 720 / 0 | 95.43% | 91.45% |
| 2026.10.4 | 2.14.0 | 677 / 43 | 92.07% | 87.53% |
| 2026.7.4 | 2.14.0 | 677 / 43 | 92.19% | 87.65% |
| 2026.10.4 | 2.16.0 | 677 / 43 | 92.07% | 87.53% |
| 2026.7.4 | 2.16.0 | 677 / 43 | 92.19% | 87.65% |

The older baselines skip evaluation tests because they require HA 2026.11.
HTTPX2 2.14.0 remains the HA 2026.11 core constraint; 2.16.0 is validated on the
older baselines. The supported HA minimum and SDK runtime pin are unchanged.

Initial Conversation probes used a model unavailable to the test credentials.
Its HTTP 429 response reported an effective request limit of zero; those
failures did not establish exhausted credit or an account-wide rate limit.

After verified backups, the combined candidate was installed and fully
restarted on HA 2026.11.1. Corrected tests used the permitted
`ministral-14b-2512` model and respected its verified two-request-per-minute
allowance. Fresh conversations, a read-only Assist date/time tool round trip
and structured AI Task output passed. Three spaced conversations and a second
pair two seconds apart all succeeded. The fresh conversation requesting the
read-only tool reported 4,608 cached input tokens out of 4,751 total input
tokens, confirming prefix reuse across conversations with exposed tools. The
other six observed stream-usage records reported zero cached tokens. Cache
hits remain provider-controlled; no general latency gain is claimed.

Batch and Realtime STT still failed. Direct authenticated Realtime handshakes
outside HA also returned HTTP 429 for both the `-3` and `-3-0` model IDs. Direct
TTS requests with an existing configured voice returned HTTP 429 with an
effective request limit of zero for both aliases. The audio refusal remains
unexplained; successful language selection and the remaining audio release
checks are unverified.

On 2026-11-15, fresh direct checks from the same HA host still returned HTTP
429 for Realtime transcription and TTS. The TTS response again reported an
effective request limit of zero. The account's displayed limits do not explain
these refusals; exhausted credit is not established.

All temporary entities and debug logging were removed. The candidate engine
matched the validated source, every other runtime file was preserved, and
configuration and Assist pipelines matched their pre-test snapshots. The
integration remained loaded with no warning/error or blocking-call lines in
the final observed integration logs. The candidate remains installed with
version 1.1.0 in that live validation record. The owner authorized an experimental
1.2.0b1 prerelease for independent testing while audio access remains blocked.
Public HACS/Hassfest CI is required before publishing the prerelease. The
remaining real-instance smoke checks are required before stable 1.2.0.

### Unreleased transcription language option

Validated on 2026-11-12 under Python 3.14.7 with Mistral SDK 3.7.0 in an isolated
checkout containing only the language feature. Formatting, lint, strict typing,
dependency checks, translation parity and offline HACS validation passed.

| Home Assistant | HTTPX2 | Tests passed / skipped | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.11.0 | 2.14.0 | 699 / 0 | 95.35% | 91.27% |
| 2026.10.4 | 2.14.0 | 656 / 43 | 91.97% | 87.32% |
| 2026.7.4 | 2.14.0 | 656 / 43 | 92.08% | 87.44% |
| 2026.10.4 | 2.16.0 | 656 / 43 | 91.97% | 87.32% |
| 2026.7.4 | 2.16.0 | 656 / 43 | 92.08% | 87.44% |

The older HA baselines skip evaluation tests because that API requires HA
2026.11. Tests cover language selection on both transports, locale normalization,
automatic detection, legacy behavior, invalid settings, migration preservation
and Realtime acknowledgement failures before audio upload.

After verified backups and configuration checks, the candidate was installed
and fully restarted on a real HA 2026.11.1 instance. All 27 runtime files matched
the candidate. Migration 1.7 preserved existing settings, subentry IDs and Assist
pipelines, with existing STT entities retaining the legacy language setting.
Live synthetic Batch and Realtime STT requests returned provider HTTP 429 rate
limits; successful live language selection is not claimed. Temporary STT
entities were removed and the original configuration was verified. No unexpected
integration warning/error or blocking-call lines were observed beyond these
rate-limit warnings. Physical microphone and satellite behavior was not tested.
The integration version remains 1.1.0; this candidate is not a new release.
Public HACS/Hassfest CI remains required before publication.

### Unreleased prompt caching

On 2026-11-12, the isolated caching change passed the complete local gate on
Python 3.14.7 with SDK 3.7.0: formatting, linting, strict typing, dependency
checks, tests, coverage and offline HACS validation. All 666 tests passed on
HA 2026.11.0; 623 passed in each of the four older HA/HTTPX2 environments, with
43 evaluation tests skipped because they require HA 2026.11. Branch coverage
was 87.23-91.24%. Mocked HTTP requests exercised the real SDK's cache-key
serialization and cached-token parsing, including usage-only events.

A backed-up HA 2026.11.1 instance loaded the candidate engine after a full
restart, preserving configuration, pipelines and every other runtime file.
Live Mistral requests returned HTTP 429 despite bounded retries and a smaller
probe without tools; the restored original engine also received HTTP 429.
Cache hits, live tool execution, structured AI Task and
latency/cost savings could not be verified. The previous production engine was
restored and the temporary entity and debug logging were removed. This is not
a complete feature-release smoke test; public HACS/Hassfest CI remains required.

### Version 1.0.2

Packaging only: Python files and dependency pins are unchanged from 1.0.1.
ZIP layout is verified; runtime tests and live smoke checks were not repeated.

### Version 1.0.1

The voice UUID/slug acknowledgement regression is covered by public HA TTS
tests, strict rejection of unrelated voices, lookup failures, cancellation and
the real SDK over local TLS with HA's blocking detector enabled.

All 602 tests passed in each of the five pinned HA/HTTPX2 environments, with
94.72â€“94.84% total coverage and 90.08â€“90.20% branch coverage. Formatting, linting,
strict typing, dependency checks and offline HACS validation passed.

After backup, configuration validation and a full restart on HA 2026.11.0,
all 25 installed runtime files matched the candidate. The existing voice UUID,
entity settings and Assist pipeline were preserved. Standalone and Assist audio
returned HTTP 200 and decoded successfully. The owner confirmed playback in the
browser and mobile app. Synthetic Assist audio arrived before text completion.

### Version 1.0.0

Automated validation completed on 2026-11-06 under Python 3.14.7 with Mistral
SDK 3.7.0. Ruff formatting/lint, strict mypy on the primary baseline, dependency
checks, translation parity and offline HACS validation passed.

| Home Assistant | HTTPX2 | Tests passed | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.11.0 | 2.14.0 | 580 | 94.69% | 90.00% |
| 2026.10.4 | 2.14.0 | 580 | 94.69% | 90.00% |
| 2026.7.4 | 2.14.0 | 580 | 94.82% | 90.13% |
| 2026.10.4 | 2.16.0 | 580 | 94.69% | 90.00% |
| 2026.7.4 | 2.16.0 | 580 | 94.82% | 90.13% |

Automated checks use synthetic audio, mocked provider events and a local TLS
server. They cover incremental delivery, WAV conversion for satellite formats,
TCP termination after the final speech event, and heartbeat handling with a slow
audio consumer. Truncated streams without a final event still fail closed.

A real HA 2026.11.0 instance was backed up, configuration-checked and fully
restarted with the candidate. Migration 1.6 preserved saved models, voices,
normalization settings, subentry IDs and pipelines. All 25 installed runtime
files matched the validated candidate.

| Live check | Result |
| --- | --- |
| Conversation and follow-ups after one/two local intents | Passed |
| Read-only Assist tool round trip and structured AI Task | Passed |
| Synthetic batch STT and Realtime STT cancellation/recovery | Passed |
| Standard TTS generation and retrieval without playback | Passed |
| Realtime TTS through a native Assist pipeline and standalone retrieval | Passed |
| Complete realtime audio decoded with FFmpeg | Passed |
| Provider TTS incremental input, cancellation and recovery | Passed |
| Image generation and reference-image retrieval | Not revalidated: account HTTP 429 rate limit |

In the final synthetic Assist check, the first audio bytes arrived 4.95 seconds
after the request, before intent processing finished at 8.45 seconds. Complete
audio retrieval took 38.20 seconds. These are API-stream measurements from one
request, not physical playback latency or a general performance guarantee.

Temporary entities and pipelines were removed. The final candidate's observed
integration logs contained no warning/error or blocking-call lines. Physical
microphone, satellite and speaker behavior was not tested.

Live image requests, including direct SDK checks, hit the Mistral account's
HTTP 429 rate limit. No successful image/reference round trip is claimed for
1.0.0; the last successful live image validation remains recorded under 0.6.0.

### Version 0.6.0

Validation for 0.6.0, including SDK 3 and image URL support, was performed on
2026-11-05 under Python 3.14:

| Home Assistant | HTTPX2 | Tests passed | Total coverage | Branch coverage |
| --- | --- | --- | --- | --- |
| 2026.11.0 | 2.14.0 | 502 | 94.45% | 89.43% |
| 2026.10.4 | 2.14.0 | 502 | 94.45% | 89.43% |
| 2026.7.4 | 2.14.0 | 502 | 94.59% | 89.57% |
| 2026.10.4 | 2.16.0 | 502 | 94.45% | 89.43% |
| 2026.7.4 | 2.16.0 | 502 | 94.59% | 89.57% |

Ruff, strict mypy on the primary baseline, dependency checks, English/French
translation parity and offline HACS validation passed. Public CI remains
required for publication.

A real HA 2026.11.0 instance was backed up, checked and fully restarted with
the validated candidate. The running SDK was 3.7.0. Migration preserved original
model choices, voice/audio settings and pipelines.

| Live check | Result |
| --- | --- |
| Fresh Conversation and follow-ups after one/two local intents | Passed |
| Read-only Assist tool round trip | Passed |
| Structured AI Task | Passed |
| Synthetic batch STT | Passed |
| Realtime 3 transcription, cancellation and recovery | Passed |
| TTS generation and audio retrieval without playback | Passed |
| Large 4 image generation, reference image and HA retrieval | Passed |
| Files API download/deletion with a private synthetic PNG | Passed |
| Files API deletion of URL-only images | Unavailable: no file ID |

Temporary entities and the Realtime pipeline were removed. Installed runtime
files matched the candidate. No Mistral warning/error or blocking-call lines
appeared in the observed logs. Physical microphone and speaker behavior was
not tested.

Live image requests returned signed URLs, also observed with SDK 2.10.1 and
direct HTTP. After installing the fix and restarting HA, text-only and reference
requests both produced valid native HA media. The original Files API path was
independently verified with an owned private synthetic PNG: download, deletion
and failed retrieval after deletion all passed. URL-only images provide no file
ID for deletion. Original configuration and pipelines were preserved, temporary
entities removed, and installed files verified against the candidate.
An additional image/reference check was rate-limited by the provider (HTTP 429);
the earlier successful reference test used identical runtime code.

## Publication gate

The release workflow attaches `mistral_conversation.zip`, built from the tagged
integration files, when a release is published. CI checks archive integrity.
Existing assets are not overwritten, preserving their download counts.

Before a feature or SDK release:

Use models and endpoints available to the test credentials and respect their
actual per-model request limits. An HTTP 429 alone does not identify which
limit was reached or establish that the account has no credit.

1. Pass the complete local checks and public HACS/Hassfest CI.
2. Back up a real instance, verify installed files, validate configuration and
   perform a full restart.
3. Verify Conversation, local-intent follow-ups, a read-only tool round trip,
   structured AI Task, evaluation on HA 2026.11+, batch STT, Realtime
   cancellation/recovery and TTS retrieval.
4. For image generation, verify a text request, a reference image and HA media
   retrieval. For Files API results, confirm provider deletion and failed
   retrieval after deletion. For URL-only results, verify the approved storage
   download and record the absence of provider deletion support.
5. Confirm preserved configuration, removed test entities and clean observed
   integration logs. Record untested paths and limitations.

Patch-only dependency maintenance may rely on the complete automated gate
without repeating live smoke tests, with that boundary stated in the release
notes. Publishing a release or tag requires explicit owner authorization.
