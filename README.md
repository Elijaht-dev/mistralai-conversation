# Mistral AI Conversation for Home Assistant

[![Validate](https://github.com/Elijaht-dev/mistralai-conversation/actions/workflows/validate.yml/badge.svg)](https://github.com/Elijaht-dev/mistralai-conversation/actions/workflows/validate.yml)
[![Home Assistant 2026.7.4+](https://img.shields.io/badge/Home%20Assistant-2026.7.4%2B-41BDF5.svg)](https://www.home-assistant.io/)
[![Mistral SDK 3.12.0](https://img.shields.io/badge/mistralai-3.12.0-FA520F.svg)](https://pypi.org/project/mistralai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open your Home Assistant instance and add this repository to HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Elijaht-dev&repository=mistralai-conversation&category=integration)

A custom Home Assistant integration for Mistral AI using the official Python
SDK. It provides Conversation, AI Task, speech-to-text and text-to-speech
entities, with English and French configuration interfaces.

This is an independent project, not developed, reviewed or endorsed by Home
Assistant or Mistral AI. [CHANGELOG.md](CHANGELOG.md) lists released and
unreleased changes.

## Requirements

- Home Assistant 2026.7.4 or newer.
- A Mistral AI API key with credit and access to the selected models/endpoints.
- An available preset or saved voice for text-to-speech.
- FFmpeg through Home Assistant for speech loudness normalization.

The integration installs its pinned Mistral SDK dependencies automatically.
Current versions and compatibility details are in [QUALITY.md](QUALITY.md).

## Installation

### HACS

Use the HACS button above to add this repository, or add
[the repository](https://github.com/Elijaht-dev/mistralai-conversation) manually as
a custom **Integration** repository. Download **Mistral AI Conversation** in HACS
and restart Home Assistant.

HACS/Marketplace releases configured with `zip_release` install the attached
`mistral_conversation.zip`. GitHub counts downloads of this file, including
updates and redownloads; this is not a count of unique users.

Prereleases are experimental and require an explicit version selection in HACS.
Back up Home Assistant first, select the prerelease when downloading or
redownloading this integration, then restart Home Assistant. Review the release
notes for checks that still need independent testing.

### Manual installation

1. Copy `custom_components/mistral_conversation` into your Home Assistant
   `config/custom_components` directory.
2. Confirm that `config/custom_components/mistral_conversation/manifest.json`
   exists.
3. Restart Home Assistant.

## Configuration

1. Create an API key in the [Mistral AI console](https://console.mistral.ai/api-keys/).
2. Open **Settings → Devices & services → Add integration** and select
   **Mistral AI Conversation**.
3. Enter the key. The account creates Conversation, AI Task and STT entities.
4. Reconfigure these entities or add more from the integration page.
5. Add a TTS entity and explicitly select a preset or saved voice.
6. Select the desired entities in **Settings → Voice assistants**.

Each entity has its own settings. Less common controls live under a collapsed
**Advanced options** section on all four entity forms so everyday setup stays
simple. Existing configurations and defaults are preserved when saving with
**Advanced options** collapsed, and the section reopens automatically if a
hidden setting causes a validation error. Upgrades preserve existing model
selections, voices, audio options and pipelines.

### API key and processing region

During setup, expand **Advanced options → Processing region** to choose where
Mistral runs supported inference requests. **Global** is the default for new
and existing accounts and has no location commitment. **European Union** and
**United States** cost **1.1× the standard inference price (+10%)**.

To change the region or API key later, open **Settings → Devices & services →
Mistral AI Conversation** and select **⋮ → Reconfigure** on the account.
Leave the key blank to keep it. Home Assistant checks the key against the
selected endpoint before saving. A failed check leaves the account unchanged.

The choice applies to every entity on the account, including Realtime speech.
The integration never retries a regional failure on Global. Check model and
voice availability when changing accounts or regions. Image generation and web
search are available only on Global. Switching back restores the saved settings.

The region controls inference. It does not determine where Mistral stores
account or billing data or how long it retains content. See
[Mistral's regional inference documentation](https://docs.mistral.ai/inference/regional-inference)
for pricing, availability and scope.

### Models

Model menus offer a curated list and accept custom or fine-tuned IDs. Saved
values remain visible even when absent from the list. Discovery supplies
capability checks, aliases and model-retirement repairs.

| New entity or setting | Default model |
| --- | --- |
| Conversation | `mistral-5-nano` |
| AI Task data | `mistral-5-nano` |
| AI Task image tool | `mistral-large-4` |
| STT | `voxtral-mini-transcribe-realtime-3-1` |
| TTS | `voxtral-mini-tts-3-1` |

Conversation and AI Task data offer [Mistral 5 Nano and Flash](https://mistral.ai/news/mistral-5/)
in public preview, Small 4, Large 4 and Ministral 3 in 3B, 8B and 14B sizes.
The image-tool menu offers Large 4 and Small 4.

New speech entities use [Voxtral 3.1](https://legal.mistral.ai/ai-governance/models/voxtral-3/).
Choose Mini Transcribe Realtime for live transcription, Mini or Small Transcribe
for Batch, and Mini TTS for speech synthesis. Version 3.0 remains selectable.
Existing entities keep their models, voices and audio settings.

New Conversation and AI Task data entities use Nano with **Low** reasoning
and temperature **1**. When switching an existing entity to Nano or Flash,
set temperature to **1** and choose **Automatic**, **Low**, **High** or
**Maximum** reasoning. Both models reject **Disabled**. Existing entities
keep their settings. To return to the previous defaults, select
`mistral-small-latest`, **Disabled** and temperature **0.2**.

Known incompatible capabilities are rejected locally. Unknown custom models
remain configurable; Mistral determines whether their requests are supported.

### Model deprecation repairs

Open **Settings > System > Repairs** to see which model and entity are affected.
Home Assistant opens a repair as soon as the Mistral API returns a deprecation
date for a configured model, even if that date is in the future. The model
can still work. Check [Mistral's model list](https://docs.mistral.ai/models)
for retirement dates. The public list and the API can differ.
The repair suggests a compatible replacement when Mistral supplies one. You
can also enter a custom ID. Only the selected setting changes when you submit.

For older configurations, check both speech-to-text and the AI Task image
tool. For example, `voxtral-mini-latest` can move to
`voxtral-mini-transcribe-3` (also listed as `voxtral-mini-transcribe-3-0`)
for Batch transcription, and
`mistral-medium-latest` can move to `mistral-large-4` for the image tool.
Check model access and pricing before switching. The AI Task data model
and Conversation model can stay on `mistral-small-latest`.

### Conversation

| Option | Location | Purpose |
| --- | --- | --- |
| Instructions | Main form | Templated system instructions |
| Home Assistant APIs | Main form | Tools exposed to the model; clear for chat-only use |
| Web search | Main form | Disabled by default; allow Mistral web search on Global (Standard or Premium) |
| Maximum response tokens | Advanced options | Output limit |
| Temperature | Advanced options | Variation control from 0 to 1 |
| Reasoning | Advanced options | Automatic, Disabled, a supported effort level, or a fixed model state |
| Mistral safety prompt | Advanced options | Enable Mistral's provider-side safety prompt |

The built-in Assist API is enabled by default. Home Assistant controls which
entities are exposed and validates tool execution.

Reasoning controls depend on the selected model. Fixed states appear during
reconfiguration. Model changes save in one submission; reopen the form to see
the updated controls. Unsupported saved efforts must be corrected before use;
custom SDK efforts remain editable where supported.

With **Prefer handling commands locally** enabled, locally handled commands
and spoken replies remain available for later conversation turns.

#### Prompt caching

Conversation entities automatically send a stable Mistral prompt-cache key for
each account, entity and configured model. This helps Mistral reuse matching
system instructions and tool definitions across separate conversations as well
as follow-up turns. No setting is needed.

Every request still includes Home Assistant's complete prompt, tools and relevant
history. The integration does not cache entity data or answers locally. Changes
to instructions, exposed tools or other content near the start of the prompt
can reduce reuse; templates that change on every request can do the same.

To check reuse, inspect the `stats` entries in Home Assistant conversation
traces. `cached_input_tokens` reports the provider's cached input count;
`input_tokens` still includes all input tokens and `output_tokens` reports the
generated tokens. A zero means Mistral reported no cached tokens. A missing
field means no valid cache count was reported, rather than a confirmed miss.
Only numeric counts are added to these traces.
The same counts appear in integration debug logs as `Mistral token usage`;
use the logging configuration under [Troubleshooting](#troubleshooting) to
enable them.
See [Mistral's prompt-caching documentation](https://docs.mistral.ai/inference/conversations/advanced/prompt-caching)
for provider behavior and billing.

#### Web search

Conversation entities can optionally allow Mistral to search the web on
**Global** accounts. Web search is **Disabled** by default. Choose
**Standard** (`web_search`, **$30 / 1,000 searches**) or **Premium**
(`web_search_premium`, **$50 / 1,000 searches**); search calls are billed
separately from model tokens.

When enabled, Conversation uses Mistral's Conversations API with `store=False`
alongside your exposed Home Assistant Assist tools and attachments. Non-text
citation metadata is omitted from spoken Assist replies, plain-spoken guidance
is appended to web-search requests to avoid unrequested source lines, raw URLs,
and citation IDs unless sources are asked for, and traces record numeric
`connector_tokens` and `web_search_calls` when reported by Mistral. The
web-search connector uses one of the 128 declared tool slots.

Web search requires **Mistral safety prompt** to be disabled and is not
supported by Ministral 3 models. Explicit prompt-cache keys are unavailable on
the Conversations API; leaving Web search disabled keeps Chat Completions and
prompt caching unchanged. On EU and US regional endpoints, the setting is hidden
and inactive while preserving your saved choice if you switch back to Global.

### AI Task

AI Task shows the name, data model and (on Global) image-tool model up front,
with response tokens, temperature, reasoning and Mistral safety prompt under
**Advanced options**. It supports plain text and structured data using native
JSON-schema output. Compatible models also accept image and PDF attachments.
For visual details such as color, send the original image directly. Nano and
Flash read text in a test PDF but missed the color of an embedded image.

#### Evaluate questions

On Home Assistant 2026.11 or newer, the existing AI Task entity also supports
`ai_task.evaluate`. It uses the configured data model and its settings. Supply
`state` as text or structured data, add media through the action's
`attachments` field, or provide both. Compatible models can evaluate camera
snapshots, other supported images, and PDFs.

```yaml
action: ai_task.evaluate
data:
  entity_id: ai_task.mistral_ai_task
  task_name: Check room comfort
  state:
    temperature_c: 27
  questions:
    warm:
      type: noul
      instructions: Is the room warmer than 25 degrees Celsius?
    comfort:
      type: choice
      instructions: Which temperature range fits?
      criteria:
        comfortable: At most 25 degrees Celsius
        warm: Above 25 degrees Celsius
    warmth:
      type: score
      instructions: Rate the room temperature using these levels.
      criteria:
        - Below 20 degrees Celsius
        - 20 to 25 degrees Celsius
        - Above 25 degrees Celsius
response_variable: evaluation
```

Read `evaluation.answers.warm.noul` for the probability of yes,
`evaluation.answers.comfort.choice` for the most likely criterion, and
`evaluation.answers.warmth.score` for the expected level index starting at
zero. Choice and score answers also include `probabilities`. These values are
model estimates. Omit `entity_id` to use Home Assistant's preferred evaluation
entity.

#### Generate an image

On Global, the same entity provides `ai_task.generate_image`. Its independent image-tool
model interprets instructions and reference images; Mistral manages the
underlying image generator.

```yaml
action: ai_task.generate_image
data:
  entity_id: ai_task.mistral_ai_task
  task_name: landscape
  instructions: "Generate an illustration of a mountain lake at sunrise."
response_variable: generated_image
```

Home Assistant needs a media directory to store generated images. The action
returns its standard media result, including `media_source_id` and a signed
`url`. Image references provide visual context; exact image editing is not
guaranteed. PDF references are not supported for image generation.

A response without an image is an error and is not automatically retried.
The action accepts Mistral file IDs and signed storage URLs returned by the image
tool. File IDs take priority when both are present.

### Speech-to-text

STT accepts mono, 16-bit, 16 kHz PCM from Assist. The main form shows the name
and transcription model; transcription mode, language and optional vocabulary
live under **Advanced options**.

| Transcription mode | Behavior |
| --- | --- |
| Automatic | Use discovered capabilities, then documented model IDs; unknown IDs use Batch |
| Batch | Buffer one recording, add a WAV header and send it to the file endpoint |
| Realtime | Send audio during capture through the WebSocket endpoint |

Mini and Small Transcribe 3.0 and 3.1 use the file transcription endpoint.
This Batch mode processes one Assist recording per request.

Each STT entity has a **Transcription language** setting for both modes under
**Advanced options**. New entities **Follow Assist pipeline** by default. Choose
**Automatic detection** to let Voxtral detect the spoken language, or select a
fixed language to override the pipeline language. Supported Assist languages
adapt automatically to the selected model: provider discovery metadata takes
precedence during the 12-hour model refresh, followed by documented model
capabilities and a conservative fallback for undocumented or custom models.
Supported base codes expand automatically to recognized compatible regional
Assist tags using a pinned offline Unicode CLDR 49.0.0 index (for example, `en`
accepts `en-GB` and `en-US`, and `pl` accepts `pl-PL`, while explicit region or
script restrictions and the `zh`/`yue` boundary are preserved).

For custom or undocumented models without a published language list, expand
**Advanced options → Additional language codes** to add comma-separated base
codes bound to that entity's model, region and mode. Mistral may reject an
unverified language, and published model metadata takes precedence when it
becomes available.

Existing entities keep **Default for transcription mode**: pipeline language in
Batch and automatic detection in Realtime. This choice remains available until
you select another language setting.

#### Optional vocabulary hints

Each STT entity offers two independent, opt-in vocabulary sources under
**Advanced options** (both disabled by default):

- **Custom phrases**: enter one word or multiword phrase per line to help
  Mistral recognize specific names or terms. Typed phrases are validated when
  saved (up to 256 unique phrases, 256 UTF-8 bytes per phrase and 8 KiB total).
- **Use Assist names and aliases**: automatically include names and aliases of
  entities exposed to Assist, including automatically exposed entities, read
  freshly before each supported request. Disabled entities, unexposed entities,
  cleared alias lists, raw IDs and state values are excluded. Because Home
  Assistant does not identify the speaker or room during transcription, this
  option applies to every request using that STT entity.

When both sources are enabled, duplicates are removed and local limits keep
custom phrases first, followed by one preferred name per eligible entity, then
additional aliases in a stable order. Both Batch and Realtime send vocabulary
hints (Realtime in the pre-audio session update) only when model discovery
confirms `context_bias` support for the active model, mode and account region.
If support is absent or unconfirmed (including custom models), transcription
continues without hints, saved vocabulary settings are kept, Assist lookups are
skipped, and Home Assistant shows one warning per affected entity until support
is confirmed or both sources are turned off. Live model discovery on Global, EU
and US reports `context_bias: true` on Voxtral 3 and 3.1 Batch and Realtime
models (and `false` on Realtime `2602` aliases), and synthetic Batch tests
confirmed recognition on Global, EU and US. Live Realtime `context_bias`
WebSocket verification has not yet been recorded.

Assist determines when speech ends. Realtime sends audio in 100 ms blocks
and sends any remaining audio at the end of the command. Assist can start
processing the final transcript while the connection closes in the background.
Turn-detection events do not discard trailing words.
A failed Realtime request is not retried through Batch.

Documented Voxtral Realtime models (3.1, 3.0 and 2602, including their
aliases) request a 720 ms streaming delay to give the model more context
during speech. Assist sends the last audio immediately when speech ends.
Unknown and custom Realtime models keep their provider defaults.

Manual mode selection supports custom models and still respects known
capability restrictions.

### Text-to-speech

TTS supports MP3, Opus, FLAC, WAV and raw PCM. Select a preset or saved custom
voice, or enter its ID. Synthesis mode, optional additional language codes for
undocumented models, speech loudness normalization and target loudness live
under **Advanced options**.

Supported Assist languages adapt to the selected TTS model (39 documented base
languages on Voxtral Mini TTS 3.0 and 3.1, and 9 documented languages on legacy
`voxtral-mini-tts-2603`, expanded to compatible regional tags such as `en-GB`
and `pl-PL`). Custom or undocumented TTS models without a documented language
list start with the conservative 9-language fallback and can be extended under
**Advanced options → Additional language codes**. Regional Assist tags keep your
selected voice unchanged; the text guides the spoken language and the voice
determines the accent.

Each TTS entity has an explicit **Synthesis mode** under **Advanced options**:

| Mode | Behavior |
| --- | --- |
| Standard (default) | Send the complete text through HTTP and return the complete audio; supports loudness normalization |
| Realtime | Send text as it arrives over a WebSocket and return audio progressively through Home Assistant's streaming TTS interface |

To use Realtime, reconfigure or add a TTS entity, select a compatible model and
an explicit voice, and disable **Normalize speech loudness**. New and existing
entities keep Standard until changed. The mode is configured per entity;
`normalize_audio: true` is rejected in Realtime, including per-call overrides.
Discovered model mode/format restrictions are checked before synthesis. Custom
model and voice IDs remain configurable; Mistral must accept them on the chosen
endpoint. A rejected voice is never replaced automatically.
Preset UUIDs and their official voice slugs identify the same voice; the saved
selection is preserved whether Mistral acknowledges its corresponding slug or
resolves it internally as reference audio.

Realtime uses one connection per request and sends the original text deltas,
including spaces. Failures stop the stream without retrying through Standard.
Audio already played cannot be withdrawn after a late failure. Playback latency
also depends on Home Assistant's conversion, the player and the satellite;
streaming does not guarantee immediate playback on every device. Standalone TTS
keeps the usual STT → Conversation → TTS pipeline.

Home Assistant handles satellite sample-rate, channel and sample-width
conversion from container formats such as WAV. Mistral's raw PCM is mono,
24 kHz, float32 little-endian; it is not Assist's 16-bit PCM input format.
Prefer a container format when Home Assistant must convert the audio.

New entities enable **Normalize speech loudness** at **-16 LUFS**. The target
accepts whole numbers from -24 to -12 LUFS. Existing entities retain their
normalization settings.

Options can be overridden for one call:

```yaml
action: tts.speak
target:
  entity_id: tts.mistral_text_to_speech
data:
  media_player_entity_id: media_player.living_room
  message: "Hello"
  options:
    normalize_audio: true
    target_loudness: -18
```

Use `normalize_audio: false` to request the original provider audio.
Normalization errors return a translated error. Processing limits are listed
in [QUALITY.md](QUALITY.md#limits).
The existing two-pass normalization requires the full clip and is available in
Standard mode. Dynamic normalization during Realtime playback is not included.

### Token usage attributes

Each Conversation, AI Task, STT and TTS entity exposes four state attributes
directly on the existing entity (no extra sensor entities are added):

- `last_input_tokens` and `last_output_tokens`: provider-reported token counts
  for the latest completed request across all Mistral calls in that request
  (for example, summing all tool-calling rounds). Reset to `null` after an
  integration reload (including subentry reconfiguration) or Home Assistant
  restart until a new request completes.
- `total_input_tokens` and `total_output_tokens`: cumulative confirmed totals
  persisted across Home Assistant restarts in Home Assistant storage (containing
  only identifiers and counters, removed when the entity or account is deleted).

Only tokens explicitly reported by Mistral are counted; missing fields are never
estimated locally and are distinguished from explicit zeros. If any call in a
request omits a direction, that direction's `last_*` attribute is `null` while
confirmed counts from other calls are still added once to `total_*`, making
totals a confirmed lower bound. Cached input is already included in input
tokens, and web-search connector tokens remain separate. For STT, explicitly
reported `prompt_tokens` and `prompt_tokens_details.audio_tokens` are summed
for complete input; when a Realtime STT response reports text `prompt_tokens`
without `prompt_tokens_details.audio_tokens`, `last_input_tokens` stays `null`
because audio input is unconfirmed while the confirmed text count is still added
to `total_input_tokens`. For TTS, Mistral reports generated audio samples rather than
tokens under `completion_tokens` and does not confirm a token unit for speech
input, so TTS token attributes remain `null` until provider token counts are
confirmed; Home Assistant TTS cache hits leave counters unchanged.

## Data and control

Prompts, relevant history, exposed tool schemas/results, evaluation state and
questions, attachments, recordings, optional STT vocabulary hints (custom
phrases and, when enabled, exposed Assist names/aliases), and text for speech
generation are sent to Mistral AI. API use may incur charges.
Home Assistant stores API keys and redacts keys, prompts, voice IDs and custom
STT phrases from integration diagnostics. Generated Assist vocabulary stays in
memory for one request and is never persisted, echoed in errors or written to
integration-owned logs (keep third-party SDK and WebSocket debug loggers
disabled in normal operation).
Request traces exclude prompts, attachments, recordings, transcripts and audio.

Home Assistant can retain generated images and cached speech. The integration
attempts to delete generated Mistral image files whose IDs it receives;
this does not guarantee zero provider retention or delete HA's local media.
URL-only image results have no Files API ID and cannot be deleted through that
API. Expiration of their signed link does not establish provider retention.

Voice creation and retention are managed by Mistral. Use a cloned voice only
with the speaker's informed consent.

Review the entities exposed to Assist, particularly safety-sensitive devices.
See [SECURITY.md](SECURITY.md) for deployment and vulnerability-reporting guidance.

| Input or output | Local limit |
| --- | --- |
| PNG, JPEG, GIF, WebP and PDF attachments | 10 files, 20 MiB per file |
| Generated image | 20 MiB |
| STT input / TTS output | 25 MiB per request |
| STT vocabulary hints | 256 unique phrases, 256 UTF-8 bytes per phrase, 8 KiB total (local safeguard) |
| TTS text | 5,000 characters |

## Troubleshooting

| Problem | Check |
| --- | --- |
| Invalid API key | Complete Home Assistant's reauthentication flow |
| Model rejects a request | Check model access, endpoint and capabilities |
| Tools cannot control entities | Review exposed entities and the selected Home Assistant API |
| Attachment rejected | Check MIME type, size and model vision/document support |
| STT unavailable | Check endpoint access, transcription mode and PCM format |
| Voice missing | Confirm account access or enter the saved voice ID |
| Normalization fails | Confirm FFmpeg is available, or disable normalization |
| Image generation fails | Check that the account uses Global, then check model access and HA media storage |

Authentication, connection, rate-limit, timeout and provider failures have
distinct handling. Connection failures mark entities unavailable until model
discovery recovers. Malformed responses and exceeded limits fail closed.

For temporary integration debug logging:

```yaml
logger:
  logs:
    custom_components.mistral_conversation: debug
```

When a client is created, the debug log shows its region and API URL.
Reload the integration to check the active endpoint. Realtime STT and TTS
debug logs also record session setup and sanitized failure categories
without logging voice IDs, spoken text, transcripts or audio.

Avoid verbose SDK or HTTP transport logging in normal operation and redact logs
before sharing.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks,
[QUALITY.md](QUALITY.md) for architecture and validation, and
[CHANGELOG.md](CHANGELOG.md) for release history.

## License

[MIT](LICENSE)
