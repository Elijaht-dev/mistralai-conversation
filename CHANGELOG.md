# Changelog

Release history follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.8.0] - 2026-12-31

### Added

- Adaptive STT and TTS language support with automatic regional Assist tag
  expansion from a pinned offline Unicode CLDR 49.0.0 index
  ([#134](https://github.com/Elijaht-dev/mistralai-conversation/issues/134)):
  uses provider discovery `audio_transcription_capabilities.languages` when
  present (distinguishing omitted/null metadata from explicit `[]`
  auto-only models and malformed payloads), documented Voxtral 3.x batch STT
  (54 languages) and TTS (39 base languages) tables, conservative fallback for
  undocumented models, an optional **Additional language codes** override under
  **Advanced options** scoped to each entity's model, region and mode (config
  migration 1.11), and self-clearing repair warnings when a saved STT language
  selection conflicts with refreshed model metadata.
- Per-entity token usage state attributes (`last_input_tokens`,
  `last_output_tokens`, `total_input_tokens`, `total_output_tokens`) on all
  Conversation, AI Task, STT and TTS entities with persistent per-account
  cumulative totals in Home Assistant storage, strict provider-reported token
  validation (preserving explicit zeros, keeping omitted fields and TTS audio
  samples as `null`, and summing STT `prompt_tokens` + `audio_tokens`), and
  multi-round/concurrent request isolation.

### Changed

- Update Mistral SDK pin to `mistralai[realtime]==3.12.0`
  ([#130](https://github.com/Elijaht-dev/mistralai-conversation/pull/130)) and
  test/lint tool pins (`hassil==3.13.1`, `home-assistant-intents==2026.12.1`,
  `mypy==2.5.0`, `ruff==0.17.8`)
  ([#131](https://github.com/Elijaht-dev/mistralai-conversation/pull/131)).
- Place each TTS entity's configured voice first in
  `async_get_supported_voices` so Home Assistant default pipeline creation
  preserves the configured voice instead of selecting an alphabetically earlier
  account voice.

### Fixed

- Harden model discovery and repairs against malformed payloads (preserving
  previously discovered non-vocabulary capabilities across consecutive
  malformed refreshes while invalidating unconfirmed `context_bias` support
  and keeping fresh model IDs and aliases ahead of retained cards).
- Harden Standard and Realtime TTS lifecycle teardown, mid-stream capability
  revalidation, and concurrent consumer-cancellation/entity-unload cleanup.

## [1.7.0] - 2026-12-30

### Added

- Optional speech-to-text vocabulary hints (`context_bias`) under **Advanced
  options** with two independent opt-in sources (both disabled by default):
  multiline **Custom phrases** and **Use Assist names and aliases**
  ([#132](https://github.com/Elijaht-dev/mistralai-conversation/issues/132)).
  Supports Batch and Realtime when provider discovery confirms model, mode and
  region capability, with local normalization, priority ordering (custom
  phrases, then preferred entity names, then extra aliases), local bounds (256
  unique phrases, 256 UTF-8 bytes per phrase, 8 KiB total), fresh per-request
  Assist lookups after Realtime `session.created`, diagnostics redaction,
  sanitized failure logs and automatic pause/recovery warnings per affected STT
  entity.

### Changed

- Group less common settings under a collapsed **Advanced options** section
  across all four entity forms (Conversation, AI Task, Speech-to-text and
  Text-to-speech) while keeping everyday setup simple, preserving saved
  settings when collapsed and automatically expanding **Advanced options** on
  validation errors inside the section (config migration 1.10).

### Fixed

- Omit `default={}` on the account form's collapsed **Advanced options**
  section so Home Assistant's frontend initializes the nested region default
  and allows account setup without opening **Advanced options**.
- Preserve periodic 12-hour model discovery refreshes during normal account
  usage instead of postponing discovery on every successful request, and detach
  entry issue listeners before closing the coordinator on unload.

## [1.6.0] - 2026-12-26

### Added

- Optional Mistral web search for Conversation entities on Global accounts
  (`Disabled` by default, with `Standard` at $30 / 1,000 searches and
  `Premium` at $50 / 1,000 searches) via the stateless Conversations API
  (`store=False`), compatible with exposed Home Assistant Assist tools and
  attachments. Unavailable on EU/US endpoints and Ministral 3 models; requires
  disabling Mistral safety prompt.

### Changed

- Request a 720 ms Realtime STT streaming delay for all documented Voxtral
  Realtime models (3.1, 3.0 and 2602, including their aliases). Unknown and
  custom models keep their provider defaults.
- Add sanitized debug logs for Realtime STT and TTS session setup and
  validation or transport failures, excluding voice IDs, prompts, spoken text,
  transcripts, audio and provider error messages.
- Append plain-spoken guidance on the Conversation web-search path so Assist
  answers avoid unrequested source lines, raw URLs, markdown links and
  bracketed citation IDs unless sources are explicitly requested.

### Fixed

- Realtime STT returns the validated final transcript to Assist while the
  WebSocket closes, removing a delay after speech ends. Audio now travels in
  100 ms blocks to reduce per-message overhead
  ([#126](https://github.com/Elijaht-dev/mistralai-conversation/issues/126)).
- Accept Realtime TTS `session.updated` acknowledgements when Mistral resolves
  a requested preset or saved voice internally as reference audio
  (`is_ref_audio=True` with no voice identifier), fixing
  `Mistral AI returned invalid speech audio` failures on voices such as
  `Marie - Neutral`
  ([#129](https://github.com/Elijaht-dev/mistralai-conversation/issues/129)).
- Harden streamed tool-call assembly and response validation: merge fragmented
  and cumulative function names, reject conflicting or ambiguous call
  identities, enforce `FunctionCallEvent` confirmation status and terminal
  `ResponseDoneEvent` completion, reserve one tool slot for the web-search
  connector within the 128-tool cap, and fail closed on whitespace-only or
  reasoning-only replies.

## [1.6.0b2] - 2026-12-23

### Changed

- Extend the 720 ms Realtime STT streaming delay to all documented Voxtral
  Realtime models (3.1, 3.0 and 2602, including their aliases). Unknown and
  custom models keep their provider defaults.
- Add sanitized debug logs for Realtime STT and TTS session setup and
  validation or transport failures, excluding voice IDs, prompts, spoken text,
  transcripts, audio and provider error messages.

### Fixed

- Accept Realtime TTS `session.updated` acknowledgements when Mistral resolves
  a requested preset or saved voice internally as reference audio
  (`is_ref_audio=True` with no voice identifier), fixing
  `Mistral AI returned invalid speech audio` failures on voices such as
  `Marie - Neutral`
  ([#129](https://github.com/Elijaht-dev/mistralai-conversation/issues/129)).

## [1.6.0b1] - 2026-12-22

### Changed

- Request a 720 ms streaming delay for Voxtral Mini Transcribe Realtime 3.1
  to give the model more context for short commands and follow-ups. Other
  models keep their provider defaults.

### Fixed

- Realtime STT returns the validated final transcript to Assist while the
  WebSocket closes, removing a delay after speech ends. Audio now travels in
  100 ms blocks to reduce per-message overhead
  ([#126](https://github.com/Elijaht-dev/mistralai-conversation/issues/126)).

## [1.5.0] - 2026-12-22

### Added

- Choose Global, European Union or United States under **Advanced options**
  during account setup or reconfiguration ([#124](https://github.com/Elijaht-dev/mistralai-conversation/issues/124)).
  Global remains the default. Regional inference costs 10% more and does not
  support image generation.

### Changed

- New speech entities use Voxtral Mini Transcribe Realtime 3.1 and Mini TTS 3.1.
  Batch transcription also offers Mini and Small 3.1. Existing settings stay
  unchanged and Voxtral 3.0 remains selectable.

### Fixed

- Assist accepts short STT language codes such as `de` alongside `de-DE`.
- Downloading diagnostics no longer reads SDK metadata on the event loop.
  Debug logs show the selected region and API endpoint at client setup.

## [1.5.0b1] - 2026-12-21

### Added

- Choose Global, European Union or United States under **Advanced options**
  during account setup or reconfiguration ([#124](https://github.com/Elijaht-dev/mistralai-conversation/issues/124)).
  Existing accounts keep Global. Regional inference costs 10% more and
  excludes image generation. You can change regions without re-entering the
  API key.

## [1.4.0] - 2026-12-17

### Changed

- Offer Mistral 5 Nano and Flash in Conversation and AI Task data settings.
  New entities default to Nano with low reasoning and temperature 1.
  Check both settings before sending requests. Existing entities keep their
  saved models and options.

## [1.3.0] - 2026-12-13

### Fixed

- Show the affected model and entity in Home Assistant repair warnings
  and identify the setting in debug logs (#119).
- Open the replacement form even when Mistral provides no suggestion.
  Check compatibility with saved settings before applying a change.
- Track the AI Task image model separately from its data model and clear
  obsolete warnings when an entity is removed.

### Changed

- Update to Mistral SDK 3.11.0, Home Assistant 2026.11.3 test fixtures,
  Hassil 3.13.0, Home Assistant Intents 2026.11.25 and Ruff 0.17.6.
  Preserve cached-token tracing with the SDK's typed usage details.

## [1.2.0] - 2026-11-18

### Added

- Change an account's API key from its **Reconfigure** menu. The new key is
  validated before the existing entities switch to it. Failed validation keeps
  the current key, and successful changes preserve entities and their settings.
- Select a transcription language per STT entity for Batch and Realtime:
  follow the Assist pipeline, detect automatically, or choose a fixed language.
  New entities follow Assist; existing entities retain their previous behavior.
- Automatically request prompt-cache reuse across conversations for each
  Conversation entity and configured model. Valid provider-reported cached input
  token counts appear in conversation traces.

### Changed

- Update the primary test baseline to Home Assistant 2026.11.1 and its matching
  fixtures; update mypy to 2.4.1, Ruff to 0.17.5 and Mutagen to 1.48.1.
  Keep Home Assistant's HTTPX2 2.14.0 pin and validate 2.16.0 on older baselines.

### Validation

- Rerun all five complete compatibility suites and successful real Home
  Assistant checks, including both STT language modes, audio streaming and
  recovery, account reconfiguration, Conversation, tools, AI Task and images.
  The subscribed account now accepts the previously blocked audio requests.
  See [QUALITY.md](QUALITY.md#version-120-validation) for results and limitations.

## [1.2.0b1] - 2026-11-15

Experimental prerelease for testing before 1.2.0.

### Added

- Select a transcription language per STT entity for Batch and Realtime:
  follow the Assist pipeline, detect automatically, or choose a fixed language.
  New entities follow Assist; existing entities retain their previous behavior.

- Automatically request prompt-cache reuse across conversations for each
  Conversation entity and configured model. Valid provider-reported cached input
  token counts appear in conversation traces; cache hits are not guaranteed.

### Changed

- Update the primary test baseline to Home Assistant 2026.11.1 and its matching
  fixtures; update mypy to 2.4.1, Ruff to 0.17.5 and Mutagen to 1.48.1.
  Keep Home Assistant's HTTPX2 2.14.0 pin and validate 2.16.0 on older baselines.

### Validation

- The combined features passed all five pinned HA/HTTPX2 suites. Real Home
  Assistant checks confirmed Conversation, Assist tools, structured AI Task and
  prompt-cache reuse with an available model.
- Live audio checks remain incomplete: the maintainer's Realtime transcription
  and TTS endpoints still returned HTTP 429 on 2026-11-15. Successful live
  transcription language selection is unverified. See [QUALITY.md](QUALITY.md)
  for the validation record and test this prerelease only with a backup.

## [1.1.0] - 2026-11-09

### Added

- Support `ai_task.evaluate` on existing Mistral AI Task entities on Home Assistant
  2026.11 or newer. Evaluate state and attachments with yes/no probability,
  choice, and score questions using the configured data model.

## [1.0.2] - 2026-11-07

### Changed

- Package HACS/Marketplace releases as `mistral_conversation.zip`,
  checked in CI and attached automatically when a release is published.
- Classify the integration under AI and voice. No functional or dependency changes.

## [1.0.1] - 2026-11-06

### Fixed

- Realtime TTS now verifies voice UUID/slug aliases through the official voice
  record. Version 1.0.0 could reject a voice selected from the list when Mistral
  acknowledged its internal slug, causing Assist to report an audio playback error.
  The saved voice and per-call selection remain unchanged; unrelated voices are
  still rejected before any text is sent.

## [1.0.0] - 2026-11-06

### Added

- Explicit Standard/Realtime synthesis mode per TTS entity. Realtime streams
  text and audio over a verified Mistral WebSocket through HA's native TTS API.
- Speech-mode and output-format capability validation, bounded streaming,
  request deadlines and cleanup on cancellation, generator close and unload.

### Changed

- Configuration migration 1.6 preserves Standard mode for existing TTS entities.
  New entities also default to Standard. Realtime requires normalization to be
  disabled; the existing two-pass normalization remains available in Standard.
- Realtime TTS failures stop playback generation without an HTTP retry. A late
  failure cannot withdraw audio already played. Dynamic normalization and
  native audio-to-audio conversation are not part of this change.

### Fixed

- Finish a validated realtime speech generation on `speech.audio.done`, matching
  the SDK contract even when the provider ends TCP without a WebSocket close frame.
- Prevent false WebSocket heartbeat timeouts when bounded audio reads are paused
  by Home Assistant or its audio converter. The 300-second request limit remains.

### Validation

- Automated compatibility tests and real Home Assistant validation are recorded
  in [QUALITY.md](QUALITY.md#version-100).
- Live image-generation checks hit the Mistral account's HTTP 429 rate limit.
  Image generation and reference-image retrieval were not revalidated in this
  run; their last successful live validation is recorded under version 0.6.0.

## [0.6.0] - 2026-11-05

### Fixed

- Accept signed image URLs from the image tool while preserving Files API
  downloads/deletion and compatibility with older Home Assistant versions.
- Reject unapproved storage URLs and redirects; keep storage credentials out
  of download errors and account credentials out of storage requests.

### Added

- Curated model menus with custom IDs and Automatic, Batch and Realtime STT modes.
- Voxtral 3 support, including Realtime turn events and cancellation/recovery.

### Changed

- Use Mistral SDK 3.7.0 and HTTPX2, validated with 2.14.0. HA 2026.11 supplies
  the shared transport; older versions install HTTPX2 through the SDK and use
  an owned verified transport.
- Default new audio entities to Voxtral 3 and new image-tool settings to Large 4.
  Migration 1.5 preserves existing explicit and implicit choices.
- Use discovered chat/audio capabilities and cursor-paginated voice discovery.
- Test HA 2026.11.0, 2026.10.4 and the unchanged 2026.7.4 minimum.
- Cover HTTPX2 2.14.0 and fresh legacy-HA installations with 2.16.0. Run CI on
  pull requests and `main` pushes without duplicate feature-branch push runs.
- Update test-only PyTurboJPEG to 2.6.1 with a verified libjpeg-turbo 3.2.1 backend.
- Reorganize the user, contributor and quality guides and condense release history.

### Validation

502 tests pass on each HA baseline. Live voice, Conversation, structured AI Task
and Large 4 image/reference generation with HA retrieval passed. Files API
download and deletion were verified with a private synthetic PNG; URL-only
images have no Files API deletion support. Details and publication requirements
are in [QUALITY.md](QUALITY.md#recorded-validation).

## [0.5.5] - 2026-11-01

### Changed

- Update tests to HA 2026.10.4, fixtures 0.13.375, intents 2026.10.27 and Ruff 0.17.3.
- Keep runtime behavior, SDK 2.10.1 and the HA 2026.7.4 minimum unchanged.

### Validation

385 automated tests passed. Live Conversation, tools, structured AI Task and
synthetic STT/TTS checks passed on HA 2026.10.4 with available Voxtral 3 model IDs.

## [0.5.4] - 2026-10-12

### Changed

- Update tests to HA 2026.10.1, fixtures 0.13.372, intents 2026.10.6,
  mypy 2.4.0 and Ruff 0.16.10.

### Fixed

- Support native HA tool results and schema typing while retaining older history
  and HA compatibility.

### Validation

385 tests passed on HA 2026.10.1 and 2026.9.4. Live checks covered Conversation,
local-intent follow-ups, tools, AI Task and synthetic voice on HA 2026.10.1.

## [0.5.3] - 2026-10-08

### Fixed

- Preserve follow-up conversations after locally handled Assist commands,
  omitting their external tool exchanges while retaining user messages/replies.

### Validation

384 automated tests passed. Conversation history, tools, AI Task and synthetic
voice checks passed on HA 2026.10.0.

## [0.5.2] - 2026-10-06

### Changed

- Update tests to HA 2026.9.4, fixtures 0.13.367, intents 2026.9.30 and Ruff 0.16.9.

### Validation

376 automated tests passed. Live smoke tests were not repeated for this
dependency-only maintenance release.

## [0.5.1] - 2026-09-26

### Changed

- Clarify the image-tool model setting in English and French.
- Update tests to HA 2026.9.3, fixtures 0.13.366, Hassil 3.12.1,
  intents 2026.9.17 and Ruff 0.16.8.
- Group HA and its pytest fixtures in Dependabot.

### Validation

376 automated tests passed. Live smoke tests were not repeated for this
maintenance release.

## [0.5.0] - 2026-09-26

### Added

- Image generation for AI Task with an independent model and optional references.
- Native HA media results, bounded downloads and best-effort provider-file cleanup.

### Changed

- Default new STT entities to Realtime while preserving existing batch choices.

### Validation

374 automated tests passed. Live checks on HA 2026.9.3 covered image generation,
references, HA downloads, provider deletion, existing features and Realtime
cancellation/recovery.

## [0.4.0] - 2026-09-24

### Added

- Optional two-pass FFmpeg loudness normalization, enabled at -16 LUFS for new
  TTS entities and disabled during migration for existing entities.
- Per-request loudness overrides and bounded gain, peaks, processing and concurrency.

### Validation

327 automated tests passed. Normalized formats and existing features were
checked on HA 2026.9.3, with a live audio check before release.

## [0.3.1] - 2026-09-21

### Changed

- Update SDK to 2.10.1, tests to HA 2026.9.2 with fixtures 0.13.365,
  gazetteer-matcher to 1.2.0 and Ruff to 0.16.7.
- Extend cold-start tests to preset/custom voice responses.

### Fixed

- Restore the 0.3.0 changelog comparison link.

### Validation

The complete automated gate passed; live smoke tests were not repeated for
this dependency-only release.

## [0.3.0] - 2026-09-20

### Added

- Optional Realtime STT for Assist with bounded input/duration and deterministic
  connection cleanup. Existing entities retain batch behavior.

### Validation

282 automated tests passed. Startup, Realtime cancellation/recovery and
existing integration features were checked on HA 2026.9.2.

## [0.2.3] - 2026-09-14

### Changed

- Promote the tested SDK startup fixes from 0.2.3b1 without further runtime changes.

### Validation

Live Conversation, tools, AI Task, STT and TTS checks passed on HA 2026.9.2.

## [0.2.3b1] - 2026-09-14

### Fixed

- Move SDK construction/cleanup off the event loop, prepare services before
  requests and release resources after initialization failure or cancellation.

### Validation

239 automated tests passed, including fresh-process blocking detection.
Configuration and full-startup checks passed on HA 2026.9.2.

## [0.2.2] - 2026-09-12

### Changed

- Update SDK to 2.10.0, tests to HA 2026.9.1 with fixtures 0.13.364,
  and Ruff to 0.16.6.

## [0.2.1] - 2026-09-06

### Changed

- Update SDK to 2.9.4 and Ruff to 0.16.5.

### Fixed

- Correct comparison links for the 0.2.0 release history.

## [0.2.0] - 2026-09-05

### Fixed

- Support HA 2026.9 schema conversion and model-specific reasoning controls.

### Changed

- Promote the beta fixes with simplified reasoning controls and single-submit
  model changes.

### Validation

The beta was checked on HA 2026.8.6 and 2026.9.0 before the stable release.

## [0.2.0b2] - 2026-09-05

### Fixed

- Prefer canonical model IDs and reasoning rules over redirected legacy aliases.

### Changed

- Show reasoning choices during creation and fixed model states on reconfiguration.
- Save model changes in one submission.

## [0.2.0b1] - 2026-09-05

### Fixed

- Omit unsupported reasoning parameters and reject incompatible saved efforts
  locally. Preserve custom-model effort choices.

### Changed

- Introduce Automatic, Disabled and Enabled reasoning controls.

## [0.1.8b1] - 2026-09-04

### Fixed

- Support HA 2026.9 schema conversion while retaining older HA compatibility.

### Changed

- Update the test baseline and fixtures to HA 2026.9.0.

## [0.1.7] - 2026-08-29

### Fixed

- Restore the supported minimum to HA 2026.7.4 independently of test baselines.

## [0.1.6] - 2026-08-29

### Changed

- Raise the minimum to HA 2026.8.3 and update fixtures, Hassil, intents and Ruff.

## [0.1.5] - 2026-08-23

### Changed

- Raise the minimum to HA 2026.8.2 and update its fixtures.
- Update SDK to 2.9.3 and refresh Ruff/mypy.
- Update HACS instructions after inclusion in the default catalog.

## [0.1.4] - 2026-08-15

### Changed

- Update SDK to 2.9.2.

## [0.1.3] - 2026-08-08

### Changed

- Raise the minimum to HA 2026.8.1 and update its fixtures.

## [0.1.2] - 2026-08-08

### Changed

- Update SDK to 2.9.1.

## [0.1.1] - 2026-08-01

### Changed

- Update SDK to 2.8.0.

### Fixed

- Correct the HA/HACS icon and logo assets.

## [0.1.0] - 2026-07-26

### Added

- Public HACS integration with typed SDK streaming, Conversation and AI Task.
- STT, TTS with explicit voices, bounded image/PDF attachments and Assist tools.
- Capability checks, model repairs, reauthentication, diagnostics and migrations.
- English/French translations and automated quality, HACS and Hassfest checks.

[Unreleased]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.8.0...HEAD
[1.8.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.5.0...v1.6.0
[1.6.0b2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.6.0b1...v1.6.0b2
[1.6.0b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.5.0...v1.6.0b1
[1.5.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.4.0...v1.5.0
[1.5.0b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.4.0...v1.5.0b1
[1.4.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.1.0...v1.2.0
[1.2.0b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.1.0...v1.2.0b1
[1.1.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.6.0...v1.0.0
[0.6.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.5...v0.6.0
[0.5.5]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.3b1...v0.2.3
[0.2.3b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.2...v0.2.3b1
[0.2.2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.0b2...v0.2.0
[0.2.0b2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.2.0b1...v0.2.0b2
[0.2.0b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.8b1...v0.2.0b1
[0.1.8b1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.7...v0.1.8b1
[0.1.7]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Elijaht-dev/mistralai-conversation/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Elijaht-dev/mistralai-conversation/releases/tag/v0.1.0
