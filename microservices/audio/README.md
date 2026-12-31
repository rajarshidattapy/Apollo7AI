# Orpheus Audio

This service implements the backend's existing `POST /api/audio/render` and
scoped `/out/...` asset contract with ElevenLabs Text to Dialogue and Music.
It produces a dialogue-forward final mix plus deterministic SRT timing and a
cue sheet for cinematic shorts.

Copy `.env.example` to an ignored `.env`, install the package, and run:

```bash
uv pip install -e .
set -a
source .env
set +a
orpheus-audio
```

ElevenLabs is always tried first. When it has no key or fails and `SARVAM_API_KEY`
is set, speech comes from Sarvam instead. That mix has no music, because music only
comes from ElevenLabs. `SARVAM_SPEAKER_MAP_JSON` gives characters different voices;
without it every line uses `SARVAM_SPEAKER`.

The service uses the system `ffmpeg`, or the one bundled with `imageio-ffmpeg`. Keep `ELEVENLABS_API_KEY` and
`SARVAM_API_KEY` inside this service only. The Orpheus backend receives `AUDIO_SERVICE_TOKEN`, never the
provider key.

`ELEVENLABS_VOICE_MAP_JSON` is the production voice lock. Map approved fictional
character names to licensed or generated ElevenLabs voice IDs. Voice cloning is
outside this service and must not be used without documented consent.

## Databricks deployment

After rotating the provider key, validate the bundle with the existing backend
and deployment service-principal application IDs plus the Audio App's
application ID:

```bash
databricks bundle validate --strict -t dev \
  --var trusted_backend_service_principal_name=<backend-application-id> \
  --var deployment_service_principal_name=<deployer-application-id> \
  --var app_service_principal_name=<audio-app-application-id>
```

Store `elevenlabs_api_key` and `sarvam_api_key` in the generated
`orpheus_audio_secrets` scope, then deploy and start the app with
`databricks bundle run -t dev audio_app`. Restart the app after changing a secret.

On Databricks, `AUDIO_SERVICE_TOKEN` stays unset. Databricks only lets identities with
`CAN_USE` reach the app, and callers send a Databricks OAuth token in the
`Authorization` header. Rendered files are kept on the app's own disk, because the
backend copies them right after rendering.
