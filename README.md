# *Apollo7*

**A cinematic operating system.** An AI Director runs a crew of specialist agents through your story, so every scene is reasoned about, reviewed, scored, and *earned* before it makes the cut.

Not an AI video generator. Not a generative dashboard. A supervised production house where you sit in the Director's chair, approve creative locks, and ship a finished master.

Demo: [https://youtu.be/Gf0lm0jZH7o](https://youtu.be/Gf0lm0jZH7o)

Deployed link: [https://apollo7ai.vercel.app](https://apollo7ai.vercel.app/)

![Apollo7 landing](public/landing.png)

---

## Table of contents

- [What it does](#what-it-does)
- [Screens](#screens)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [The production pipeline](#the-production-pipeline)
- [Agents](#agents)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API surface](#api-surface)
- [Testing](#testing)
- [Deployment](#deployment)
- [Documentation index](#documentation-index)
- [Security notes](#security-notes)

---

## What it does

You bring a story — typed, pasted, uploaded (`.txt` / `.pdf` / `.docx`), or narrated. Orpheus turns it into a finished 30–60 second cinematic short with picture, dialogue, music, captions, and an immutable approval trail.

| | |
|---|---|
| **Input** | Story text, script, or source document + a Director brief (format, genre, tone, pacing, duration, visual/music style, languages) |
| **Output** | H.264/AAC master at 1920×1080, 24 fps, trimmed to the exact approved runtime, plus per-scene assets, SRT captions, cue sheet, and a delivery manifest |
| **Formats** | Movie · Trailer · Reel · Podcast |
| **Control** | Six human gates (brief → script → cast & world → voices → keyframes → final cut), or **autopilot** using the same gates and content hashes |

Every approval is recorded with the exact artifact ID and its SHA-256 hash. Approved objects are never overwritten — revisions are appended as immutable candidates with a parent pointer.

---

## Screens

### Open a production

Set the Director's brief before the story enters the arena — title, language, genre, format, target duration, tone, pacing, narration style, visual style, music style.

![Project creation](public/ui1.png)

### Workflow canvas — watch the crew work

The **production genome**: an interactive node graph of every stage and agent. The Director Lens panel shows live reasoning, confidence, the delegated agent, and the expected outcome — never raw model output.

![Workflow canvas](public/pipeline.png)

### Character lock

Identity is a first-class object. Each character gets a normalized reference sheet and an eight-angle identity grid (from ElevenLabs), checksum-bound, before any video job can reference them.

![Character lock](public/character.png)

### Scene review and final cut

Per-scene film strip with approval state and score, script beat, audio stem, Director panel with confidence and delegation, and the AI Critic jury.

![Scene review](public/display.png)

### Neural critic (TRIBE)

Clips are reviewed by two critics together. A hosted TRIBE v2 service (`TRIBE_URL`, `TRIBE_TOKEN`) predicts fMRI-like cortical response second by second, which marks the weak moments. The LLM checks identity, continuity, action and camera on sampled frames, if the chosen model accepts images. A rejected clip gets one automatic retry.

![TRIBE brain-response analysis](public/image.png)

> TRIBE predicts an *average subject's* cortical response. It does not verify character identity or dialogue correctness. Its values are uncalibrated, so a clip is only compared with itself. TRIBE code and weights are CC-BY-NC-4.0: non-commercial use only, with attribution.

### Face lock (FaceFusion)

A hosted FaceFusion service (`FACEFUSION_URL`, `FACEFUSION_TOKEN`) puts a character's approved face onto each generated keyframe that shows only that character. The clip then starts from that frame.

---

## Architecture

```text
                        ┌──────────────────────────────┐
                        │  Frontend — Next.js 15 :3000 │
                        │  marketing · studio · slides │
                        └───────────────┬──────────────┘
                                        │ REST /v1/*  (Clerk session JWT)
                                        ▼
                        ┌──────────────────────────────┐
                        │  Backend — FastAPI     :8000 │
                        │  ────────────────────────────│
                        │  projects · screenplay       │
                        │  characters · scenes         │
                        │  cinematic gates · reviews   │
                        │  agents · orchestration      │
                        │  Postgres/Lakebase + Redis   │
                        └───┬───────────┬───────────┬──┘
                            │           │           │
        ┌───────────────────┘           │           └──────────────────┐
        ▼                               ▼                              ▼
┌────────────────┐            ┌──────────────────┐          ┌──────────────────┐
│ Character svc  │            │  Video service   │          │  Audio service   │
│ :8003          │            │  :8004           │          │  ElevenLabs      │
│ normalize +    │            │  plan · keyframes│          │  dialogue, music │
│ 8-angle grid   │            │  ElevenLabs video│          │  SRT, cue sheet  │
│ ElevenLabs img │            │  critic ·assemble│          │                  │
└────────────────┘            └────────┬─────────┘          └──────────────────┘
                                       │
                                       ▼
                              ┌──────────────────┐
                              │  TRIBE critic    │
                              │  hosted (Modal)  │
                              │  engagement proxy│
                              └──────────────────┘

Databricks: Apps + serverless Lakeflow Jobs + Unity Catalog Volumes + Delta
```

**The Backend owns** project data, workflow state, creative agents, approval lineage, and the contract with every media service.
**The Backend does not own** model hosting. Provider keys live inside the service that calls the provider — never in the backend, never in the browser.

Communication is asynchronous throughout: create → poll/webhook → reconcile. `POST /v1/cinematic/projects/{id}/sync` is an idempotent lifecycle tick, and an ARQ worker keeps advancing eligible work when the browser is closed.

---

## Repository layout

```text
OrpheusAI/
├── frontend/                     Next.js 15 · React 19 · Tailwind · Clerk · React Flow
│   ├── src/app/(marketing)/      Arena landing
│   ├── src/app/(studio)/         dashboard · projects · production · characters
│   │                             library · exports · settings
│   ├── src/app/slides/           judges deck
│   ├── src/lib/api.ts            typed backend client (attaches Clerk token)
│   └── docs/                     prd.md · DESIGN.md · graphic-style-guide.md
│
├── backend/                      FastAPI orchestrator (:8000)
│   ├── app/api/v1/               HTTP routes
│   ├── app/agents/               story · script · scene · director · cinematic director
│   ├── app/orchestration/        state machine, transitions, revision router
│   ├── app/services/             domain services
│   ├── app/domain/               domain models (production, continuity, bible…)
│   ├── app/integrations/         character / media / video / LLM clients
│   ├── app/workers/              ARQ background tasks
│   ├── alembic/                  migrations (001 → 008)
│   └── scripts/                  curl smoke tests + sample stories
│
├── microservices/
│   ├── character/                Databricks App — normalize + 8-angle identity grid
│   ├── video/                    Databricks App — plan, keyframes, generate, critic, assemble
│   ├── audio/                    ElevenLabs dialogue + music + SRT + cue sheet
│   └── app/                      legacy monolith (scene API, being retired)
│
├── docs/CINEMATIC_SHORTS.md      the end-to-end production spec
└── public/                       screenshots used by this README
```

---

## The production pipeline

Each stage produces a programmatic artifact and, where marked, waits on a human lock.

| Stage | Programmatic output | Human lock |
|---|---|---|
| **Idea** | Normalized story + production profile | — |
| **Development** | Logline, story spine, objective, obstacle, emotional change | Brief |
| **Screenplay** | 4–8 timed filmable beats, exact dialogue, visible-entity lists, continuity facts | Script |
| **World** | Portrait + front/back sheet per character, multi-angle identity grid per cast member, 3/4 plate per location, three-view sheet per recurring object, one visual bible | Cast & world |
| **Performance** | Voice profile, narration/music mix, captions, rights state | Voices |
| **Direction** | Typed shot specs, action timing, lenses, blocking, prompt rules | Storyboard |
| **Generation** | Provider start/end keyframes, exact asset versions, motion + critic scores | Generated keyframes |
| **Edit** | Footage conformed to exact runtime at 24 fps / 1920×1080, mixed audio, timeline + delivery manifest | Final cut |
| **Delivery** | Immutable approval lineage + downloadable MP4 | — |

### Operating modes

- **Review creative locks** (`supervised`) — pauses at all six gates.
- **Make the full film** (`autopilot`) — identical approval records and content hashes, auto-approved the moment each gate is *complete*. It is not permission to approve incomplete work: it stops on missing assets, failed checks, exhausted retries, budget limits, or provider errors, and surfaces **Retry failed work**.

### Media modes

| Mode | Behaviour |
|---|---|
| `CINEMATIC_MEDIA_MODE=local` | Renders an honest slate master (H.264/AAC), marked `not_for_publication`. For end-to-end workflow testing — never presented as generated footage. |
| `CINEMATIC_MEDIA_MODE=elevenlabs` | Default. The backend calls ElevenLabs directly for images, video and speech, with Sarvam as the speech fallback. |
| `CINEMATIC_MEDIA_MODE=services` | The microservice path: ElevenLabs identity/world plates → character normalization → ElevenLabs performance → provider compile → keyframe gate → per-scene generation + critique → conform, mix, deliver. |

The mode also decides where the studio's **character lock** and **Start video job** run. With `elevenlabs` the backend runs them itself and the character and video microservices are not needed. Each scene gets a first frame from the locked plates, a clip, and at most one automatic retake when the critic rejects it; the scenes are then joined with `ffmpeg`. Every generation ID is saved, so a job interrupted by a restart continues on the next status request without paying twice.

Deterministic creative drafts exist **only** in local development. Staging and production fail rather than silently substituting mock creative work.

### Critic pass thresholds

A generated scene passes only with no critical issue and all of:

- identity and anchor ≥ **0.85**
- continuity and dialogue ≥ **0.80**
- action and camera ≥ **0.75**
- overall ≥ **0.80**

Transport retries don't consume the one automatic creative retry. After two creative failures the scene enters `needs_attention` with its approved image snapshot untouched.

### Series memory (knowledge graph)

Create a project with `continues_project_id` to make it the next episode of that project's series. Approved scripts, casts, locations, props and the visual bible are recorded as facts in Postgres (`kg_entities`, `kg_facts`, `kg_links`). Recording uses no LLM calls.

Later episodes then use the graph instead of old scripts:

- The brief, script, world, video-prompt and scene-review prompts get only the facts about what the new story mentions, up to `KG_CONTEXT_TOKEN_BUDGET` tokens, however long the series is.
- Known characters, places, props and the visual bible are reused by ID, so the LLM only describes new ones. Unchanged entities also reuse their approved images.
- The world prompt gets the passages of a long source story that describe the script's cast and places, not the whole story again.

Changing an established look, layout or material raises a conflict. Accept the change or keep the earlier value in the project overview, or through the API. Keeping the earlier value protects later episodes; it does not rewrite the episode that made the change.

---

## Agents

| Agent | Responsibility |
|---|---|
| **Story Architect** | Normalizes the source into logline, spine, objective, obstacle, emotional change |
| **Script Analyzer** | Extracts tags, entities, and structure from an uploaded script |
| **Screenplay Agent** | Writes timed, filmable beats with exact dialogue and continuity facts |
| **Scene Planner** | Partitions runtime into scenes and shots with legal provider durations |
| **Video Gen Prompt Agent** | Compiles typed shot specs into provider prompts with identity/wardrobe/location/negative rules |
| **Director Agent** | Reviews output, scores confidence, delegates, recalibrates |
| **Cinematic Director** | Multimodal review over generated keyframes and footage; drives revision routing |

All director inference is schema-constrained structured output. The UI never renders raw LLM text — always Director framing: reasoning, confidence, task, delegated agent, expected outcome.

---

## Quick start

Runs the local, deterministic path — no provider spend.

### Prerequisites

- Python 3.11+, Node 20+
- Docker (for local Postgres + Redis), or a Databricks Lakebase endpoint
- `ffmpeg` / `ffprobe` on PATH

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # fill DATABASE_URL, OPENAI_*, ELEVENLABS_API_KEY, CLERK_*

docker compose up -d               # Postgres :5432 + Redis :6379
alembic upgrade head
python run.py                      # → http://localhost:8000/docs
```

### 2. Durable worker (second terminal)

```bash
cd backend
arq app.workers.story_tasks.WorkerSettings
```

### 3. Frontend

```bash
cd frontend
npm install
cp .env.example .env.local         # NEXT_PUBLIC_API_URL + Clerk publishable key
npm run dev                        # → http://localhost:3000
```

Open **http://localhost:3000/production**.

### Health

| URL | What |
|---|---|
| `http://localhost:8000/` | Service info |
| `http://localhost:8000/health` | `healthy` (DB reachable) or `degraded` (app up, DB down) |
| `http://localhost:8000/docs` | Interactive OpenAPI |

Every response carries an `X-Request-Id`.

### Optional local microservices

Only needed with `CINEMATIC_MEDIA_MODE=services`.

```bash
# Character service :8003
cd microservices/character
python -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/uvicorn orpheus_character.api:app --env-file .env --reload --port 8003

# Video service :8004 (contract mode — fake providers, no spend)
cd microservices/video
APP_ENV=local VIDEO_VOLUME_PATH=.local-video-volume \
  .venv/bin/uvicorn orpheus_video.api:app --reload --port 8004

# Audio service (ElevenLabs)
cd microservices/audio
uv pip install -e . && set -a && source .env && set +a && orpheus-audio
```

---

## Configuration

### Backend (`backend/.env`)

**Required**

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | Postgres — Lakebase or local (`postgresql+asyncpg://…`) |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | Story / screenplay / director agents. Any OpenAI-compatible provider: its base URL, its key, one of its models |
| `ELEVENLABS_API_KEY` | All image and video generation, and speech (Pro plan or above) |
| `CLERK_SECRET_KEY` | Clerk secret (`sk_…`) for protected routes |
| `CLERK_JWT_KEY` | PEM public key — networkless JWT verification |
| `CLERK_AUTHORIZED_PARTIES` | Allowed frontend origins (validates JWT `azp`) |
| `CORS_ORIGINS` | Defaults include `http://localhost:3000` |

**Optional**

| Variable | Purpose |
|---|---|
| `SARVAM_API_KEY` | Speech fallback when ElevenLabs has no key or fails |
| `TRIBE_URL` / `TRIBE_TOKEN` | Hosted TRIBE v2 engagement critic. Optional |
| `FACEFUSION_URL` / `FACEFUSION_TOKEN` | Hosted FaceFusion face lock for keyframes. Optional; adds one image generation per single-character shot |
| `KG_CONTEXT_TOKEN_BUDGET` | Most tokens of earlier-episode facts added to one LLM call. Default `1200` |
| `ELEVENLABS_IMAGE_MODEL` / `ELEVENLABS_VIDEO_MODEL` | Default `gemini-3-pro-image` / `veo-3.1-fast-generate-001` |
| `OPENAI_REASONING_MODEL` / `OPENAI_SCREENPLAY_MODEL` | Use a different model for one job |

**Media services**

| Variable | Purpose |
|---|---|
| `MEDIA_SERVICE_BASE_URL` / `_TOKEN` | Video service |
| `CHARACTER_SERVICE_BASE_URL` / `_TOKEN` | Character normalization |
| `AUDIO_SERVICE_BASE_URL` / `_TOKEN` | Audio service (ElevenLabs, Sarvam fallback) |
| `MEDIA_WEBHOOK_SECRET` | HMAC for `POST /v1/webhooks/media` |
| `CINEMATIC_WORKER_PROXY_TOKEN` | Internal worker secret |

**Cinematic**

| Variable | Purpose |
|---|---|
| `CINEMATIC_MEDIA_MODE` | `elevenlabs` (default) \| `services` |
| `CINEMATIC_ORCHESTRATOR_POLL_SECONDS` / `_MAX_SECONDS` | Tuned to provider latency; a timeout never cancels provider work |
| `REDIS_URL` | Durable orchestration (falls back to API-driven sync) |
| `OBJECT_STORAGE_*` | Empty endpoint → local `./storage` |

### Video service

`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` (planner and critic; visual checks need a model that accepts images), `ELEVENLABS_API_KEY`, `ELEVENLABS_VIDEO_MODEL`, `ELEVENLABS_VIDEO_RESOLUTION=1080p`, `TRIBE_URL` / `TRIBE_TOKEN` (engagement critic), `FACEFUSION_URL` / `FACEFUSION_TOKEN` (face lock).

Server-owned model defaults — recorded by the workflow, never selectable from the browser: `gpt-5.6`, `gemini-3-pro-image`, `scribe_v2`, `veo-3.1-fast-generate-001`.

### Audio service

`ELEVENLABS_API_KEY` and `SARVAM_API_KEY` (stay inside the service; Sarvam speaks when ElevenLabs cannot), `ELEVENLABS_VOICE_MAP_JSON` (production voice lock), `ELEVENLABS_DEFAULT_VOICE_ID`. Fictional stock/generated voices are the default; **voice cloning is opt-in and requires recorded consent**.

---

## API surface

Interactive docs at `/docs`. All project-scoped routes live under `/v1/projects/…` and require `Authorization: Bearer <Clerk session JWT>`. Public routes: `GET /`, `GET /health`, `POST /v1/webhooks/media` (HMAC-signed).

### Core

```text
GET    /v1/auth/me
POST   /v1/projects                                   GET/PATCH /v1/projects/{id}
POST   /v1/projects/{id}/run                          POST /v1/projects/{id}/cancel
GET    /v1/projects/{id}/status

POST   /v1/projects/{id}/sources        [+ /upload]   GET  /v1/projects/{id}/sources
POST   /v1/projects/{id}/screenplay/analyze|generate|approve|tweak
PATCH  /v1/projects/{id}/screenplay/parameters        GET  /v1/projects/{id}/screenplay[/tags|/analysis]
POST   /v1/projects/{id}/characters/extract           POST /v1/projects/{id}/characters/{cid}/cast
POST   /v1/projects/{id}/scenes/plan                  GET  /v1/projects/{id}/scenes
POST   /v1/projects/{id}/scenes/{sid}/generate|review|approve|regenerate
GET    /v1/projects/{id}/reviews                      POST /v1/projects/{id}/exports
GET    /v1/projects/{id}/continuity                   POST /v1/projects/{id}/continuity/conflicts/{cid}
POST   /v1/webhooks/media
```

### Cinematic shorts

```text
GET  /v1/cinematic/providers
POST /v1/cinematic/projects                           GET /v1/cinematic/projects[/{id}]
POST /v1/cinematic/projects/{id}/sync                 POST /v1/cinematic/projects/{id}/gates/{gate}
POST /v1/cinematic/projects/{id}/artifacts/{aid}/revisions
POST /v1/cinematic/projects/{id}/provider-scenes/{sid}/assets/{aid}/revisions
POST /v1/cinematic/projects/{id}/retry
GET  /v1/cinematic/projects/{id}/provider-package     ← inspect the compiled provider request
GET  /v1/cinematic/projects/{id}/assets/{type}/{eid}
GET  /v1/cinematic/projects/{id}/master
```

### Studio jobs on the backend

```
POST /v1/character-jobs                               GET  /v1/character-jobs/{id}
POST /v1/projects/{id}/video-jobs                     POST /v1/video-jobs
GET  /v1/video-jobs/{id}                              GET  /v1/video-jobs/{id}/assets/{aid}
POST /v1/video-jobs/{id}/resume                       POST /v1/video-jobs/{id}/cancel
POST /v1/video-jobs/{id}/scenes/{sid}/video/retry     ← optional {"instruction": "…"}
```

With `CINEMATIC_MEDIA_MODE=elevenlabs` there is no approval step: approve, audio upload, and asset revision return **409**. Cancelling does not refund generations that ElevenLabs has already started.

### Video service (`/v1/video-jobs`)

All mutations require an `Idempotency-Key`; the trusted backend also sends `X-Orpheus-Actor-Id` for approval audit. Polling supports `ETag` / `If-None-Match` / `304` / `Retry-After`; asset reads support a single byte range. A stale asset, checksum, scene version, or audio version returns **409**.

Approval must repeat the exact scene version plus every current boundary asset version and checksum:

```json
{
  "scene_version": 1,
  "assets": [
    { "asset_id": "scene_1_shot_1_start", "version": 1, "sha256": "<sha256>" },
    { "asset_id": "scene_1_shot_1_end",   "version": 1, "sha256": "<sha256>" }
  ],
  "audio_version": null
}
```

---

## Testing

```bash
# Backend — unit + integration (fakes; no provider spend)
cd backend && pytest

# Video service
cd microservices/video && .venv/bin/python -m pytest

# Character service
cd microservices/character && python -m pytest

# End-to-end curl smoke
export CLERK_SESSION_TOKEN='eyJ...'
cd backend && ./scripts/curl_e2e.sh
```

**Covered:** one-request autopilot delivery, every creative approval, two-stage character references, checksum-bound world references, per-scene audio, exact-version keyframe regeneration, forced provider failure + scene retry, authenticated asset downloads, and final MP4 probes for H.264, AAC, 1920×1080, 24 fps, and exact duration. The production room is browser-tested at desktop, tablet, and mobile widths.

**Not covered:** aesthetic quality or availability of any external model. Contract tests prove orchestration. A publication-quality master cannot be truthfully certified until the deployed character, video, and audio services are connected and one paid staging run is reviewed for identity fidelity, temporal stability, dialogue sync, mix, cost, and retry behaviour.

The opt-in paid staging test:

```bash
RUN_VIDEO_INTEGRATION=1 VIDEO_APP_URL="$VIDEO_APP_URL" \
DATABRICKS_TOKEN="$DATABRICKS_TOKEN" \
VIDEO_INTEGRATION_REQUEST=/abs/path/staging-request.json \
  .venv/bin/python -m pytest -m integration
```

It stops at generated approval images by default; `VIDEO_INTEGRATION_APPROVE_FIRST_SCENE=1` incurs a real generation charge.

---

## Deployment

**Frontend** — Vercel project `apollo7ai`, connected to this repository with `frontend` as its root directory. A push to `main` deploys to production and any other branch gets a preview; a build with type or lint errors is not published. [`deploy-frontend.yml`](.github/workflows/deploy-frontend.yml) runs the lint and type checks and waits until Vercel has published the commit; it does not deploy anything itself. The Clerk keys and `NEXT_PUBLIC_API_URL` (the backend address, fixed at build time) are set in the Vercel project. The backend must list the site in `CORS_ORIGINS` and `CLERK_AUTHORIZED_PARTIES`.

**Backend** — Render web service `apollo7ai-backend`, built from `backend/Dockerfile`, with a Supabase Postgres database. A push to `main` that changes `backend/` runs [`deploy-backend.yml`](.github/workflows/deploy-backend.yml): it tests the backend, starts the Render deploy through the `RENDER_DEPLOY_HOOK_URL` secret, and waits until the new commit is live. Database migrations run on start. Settings and keys live in the Render service. The backend signs in to the Databricks services as the `orpheus-backend` service principal (its secret expires 2027-12-31). Without `REDIS_URL`, background jobs run inside the web process; to use Redis, also run a worker with `arq app.workers.story_tasks.WorkerSettings`.

**Automatic deploy** — a push to `main` that touches `microservices/` runs [`deploy-microservices.yml`](.github/workflows/deploy-microservices.yml): it tests all three services, then deploys them one after another to the `dev` target as the `orpheus-deployer` service principal. You can also start it from the Actions tab. It needs the repository variable `DATABRICKS_CLIENT_ID` and the secret `DATABRICKS_CLIENT_SECRET` (expires 2027-12-31). A change that would delete a schema or volume fails instead of deleting data. Provider keys live in Databricks secret scopes and are not touched. Avoid deploying `dev` by hand under your own account: `orpheus-deployer` owns those resources.

**Character / Video / Audio services** — Databricks Asset Bundles (Apps + serverless Lakeflow Jobs + Unity Catalog Volumes + Delta):

```bash
cd microservices/video
databricks bundle validate --strict -t dev \
  --var worker_service_principal_name=<worker-app-id> \
  --var trusted_backend_service_principal_name=<backend-app-id> \
  --var deployment_service_principal_name=<deployer-app-id> \
  --var app_service_principal_name=<video-app-id> \
  --var provider_proxy_url=<private-video-app-url>
databricks bundle deploy -t dev  # same --var set
databricks bundle run -t dev video_schema_bootstrap
databricks bundle run -t dev video_app
```

Lakeflow workers receive an App-audience token and a narrow proxy token — never LLM or ElevenLabs credentials. The App is the only provider egress point, and its internal provider routes are omitted from OpenAPI. An hourly cost reconciler joins recorded Lakeflow run IDs to `system.billing.usage` / `list_prices` and writes list-price cost back into the immutable workflow state (paused in dev, enabled in prod).

### Production checklist

- [ ] `APP_ENV=production`
- [ ] `CLERK_SECRET_KEY` set; `CLERK_AUTHORIZED_PARTIES` matches real frontend origins
- [ ] `CLERK_JWT_KEY` (PEM) set for networkless verification
- [ ] Strong `MEDIA_WEBHOOK_SECRET` — unsigned webhooks are rejected in production
- [ ] Redis reachable and ≥1 ARQ worker running
- [ ] Object storage configured (masters off local disk)
- [ ] Replace any remaining `X-User-Id` hackathon path with verified Clerk JWTs mapped to internal owner UUIDs
- [ ] Re-check the Next.js / PostCSS / Sharp advisories flagged in the dependency audit before an internet-facing release

---

## Documentation index

| Doc | Contents |
|---|---|
| [`docs/CINEMATIC_SHORTS.md`](docs/CINEMATIC_SHORTS.md) | The full story-to-master spec, gates, provider compiler, required credentials, verification status |
| [`backend/README.md`](backend/README.md) | Backend setup, Clerk auth, full route table, integration guides |
| [`backend/OrpheusAI Backend Spec.md`](backend/OrpheusAI%20Backend%20Spec.md) | Deep architecture |
| [`frontend/docs/prd.md`](frontend/docs/prd.md) | Product requirements |
| [`frontend/docs/graphic-style-guide.md`](frontend/docs/graphic-style-guide.md) | Colosseum Arena × Retro-Futurist Yellow visual system |
| [`microservices/video/README.md`](microservices/video/README.md) | Video service contract, approval snapshots, model policy |
| [`microservices/character/README.md`](microservices/character/README.md) | Character normalization + angle grid |
| [`microservices/audio/README.md`](microservices/audio/README.md) | ElevenLabs dialogue/music service |
| [`microservices/SCENE_VIDEO_PIPELINE.md`](microservices/SCENE_VIDEO_PIPELINE.md) | Why scenes need visual state, not just narrative meaning |

---

## Security notes

- Provider keys (LLM, ElevenLabs, Sarvam) live **only** in the environment or secret scope of the service that calls the provider. Never in the frontend bundle, request JSON, bundle variables, worker parameters, or smoke-client arguments.
- Rotate any key ever pasted into chat, terminal output, or source history.
- `CLERK_SECRET_KEY` must never reach the browser. Spoofable headers like `X-User-Id` are not accepted as authentication.
- Browser-visible assets always go through an authenticated service endpoint. Unity Catalog paths and credentials are never sent to the client.
- Voice cloning requires documented consent; fictional generated voices are the default.

### Provider risk

All images and video come from ElevenLabs, which hosts several underlying models. Switch between them with `ELEVENLABS_IMAGE_MODEL` and `ELEVENLABS_VIDEO_MODEL` without changing project, approval, asset, or delivery contracts. ByteDance (Seedance/Seedream) models are off for API use until ElevenLabs approves them.
