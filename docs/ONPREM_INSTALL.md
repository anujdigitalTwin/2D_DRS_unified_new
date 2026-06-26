# On-Prem Installation Guide — 2D DRS Inference Engine

This guide covers installing and running the 2D DRS (stump detection / ball
tracking) inference engine on a customer's on-prem Windows machine, and how
it talks to the **EdgePlay Windows Agent** (`ep-windows-agent`) running on
the same box.

It is written for anyone doing the install — no prior familiarity with this
repo assumed.

---

## 1. How the pieces fit together

There are two separate processes on the on-prem machine:

```
┌─────────────────────────┐        HTTP (localhost:9090)        ┌──────────────────────────┐
│   EdgePlay Windows Agent │ <─────────────────────────────────> │  edgeplay-inference.exe   │
│   (ep-windows-agent)     │   /health  /model  /config          │  (this repo, compiled)    │
│                          │ ───────────────────────────────────>│                            │
│ - talks to EdgePlay cloud│   serves these endpoints             │  - polls the agent on boot │
│ - downloads/activates    │                                      │  - writes .env from agent  │
│   model packages         │                                      │    response                │
│ - syncs cloud config     │                                      │  - then serves its own API │
└─────────────────────────┘                                      │    on 0.0.0.0:8000          │
                                                                   └──────────────────────────┘
```

- The **agent** is a separate, pre-installed Windows service. It is
  responsible for cloud connectivity, downloading model packages, and
  syncing engine configuration down from EdgePlay cloud. **This repo does
  not install or manage the agent** — it only consumes the agent's local
  HTTP API.
- This repo builds into a single executable, **`edgeplay-inference.exe`**,
  whose entry point is [`start_drs.py`](../start_drs.py). On launch it talks
  to the agent over `http://127.0.0.1:9090`, waits for everything it needs,
  writes a `.env` file, then starts the actual inference HTTP server
  (FastAPI app in [`app.py`](../app.py)) on `0.0.0.0:8000`.

If the agent isn't installed, isn't running, or hasn't yet activated the
required models, `edgeplay-inference.exe` will sit there waiting (with
timeouts — see §4) rather than starting in a broken state.

---

## 2. Prerequisites

| Requirement | Notes |
|---|---|
| Windows machine | Nuitka build targets Windows; the exe is Windows-only. |
| EdgePlay Windows Agent installed & running | Must expose `http://127.0.0.1:9090` with `/health`, `/model`, `/config`. Installed separately — see the agent's own install docs. |
| Agent has activated **both** model packages | `stump-detection` and `ball-tracking`. The agent downloads these from EdgePlay cloud; first-time downloads can take a while (engine allows up to 10 minutes — §4). |
| Network/firewall | Only `127.0.0.1:9090` (agent, inbound to itself) and `0.0.0.0:8000` (this engine's API, for whoever consumes it) need to be reachable locally. No outbound internet access is required by the engine itself — the agent handles cloud connectivity. |
| Build machine only (not needed on the install target) | Python 3.12, the project `.venv`, and Nuitka — only required where you *build* `edgeplay-inference.exe`. The install target just needs the resulting `dist\edgeplay-inference.dist\` folder. |

---

## 3. Building the executable

Done once per release, on a dev/build machine (not the customer's on-prem box):

```bat
build.bat
```

This:
1. Activates `.venv` and runs `verify_imports.py` as a fast preflight check
   (catches Nuitka import-exclusion bugs in seconds instead of after a 2-3
   hour compile).
2. Runs Nuitka in `--standalone` mode against `start_drs.py` (not `app.py`
   directly — `start_drs.py` is the real entry point that talks to the agent
   first, then launches the FastAPI app in-process).
3. Produces `dist\edgeplay-inference.dist\edgeplay-inference.exe`.

To install on a customer machine, copy the entire
`dist\edgeplay-inference.dist\` folder (not just the .exe — it contains the
bundled Python runtime, dependencies, `log_config.yaml`, and `images/`) to
the target machine, e.g. under `C:\Program Files\EdgePlay\agent\...` or
wherever your deployment convention places it.

---

## 4. What happens when `edgeplay-inference.exe` starts

Source of truth: [`start_drs.py`](../start_drs.py). Six stages, in order,
all logged to console and to
`C:\ProgramData\EdgePlay\logs\inference.log` (rotating, 10 MB × 5 backups;
override the directory with the `EDGEPLAY_LOG_DIR` env var):

1. **Wait for agent health** — polls `GET http://127.0.0.1:9090/health`
   every 2s, expecting `{"status": "ok"}`. Gives up after **60s** and exits
   with an error telling you to check that `ep-windows-agent` is running.

2. **Wait for model packages** — polls `GET http://127.0.0.1:9090/model`
   every 5s, expecting a JSON object containing both a `"stump-detection"`
   and a `"ball-tracking"` key (each with a `"path"` pointing at the local
   directory the agent downloaded that model into). Logs progress every 30s.
   Gives up after **10 minutes** (first-time downloads can be large).

3. **Fetch runtime config** — polls `GET http://127.0.0.1:9090/config`
   every 3s, expecting a JSON object with a `"drsengineconfig"` key — a flat
   dict of `UPPERCASE_SNAKE_CASE` env vars that EdgePlay cloud has pushed
   down to the agent (things like `CONF_THRESH`, `IOU_THRESH`,
   `MODEL_VERSION`, and the auth-server credentials described in §6). Gives
   up after **60s**.

4. **Resolve model file paths** — inside each model directory reported by
   the agent, picks the actual model file (ignoring `metadata.json`,
   `checksum.sha256`, `signature.sig`). If a directory has multiple
   artifacts (e.g. OpenVINO's `.xml` + `.bin` pair), it prefers the `.xml`
   file as the path it records. Exits if a directory is missing or has no
   artifact.

5. **Write `.env`** — writes a `.env` file next to the exe, seeded from the
   agent's `drsengineconfig`, with three keys force-overridden to the
   *local, absolute* paths resolved in stage 4: `MODEL_PATH`,
   `STUMP_DETECTION_MODEL_PATH` (directory; `app.py` appends
   `stump_detection.pt` itself), and `BALL_TRACKING_MODEL_PATH`. These are
   also exported directly into the process environment, so the app picks
   them up even if the `.env` write fails (e.g. read-only install
   directory — that failure is logged as a warning, not fatal).

6. **Launch uvicorn in-process** — starts the FastAPI app (`app:app`) on
   `0.0.0.0:8000`, using `log_config.yaml` if present next to the exe.

If any stage 1–4 step times out, the process exits with a non-zero code and
a log line telling you what to check — it will not fall back to serving
with stale/missing models.

---

## 5. The inference API (once running)

Once started, the engine serves on `http://<host>:8000`:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check; returns the resolved model path. |
| `/auth-server/health` | GET | Verifies this engine can reach the external Auth Server using its service credentials (see §6). |
| `/predict/image` | POST | Stump detection on an uploaded image; returns an annotated JPEG. |
| `/predict/json` | POST | Stump detection; returns boxes/confidences as JSON (optionally with base64 image). |
| `/balltracking` | POST | Ball-tracking pipeline on an uploaded replay video + stump image. |
| `/upload`, `/load_video_from_path`, `/ws`, `/dataframe` | — | Annotation-tool endpoints used by the review/labeling UI, not part of the core detection flow. |

`/health` returning 200 is the right check for "is the engine up" — point
any monitoring/orchestration at it.

---

## 6. Service-to-service auth (Auth Server)

The engine itself acts as an OAuth2 client-credentials client against an
external **Auth Server**. This is wired up in `app.py`'s startup
(`lifespan`) via the `service_auth` package, and it is **required, not
optional**: if the relevant env vars are missing, the app will fail at
startup. These must come through in the agent's `drsengineconfig` (§4,
stage 3) — there is nothing to set manually on the box unless you're
running the engine standalone for testing.

| Env var | Required | Purpose |
|---|---|---|
| `AUTH_SERVER_BASE_URL` | yes | Base URL of the Auth Server, e.g. `https://auth.example.com`. |
| `SERVICE_CLIENT_ID` | yes | This engine's OAuth client ID. |
| `SERVICE_CLIENT_SECRET` | yes | This engine's OAuth client secret. |
| `SERVICE_TOKEN_REFRESH_SKEW_SECONDS` | no (default `300`) | How early to refresh the token before it expires. |
| `OAUTH_GRANT_TYPE` | no (default `client_credentials`) | OAuth grant type. |

Token flow: on first use, the engine POSTs client-credentials to
`{AUTH_SERVER_BASE_URL}/api/oauth/token`, holds the resulting bearer token
in memory only (never written to disk), and auto-refreshes it before expiry.
If a protected call gets a 401, it refreshes once and retries.

Use `GET /health → /auth-server/health` to confirm this is wired up
correctly on a new install — a 502 there means either the Auth Server is
unreachable or the credentials are wrong.

---

## 7. Local data & directories on the install machine

| Path | Set by | Purpose |
|---|---|---|
| `C:\ProgramData\EdgePlay\logs\inference.log` | `EDGEPLAY_LOG_DIR` (default shown) | Engine's rotating log file. |
| `<install dir>\.env` | written by `start_drs.py` on every boot | Full resolved config for the FastAPI app; safe to inspect for troubleshooting, but don't hand-edit — it's regenerated on every restart. |
| `DATA_ROOT` (env var, default `.\data` next to the exe) | agent's `drsengineconfig`, or default | Root for ball-tracking request artifacts (`{DATA_ROOT}\balltracking\<uuid>\...`: uploaded replay, stump frame, output video, payload). Uploaded to Backblaze B2 after each request completes. |
| Model directories reported by the agent's `/model` response | agent | Read-only as far as this engine is concerned — it never writes into them. |

---

## 8. Troubleshooting checklist

- **Engine never gets past "waiting for EdgePlay Agent"** → confirm
  `ep-windows-agent` is installed and running, and that
  `http://127.0.0.1:9090/health` returns `{"status":"ok"}` from a browser
  or `curl` on the same machine.
- **Engine times out "waiting for models"** → check the agent's own logs
  for download/activation errors; confirm the EdgePlay cloud account this
  machine is bound to actually has `stump-detection` and `ball-tracking`
  model packages assigned to it.
- **Engine times out "fetching runtime config"** → the agent's `/config`
  endpoint isn't returning a `drsengineconfig` key yet; this usually means
  cloud config hasn't synced to the agent yet — check agent logs.
- **`/auth-server/health` returns 502** → check `AUTH_SERVER_BASE_URL`,
  `SERVICE_CLIENT_ID`, `SERVICE_CLIENT_SECRET` as written into
  `<install dir>\.env` (these come from the agent's `drsengineconfig`, not
  something you set locally) and confirm the Auth Server itself is
  reachable from this machine.
- **Need to see exactly what config the engine resolved** → read
  `<install dir>\.env` after a boot; it's the literal output of stage 5 in
  §4.
