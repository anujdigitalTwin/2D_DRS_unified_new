"""
DRS Engine startup script.

Responsibilities:
  1. Wait for the EdgePlay Agent (/health) to be reachable.
  2. Wait for both model packages (stump-detection, ball-tracking) to be
     activated on the agent (/model).
  3. Fetch runtime config from the agent (/config).
  4. Resolve the actual model-file paths inside each model directory.
  5. Write a .env file in the repo root with everything the DRS engine needs.
  6. Hand off to uvicorn (os.execv — replaces this process, same PID group).
"""

import os
import sys
import time
import json
import logging
import pathlib
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("start_drs")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGENT_BASE = "http://127.0.0.1:9090"
HEALTH_URL  = f"{AGENT_BASE}/health"
MODEL_URL   = f"{AGENT_BASE}/model"
CONFIG_URL  = f"{AGENT_BASE}/config"

REQUIRED_MODELS = {"stump-detection", "ball-tracking"}

# Files that are metadata, not model artifacts
METADATA_FILES = {"metadata.json", "checksum.sha256", "signature.sig"}

# Poll intervals / timeouts
HEALTH_POLL_S  = 2
HEALTH_TIMEOUT = 60          # seconds

MODEL_POLL_S   = 5
MODEL_LOG_S    = 30          # log progress every N seconds
MODEL_TIMEOUT  = 600         # 10 minutes (first-time downloads can be large)

CONFIG_POLL_S  = 3
CONFIG_TIMEOUT = 60

# Uvicorn launch (matches Dockerfile CMD)
UVICORN_HOST    = "0.0.0.0"
UVICORN_PORT    = "8000"
UVICORN_APP     = "app:app"
UVICORN_LOGCFG  = "log_config.yaml"

# .env is placed in the same directory as this script (repo root),
# which is where load_dotenv() will find it.
REPO_ROOT = pathlib.Path(__file__).parent.resolve()
DOTENV_PATH = REPO_ROOT / ".env"

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get(url: str) -> tuple[int, dict | None]:
    """Return (status_code, parsed_json_or_None).  Never raises on HTTP errors."""
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, None
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, OSError):
        return 0, None   # connection refused / agent not up yet


# ---------------------------------------------------------------------------
# Stage 1 — health
# ---------------------------------------------------------------------------

def wait_for_health() -> None:
    log.info("Stage 1/4 — waiting for EdgePlay Agent on %s ...", HEALTH_URL)
    deadline = time.monotonic() + HEALTH_TIMEOUT
    while time.monotonic() < deadline:
        status, body = _get(HEALTH_URL)
        if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
            log.info("Agent is healthy.")
            return
        if status == 0:
            log.debug("Agent not reachable yet (connection refused), retrying ...")
        else:
            log.debug("Agent returned HTTP %d, retrying ...", status)
        time.sleep(HEALTH_POLL_S)

    log.error(
        "EdgePlay Agent did not become healthy within %d seconds. "
        "Check that the ep-windows-agent service is running.",
        HEALTH_TIMEOUT,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Stage 2 — models
# ---------------------------------------------------------------------------

def wait_for_models() -> dict:
    """Return the full /model JSON once all required model keys are present."""
    log.info(
        "Stage 2/4 — waiting for model packages %s (timeout %d min) ...",
        REQUIRED_MODELS,
        MODEL_TIMEOUT // 60,
    )
    deadline   = time.monotonic() + MODEL_TIMEOUT
    next_log   = time.monotonic() + MODEL_LOG_S

    while time.monotonic() < deadline:
        status, body = _get(MODEL_URL)

        if status == 200 and isinstance(body, dict):
            present  = set(body.keys()) & REQUIRED_MODELS
            missing  = REQUIRED_MODELS - present

            if not missing:
                log.info("All model packages activated: %s", list(body.keys()))
                return body

            # Log progress on schedule
            if time.monotonic() >= next_log:
                log.info(
                    "Waiting for models: have %s, missing %s",
                    sorted(present),
                    sorted(missing),
                )
                next_log = time.monotonic() + MODEL_LOG_S

        elif status == 404:
            if time.monotonic() >= next_log:
                log.info("No models activated yet (agent returned 404), waiting ...")
                next_log = time.monotonic() + MODEL_LOG_S

        elif status == 0:
            log.warning("Lost connection to agent while waiting for models, retrying ...")

        time.sleep(MODEL_POLL_S)

    log.error(
        "Model packages did not become ready within %d minutes. "
        "Check the EdgePlay Agent logs for download errors.",
        MODEL_TIMEOUT // 60,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Stage 3 — config
# ---------------------------------------------------------------------------

def wait_for_config() -> dict:
    log.info("Stage 3/4 — fetching runtime config from agent ...")
    deadline = time.monotonic() + CONFIG_TIMEOUT
    while time.monotonic() < deadline:
        status, body = _get(CONFIG_URL)
        if status == 200 and isinstance(body, dict):
            if "drsengineconfig" in body:
                log.info("Config received (version %s).", body.get("version", "?"))
                return body
            log.warning("/config response missing 'drsengineconfig' key, retrying ...")
        elif status == 404:
            log.debug("Config not yet synced from cloud (404), retrying ...")
        elif status == 0:
            log.warning("Lost connection to agent while fetching config, retrying ...")
        else:
            log.warning("Unexpected HTTP %d from /config, retrying ...", status)
        time.sleep(CONFIG_POLL_S)

    log.error(
        "Could not fetch config from EdgePlay Agent within %d seconds.",
        CONFIG_TIMEOUT,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Stage 4 — resolve model file paths
# ---------------------------------------------------------------------------

def resolve_model_file(model_dir: str, model_name: str) -> str:
    """
    Return the absolute path to the model artifact inside *model_dir*.

    The directory is expected to contain the model file(s) plus metadata
    files (metadata.json, checksum.sha256, signature.sig).  The model
    artifact is whichever file(s) are NOT in METADATA_FILES.
    """
    p = pathlib.Path(model_dir)
    if not p.is_dir():
        log.error(
            "Model directory for '%s' does not exist or is not a directory: %s",
            model_name, model_dir,
        )
        sys.exit(1)

    artifacts = [
        f for f in p.iterdir()
        if f.is_file() and f.name not in METADATA_FILES
    ]

    if not artifacts:
        log.error(
            "No model artifact found in '%s' for model '%s'. "
            "Directory contents: %s",
            model_dir, model_name,
            [f.name for f in p.iterdir()],
        )
        sys.exit(1)

    if len(artifacts) == 1:
        return str(artifacts[0])

    # Multiple artifacts (e.g. OpenVINO .xml + .bin).  Prefer .xml as the
    # primary descriptor; otherwise return the first one alphabetically so
    # the choice is deterministic.
    xml_files = [f for f in artifacts if f.suffix.lower() == ".xml"]
    chosen = xml_files[0] if xml_files else sorted(artifacts)[0]
    log.debug(
        "Multiple artifacts in '%s': %s — using '%s'",
        model_dir, [f.name for f in artifacts], chosen.name,
    )
    return str(chosen)


# ---------------------------------------------------------------------------
# Stage 5 — write .env
# ---------------------------------------------------------------------------

def detect_ball_tracking_model_version(ball_dir: str) -> str:
    """
    Inspect the ball-tracking model directory and return the MODEL_VERSION
    string that app.py expects.  The cloud config value cannot be trusted
    because it reflects the cloud-side model name, not the on-disk format.

    Mapping (by file extensions present in the directory):
      .xml + .bin  → v4_modified_openvino  (OpenVINO IR)
      .onnx        → v4_modified_onnx
      .keras / .h5 → v4_modified
      .pt          → yolo  (default YOLO/PyTorch path)
    """
    p = pathlib.Path(ball_dir)
    suffixes = {
        f.suffix.lower()
        for f in p.iterdir()
        if f.is_file() and f.name not in METADATA_FILES
    }

    if ".xml" in suffixes and ".bin" in suffixes:
        version = "v4_modified_openvino"
    elif ".onnx" in suffixes:
        version = "v4_modified_onnx"
    elif ".keras" in suffixes or ".h5" in suffixes:
        version = "v4_modified"
    else:
        version = "yolo"

    log.info(
        "Ball-tracking format detected: %s → MODEL_VERSION=%s",
        sorted(suffixes), version,
    )
    return version


def write_dotenv(
    drsengineconfig: dict,
    stump_dir: str,
    stump_model_file: str,
    ball_dir: str,
) -> None:
    log.info("Stage 4/4 — writing %s ...", DOTENV_PATH)

    # Start from the cloud config block (every key is already UPPERCASE_SNAKE_CASE)
    env: dict[str, str] = {k: str(v) for k, v in drsengineconfig.items()}

    # Override MODEL_PATH: the cloud value is a relative cloud-side path
    # and is meaningless on-prem.  Replace it with the absolute local path
    # to the stump-detection model file.
    env["MODEL_PATH"] = stump_model_file

    # STUMP_DETECTION_MODEL_PATH is what app.py reads as the model directory.
    # It appends "stump_detection.pt" itself, so we give it the directory.
    env["STUMP_DETECTION_MODEL_PATH"] = stump_dir

    # BALL_TRACKING_MODEL_PATH is what app.py reads as the ball-tracking
    # model directory.  The app appends the filename based on MODEL_VERSION.
    env["BALL_TRACKING_MODEL_PATH"] = ball_dir

    # Override MODEL_VERSION based on what files are actually on disk.
    # The cloud config value reflects the cloud-side model name and can't
    # be trusted to match the on-disk format.
    env["MODEL_VERSION"] = detect_ball_tracking_model_version(ball_dir)

    lines = []
    for key, value in env.items():
        # Quote values that contain spaces or special shell characters.
        needs_quotes = any(c in value for c in (' ', '\t', '"', "'", '\\', '#', '$'))
        if needs_quotes:
            escaped = value.replace('\\', '\\\\').replace('"', '\\"')
            lines.append(f'{key}="{escaped}"')
        else:
            lines.append(f"{key}={value}")

    dotenv_content = "\n".join(lines) + "\n"
    DOTENV_PATH.write_text(dotenv_content, encoding="utf-8")
    log.info("Wrote %d env vars to %s", len(env), DOTENV_PATH)


# ---------------------------------------------------------------------------
# Stage 5 — launch uvicorn
# ---------------------------------------------------------------------------

def launch_uvicorn() -> None:
    # Locate the uvicorn executable in the same Python environment.
    python_dir = pathlib.Path(sys.executable).parent
    uvicorn_exe = python_dir / "uvicorn"
    if sys.platform == "win32":
        uvicorn_exe = python_dir / "uvicorn.exe"
        if not uvicorn_exe.exists():
            uvicorn_exe = python_dir / "Scripts" / "uvicorn.exe"

    if not uvicorn_exe.exists():
        # Fall back to running as a module — always available if uvicorn is installed.
        log.info("uvicorn executable not found at %s; running via 'python -m uvicorn'", uvicorn_exe)
        argv = [
            sys.executable, "-m", "uvicorn",
            UVICORN_APP,
            "--host", UVICORN_HOST,
            "--port", UVICORN_PORT,
            "--log-config", UVICORN_LOGCFG,
        ]
        os.chdir(REPO_ROOT)
        os.execv(sys.executable, argv)
    else:
        argv = [
            str(uvicorn_exe),
            UVICORN_APP,
            "--host", UVICORN_HOST,
            "--port", UVICORN_PORT,
            "--log-config", UVICORN_LOGCFG,
        ]
        log.info("Handing off to uvicorn: %s", " ".join(argv))
        os.chdir(REPO_ROOT)
        os.execv(str(uvicorn_exe), argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("DRS Engine startup sequence beginning.")

    # 1. Agent health
    wait_for_health()

    # 2. Model packages
    model_data = wait_for_models()

    # 3. Runtime config
    config_data = wait_for_config()

    # 4. Resolve paths
    stump_dir = model_data["stump-detection"]["path"]
    ball_dir  = model_data["ball-tracking"]["path"]

    log.info("Resolving stump-detection model file in: %s", stump_dir)
    stump_model_file = resolve_model_file(stump_dir, "stump-detection")
    log.info("  -> %s", stump_model_file)

    log.info("Resolving ball-tracking model file in: %s", ball_dir)
    ball_model_file = resolve_model_file(ball_dir, "ball-tracking")
    log.info("  -> %s (directory passed to app as BALL_TRACKING_MODEL_PATH)", ball_dir)

    # 5. Write .env
    write_dotenv(
        drsengineconfig=config_data["drsengineconfig"],
        stump_dir=stump_dir,
        stump_model_file=stump_model_file,
        ball_dir=ball_dir,
    )

    # 6. Launch uvicorn (replaces this process)
    launch_uvicorn()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Interrupted, exiting.")
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("Unhandled error during startup: %s", exc, exc_info=True)
        sys.exit(1)
