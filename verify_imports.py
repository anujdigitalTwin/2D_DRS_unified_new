"""
Fast pre-flight check for build.bat's --nofollow-import-to exclusions.

Nuitka's --nofollow-import-to=X means "compile a stub for module X that raises
ImportError if anything actually tries to import it at runtime". That failure
mode only ever surfaces after a 2-3 hour build + an exe launch. This script
reproduces the same failure in seconds by installing an import hook that blocks
the same module names inside your normal venv, then imports app.py exactly the
way uvicorn does in production.

Usage:
    .venv\\Scripts\\python verify_imports.py

Run this before every build.bat. If it passes, the build will not fail with
an "actively excluded from Nuitka compilation" ImportError for any code path
that this import actually exercises (module-level imports only -- it does NOT
exercise lazy imports inside function bodies, e.g. pre_load_model()'s deferred
tensorflow import. Those still need a real run of the exe to confirm).
"""
import fnmatch
import re
import sys
import pathlib


def load_excluded_patterns(build_bat_path: pathlib.Path) -> list[str]:
    text = build_bat_path.read_text(encoding="utf-8")
    return re.findall(r"--nofollow-import-to=(\S+?)\s*\^", text)


class _ExcludedLoader:
    """Loader whose exec_module raises -- mirrors Nuitka's excluded-module stub,
    which only raises when something actually imports/executes the module body,
    not when code merely probes for its existence via importlib.util.find_spec."""

    def __init__(self, name: str, pattern: str):
        self.name = name
        self.pattern = pattern

    def create_module(self, spec):
        return None  # use default module creation

    def exec_module(self, module):
        raise ImportError(
            f"[simulated Nuitka exclusion] Module '{self.name}' was actively "
            f"excluded from Nuitka compilation by --nofollow-import-to={self.pattern}"
        )


class BlockExcludedModules:
    """Meta-path finder that mimics Nuitka's --nofollow-import-to at import time."""

    def __init__(self, patterns: list[str]):
        self.patterns = patterns

    def _matches(self, name: str) -> str | None:
        for pattern in self.patterns:
            if "*" in pattern:
                if fnmatch.fnmatch(name, pattern):
                    return pattern
            elif name == pattern or name.startswith(pattern + "."):
                return pattern
        return None

    def find_module(self, name, path=None):
        # Legacy hook (Python <3.4 API) -- not used, but required by some loaders
        return None

    def find_spec(self, name, path, target=None):
        matched = self._matches(name)
        if matched is None:
            return None
        import importlib.machinery
        return importlib.machinery.ModuleSpec(name, _ExcludedLoader(name, matched))


def main() -> int:
    repo_root = pathlib.Path(__file__).parent.resolve()
    sys.path.insert(0, str(repo_root))

    patterns = load_excluded_patterns(repo_root / "build.bat")
    print(f"Simulating {len(patterns)} Nuitka exclusion(s): {patterns}")

    sys.meta_path.insert(0, BlockExcludedModules(patterns))

    # Match the env app.py expects at import time (mirrors what start_drs.py writes).
    import os
    os.environ.setdefault("MODEL_VERSION", "v5_openvino")
    os.environ.setdefault(
        "STUMP_DETECTION_MODEL_PATH",
        r"C:\Program Files\EdgePlay\agent\edgeplay-cloud\models\available\stump_detection-1.0.1",
    )

    try:
        import app  # noqa: F401  -- exercises every module-level import app.py makes
    except ImportError as exc:
        print(f"\nFAIL: {exc}")
        import traceback
        traceback.print_exc()
        return 1

    print("\nOK: app.py imports cleanly under the current build.bat exclusion list.")
    print("Reminder: this only checks module-level imports, not lazy imports inside")
    print("function bodies (e.g. pre_load_model's deferred tensorflow import) or")
    print("runtime branches gated on env vars not set above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
