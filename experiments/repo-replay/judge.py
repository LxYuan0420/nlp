"""Run behavioral checks against disposable snapshots with no network access."""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

CHECK_TIMEOUT = 25
MISMATCH = 71
DOCKER_IMAGE = (
    "python@sha256:a2b82f3c48559aa0a8446d9af49826b6e2b2016f4cd2afabfe6013ec53729170"
)

# Only explicit behavior mismatches count as a red control. Import errors,
# missing dependencies, setup failures and unexpected exceptions are errors.
BOOTSTRAP = """
import os, runpy, sys, traceback
sys.path.insert(0, os.getcwd())
try:
    runpy.run_path(sys.argv[1], run_name="__main__")
except AssertionError as e:
    print("Assertion failed:", e, file=sys.stderr)
    sys.exit(71)
except SystemExit as e:
    if e.code is None or e.code == 0:
        sys.exit(0)
    sys.exit(71 if e.code == 1 else 72)
except Exception:
    traceback.print_exc(limit=4)
    sys.exit(72)
"""


@dataclass(frozen=True)
class Outcome:
    status: str
    detail: str


def evaluate(tree: Path, probe: Path) -> Outcome:
    """Use a transient container with two read-only mounts and no host credentials."""
    name = "repo-replay-" + uuid.uuid4().hex
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--memory=512m",
        "--pids-limit=32",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=32m",
        "--mount",
        f"type=bind,src={tree.resolve()},dst=/project,readonly",
        "--mount",
        f"type=bind,src={probe.resolve()},dst=/check.py,readonly",
        "-w",
        "/project",
        DOCKER_IMAGE,
        "python",
        "-I",
        "-S",
        "-B",
        "-c",
        BOOTSTRAP,
        "/check.py",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=CHECK_TIMEOUT,
            text=True,
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", name], check=False, capture_output=True, timeout=15
        )
        return Outcome("error", f"Check exceeded {CHECK_TIMEOUT} seconds")
    except OSError as exc:
        return Outcome("error", str(exc))
    status = {0: "pass", MISMATCH: "fail"}.get(result.returncode, "error")
    detail = (
        result.stdout + result.stderr
    ).strip() or f"Process exit {result.returncode}"
    return Outcome(status, detail[-1600:])
