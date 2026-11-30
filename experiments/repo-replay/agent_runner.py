"""Run one bounded repair attempt through an existing ChatGPT-authenticated Codex CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

MAX_CONTEXT_BYTES = 512_000
MAX_RESPONSE_BYTES = 128_000
MAX_EDITS = 48
LOGIN_TIMEOUT = 15
DEFAULT_MODEL = "gpt-6.2-sol"
# No interactive tool use is part of this experiment. Reject tool events as a
# second check in case a CLI installation exposes additional managed tools.
TEXT_EVENTS = {"agent_message", "reasoning"}
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "hooks",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "browser_use_external",
    "view_image",
)
EDIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["edits"],
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "old", "new"],
                "properties": {
                    key: {"type": "string"} for key in ("path", "old", "new")
                },
            },
        }
    },
}


def _source_bundle(work: Path, paths: list[str]) -> dict[str, str]:
    """Collect only explicitly selected, UTF-8 regular files in this snapshot."""
    root = work.resolve(strict=True)
    sources: dict[str, str] = {}
    total = 0
    if not paths:
        raise ValueError("Select at least one relative source path for Codex")
    for name in paths:
        relative = Path(name)
        path = root / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or ".git" in relative.parts
            or path.resolve() != path
            or not path.is_file()
        ):
            raise ValueError(f"Invalid source file: {name}")
        if name in sources:
            raise ValueError(f"Duplicate source file: {name}")
        total += path.stat().st_size
        if total > MAX_CONTEXT_BYTES:
            raise ValueError(
                f"Selected files exceed the {MAX_CONTEXT_BYTES:,}-byte context limit"
            )
        sources[name] = path.read_bytes().decode("utf-8")
    return sources


def _replacements(payload: object, sources: dict[str, str]) -> dict[str, str]:
    """Apply ordered, unique literal replacements in memory before any disk writes."""
    if not isinstance(payload, dict) or set(payload) != {"edits"}:
        raise ValueError("Unexpected response; Codex must return an edits object")
    edits = payload["edits"]
    if not isinstance(edits, list) or len(edits) > MAX_EDITS:
        raise ValueError(f"Codex must return an array of up to {MAX_EDITS} edits")
    updated = sources.copy()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"path", "old", "new"}:
            raise ValueError("Codex returned an invalid edit")
        if not all(isinstance(value, str) for value in edit.values()):
            raise ValueError("Edit field values must be strings")
        name, old, new = edit["path"], edit["old"], edit["new"]
        if name not in sources:
            raise ValueError(f"Codex proposed editing an unselected path: {name}")
        if not old or updated[name].count(old) != 1:
            raise ValueError(f"Edit does not identify a unique source span in {name}")
        updated[name] = updated[name].replace(old, new, 1)
    return {name: value for name, value in updated.items() if value != sources[name]}


def _validate_events(events: list[dict]) -> None:
    """Reject tool actions anywhere and accept CLI configuration notices before a turn."""
    started = completed = False
    for event in events:
        kind = event.get("type")
        if kind == "turn.started":
            if started:
                raise RuntimeError("Invalid trial: more than one Codex turn")
            started = True
        elif kind == "turn.completed":
            if not started or completed:
                raise RuntimeError("Invalid trial: unexpected Codex turn boundary")
            completed = True
        elif "item" in event:
            item = event["item"]
            item_type = item.get("type")
            # CLI 0.170 emits an error item for a configuration-policy notice
            # at startup, even on successful turns that invoke no tools.
            if not started and kind == "item.completed" and item_type == "error":
                message = str(item.get("message", "")).lower()
                if "config" in message and "policy" in message:
                    continue
            if item_type not in TEXT_EVENTS:
                safe_type = (
                    item_type
                    if isinstance(item_type, str)
                    and re.fullmatch(r"[a-z_]{1,48}", item_type)
                    else "unknown"
                )
                raise RuntimeError(
                    f"Invalid trial: unexpected Codex item ({safe_type})"
                )
        elif kind in {"turn.failed", "error"}:
            raise RuntimeError("Codex reported a failed turn")
    if not completed:
        raise RuntimeError("Codex did not report a completed turn")


def run_codex(work: Path, prompt: str, paths: list[str], timeout: int) -> str:
    """Run from an empty workspace and apply edits only to the disposable source snapshot.

    Requires a CLI supporting --ignore-user-config, --ephemeral and --output-schema.
    Only the problem text and selected file contents are sent as benchmark input.
    """
    binary = shutil.which(os.environ.get("REPO_REPLAY_CODEX", "codex"))
    if binary is None:
        raise RuntimeError("Codex CLI missing; install it or set REPO_REPLAY_CODEX")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    sources = _source_bundle(work, paths)
    # In particular do not inherit OPENAI_API_KEY or custom provider endpoints.
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "LC_ALL", "CODEX_HOME", "SYSTEMROOT")
        if k in os.environ
    }
    task = (
        "Fix the reported behavior using only the supplied source files. Do not call tools. "
        "Return JSON in the specified schema. Each edit names a supplied relative path, a unique "
        "nonempty verbatim old substring and its replacement new substring. Edits are applied in "
        "array order. Preserve unrelated behavior. If no edit is appropriate return an empty list.\n"
        + json.dumps({"problem": prompt, "files": sources}, ensure_ascii=False)
    )
    with tempfile.TemporaryDirectory(prefix="repo-replay-codex-") as directory:
        scratch = Path(directory)
        with_auth = subprocess.run(
            [binary, "login", "status"],
            cwd=scratch,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=LOGIN_TIMEOUT,
        )
        if (
            with_auth.returncode
            or "logged in using chatgpt"
            not in (with_auth.stdout + with_auth.stderr).lower()
        ):
            raise RuntimeError("Run 'codex login' with ChatGPT to enable this runner")
        version_text = subprocess.run(
            [binary, "--version"],
            cwd=scratch,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=LOGIN_TIMEOUT,
        ).stdout.strip()
        version = re.fullmatch(
            r"codex-cli ([0-9]+(?:\.[0-9]+)+(?:[-+.][\w.-]+)?)", version_text
        )
        if version is None:
            raise RuntimeError("Could not identify the installed Codex CLI version")
        model = os.environ.get("REPO_REPLAY_MODEL", DEFAULT_MODEL)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", model):
            raise ValueError("REPO_REPLAY_MODEL must name a valid Codex model")
        schema = scratch / "edits.schema.json"
        schema.write_text(json.dumps(EDIT_SCHEMA), encoding="utf-8")
        output = scratch / "edits.json"
        cmd = [
            binary,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--model",
            model,
            "--output-schema",
            str(schema),
            "--output-last-message",
            str(output),
            "-c",
            'approval_policy="never"',
            "-c",
            'forced_login_method="chatgpt"',
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
        ]
        for feature in DISABLED_FEATURES:
            cmd.extend(["--disable", feature])
        cmd.append("-")
        try:
            result = subprocess.run(
                cmd,
                cwd=scratch,
                env=env,
                input=task,
                text=True,
                capture_output=True,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Codex timed out after {timeout} seconds") from exc
        events = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith("{")
        ]
        if result.returncode or not output.is_file():
            # Never persist raw CLI stderr, which can contain account/host details.
            raise RuntimeError(
                f"Codex could not produce an answer (exit {result.returncode}); check CLI compatibility, sign-in, quota and connectivity"
            )
        _validate_events(events)
        if output.stat().st_size > MAX_RESPONSE_BYTES:
            raise ValueError("Codex response exceeds the size limit")
        updates = _replacements(json.loads(output.read_text(encoding="utf-8")), sources)
        for name, value in updates.items():
            (work / name).write_bytes(value.encode("utf-8"))
        return f"Codex CLI {version.group(1)} ({model})"
