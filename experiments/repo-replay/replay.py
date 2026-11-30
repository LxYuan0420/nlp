"""Replay historical functional issues against an assistant or its saved patches."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from judge import DOCKER_IMAGE, evaluate
from report import write_report

SHA = re.compile(r"[0-9a-f]{40}")
CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
GIT = os.environ.get("REPLAY_GIT", "git")


def git(directory: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        [GIT, "-C", str(directory), *args],
        input=input_bytes,
        check=False,
        capture_output=True,
        timeout=60,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace").strip())
    return proc.stdout


@dataclass(frozen=True)
class Case:
    id: str
    repo: str
    base: str
    reference: str
    prompt: str
    test: str
    paths: list[str]

    @classmethod
    def load(cls, manifest: Path) -> Case:
        case = cls(**json.loads(manifest.read_text()))
        if not CASE_ID.fullmatch(case.id):
            raise ValueError("Invalid case ID")
        if not all(SHA.fullmatch(revision) for revision in [case.base, case.reference]):
            raise ValueError(f"{case.id}: pin both Git revisions to full commit SHAs")
        if not case.paths or len(set(case.paths)) != len(case.paths):
            raise ValueError("List unique editable source files for this case")
        for name in [case.test, *case.paths]:
            if (
                not name
                or Path(name).is_absolute()
                or any(part in (".", "..", ".git", "") for part in name.split("/"))
            ):
                raise ValueError(f"Invalid relative path: {name!r}")
        return case


def snapshot(repository: Path, revision: str, destination: Path) -> None:
    """Export tracked files only. Neither upstream history nor remotes are copied."""
    destination.mkdir()
    bundle = git(repository, "archive", "--format=tar", revision)
    with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
        archive.extractall(destination, filter="data")


def candidate_tree(snapshot_path: Path, paths: list[str]) -> None:
    git(snapshot_path, "init", "--quiet")
    for name in paths:
        target = snapshot_path / name
        if not target.is_file() or target.resolve() != target.absolute():
            raise ValueError(f"Expected a regular tracked file: {name}")
    git(snapshot_path, "add", "-f", "--", *paths)


def apply_saved(work: Path, patch: str, paths: list[str]) -> None:
    if not patch:
        return
    data = patch.encode()
    stats = git(work, "apply", "--numstat", "-z", "-", input_bytes=data)
    changed = [
        entry.split(b"\t", 2)[-1].decode() for entry in stats.split(b"\0") if entry
    ]
    if not changed or not set(changed).issubset(paths):
        raise ValueError("Patch touches a path outside the case's editable sources")
    git(work, "apply", "--index", "--whitespace=nowarn", "-", input_bytes=data)


def run_case(
    manifest: Path, repository: Path, saved: Path | None, timeout: int
) -> dict:
    case = Case.load(manifest)
    probe = manifest.parent / case.test
    row = {
        **asdict(case),
        "agent": "saved patch" if saved else "Codex CLI",
        "status": "error",
        "detail": "",
        "patch": "",
        "seconds": None,
        "controls": {"base": "error", "reference": "error"},
        "check_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
        "judge_image": DOCKER_IMAGE,
        "host_python": platform.python_version(),
    }
    try:
        with tempfile.TemporaryDirectory(prefix="repo-replay-") as temp:
            folder = Path(temp).resolve()
            work = folder / "base"
            reference = folder / "reference"
            snapshot(repository, case.base, work)
            snapshot(repository, case.reference, reference)
            before, after = evaluate(work, probe), evaluate(reference, probe)
            row["controls"] = {"base": before.status, "reference": after.status}
            row["control_details"] = {"base": before.detail, "reference": after.detail}
            if (before.status, after.status) != ("fail", "pass"):
                row.update(
                    status="invalid",
                    detail="Control check did not reproduce the historical failure and fix.",
                )
                return row
            candidate_tree(work, case.paths)
            if saved is not None:
                row["patch"] = (saved / f"{case.id}.patch").read_text()
                apply_saved(work, row["patch"], case.paths)
            else:
                from agent_runner import run_codex

                started = time.monotonic()
                try:
                    row["agent"] = run_codex(work, case.prompt, case.paths, timeout)
                finally:
                    row["seconds"] = round(time.monotonic() - started, 2)
                row["patch"] = git(
                    work,
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--no-color",
                    "--",
                    *case.paths,
                ).decode()
            got = evaluate(work, probe)
            row.update(status=got.status, detail=got.detail)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        row.update(status="error", detail=str(exc))
    return row


def execute() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Local clone containing both public commits",
    )
    cli.add_argument("--cases", type=Path, default=Path(__file__).parent / "examples")
    cli.add_argument("--case", action="append", help="Only run these case IDs")
    cli.add_argument(
        "--patches",
        type=Path,
        help="Replay saved <case-id>.patch files without a model call",
    )
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for results and stand-alone report",
    )
    cli.add_argument(
        "--timeout", type=int, default=240, help="Model time limit per case, seconds"
    )
    args = cli.parse_args()
    cases = sorted(args.cases.glob("*/case.json"))
    selected = set(args.case or [])
    if selected:
        cases = [p for p in cases if Case.load(p).id in selected]
        if {Case.load(p).id for p in cases} != selected:
            cli.error("Unknown case ID")
    if not cases or args.timeout < 1:
        cli.error("At least one case and a positive timeout are required")
    args.out.mkdir(parents=True, exist_ok=False)
    out_patches = args.out / "patches"
    out_patches.mkdir()
    results = []
    for manifest in cases:
        row = run_case(manifest, args.repo.resolve(), args.patches, args.timeout)
        print(f"{row['id']}: {row['status']} ({row['controls']})", flush=True)
        if row["detail"]:
            print(row["detail"], flush=True)
        results.append(row)
        (out_patches / f"{row['id']}.patch").write_text(row["patch"])
        (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        write_report(results, args.out / "index.html")
    return int(any(r["status"] != "pass" for r in results))


if __name__ == "__main__":
    raise SystemExit(execute())
