"""Render a self-contained HTML report for a repository replay run."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast
from urllib.parse import urlsplit


class Controls(TypedDict):
    base: str
    reference: str


class ReplayResult(TypedDict):
    id: str
    repo: str
    base: str
    reference: str
    prompt: str
    controls: Controls
    control_details: NotRequired[Controls]
    status: Literal["pass", "fail", "error", "invalid"]
    agent: str
    seconds: float | None
    patch: str
    detail: str


STYLE = """
:root {
  color-scheme: light;
  --ink: #182729; --muted: #465b5d; --paper: #f4f4ec; --surface: #fffffa;
  --line: #c5cebf; --ok: #145e45; --bad: #943816; --warn: #815518;
  font-family: Inter, system-ui, -apple-system, sans-serif;
  background: var(--paper); color: var(--ink);
}
* { box-sizing: border-box; }
body { margin: 0; }
main { width: min(1080px, calc(100% - 40px)); margin: auto; padding: 2rem 0 4rem; }
header { display: flex; align-items: center; justify-content: space-between; gap: 1rem; border-bottom: 2px solid var(--ink); margin-bottom: 2.5rem; padding-bottom: .8rem; }
header strong { font-size: 1.1rem; letter-spacing: -.04em; }
h1, h2, p { margin: 0; }
h1 { font: 500 clamp(2.6rem, 5vw, 4.5rem)/1.03 Georgia, serif; letter-spacing: -.065em;
     max-width: 17ch; margin: .6rem 0 1rem; }
h2 { font: 500 clamp(1.4rem, 3.4vw, 2rem)/1.15 Georgia, serif; overflow-wrap: anywhere; }
.eyebrow, dt, .subhead {
  font: 600 .77rem/1.5 ui-monospace, "SFMono-Regular", monospace; letter-spacing: .025em;
}
.eyebrow { text-transform: uppercase; color: var(--ok); }
.lead { max-width: 63ch; line-height: 1.65; color: var(--muted); }
.action { font-weight: 650; font-size: .9rem; }
.control-evidence { margin-top: .8rem; }
.control-evidence h3 { font-size: .9rem; margin: .75rem 0 .15rem; }
.control-evidence pre { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 18rem; }
nav { display: flex; flex-wrap: wrap; gap: .6rem 1.25rem; margin-top: 1.5rem; }
a { color: var(--ok); text-underline-offset: .2em; overflow-wrap: anywhere; }
a:focus-visible, summary:focus-visible { outline: 3px solid #876100; outline-offset: .15rem; }
article { border: 1px solid var(--line); border-top: 3px solid var(--ink);
          padding: clamp(1.15rem, 3vw, 2.3rem); margin-top: 1.65rem; background: var(--surface); }
.casehead { display: flex; align-items: baseline; justify-content: space-between; gap: .8rem 1.5rem; flex-wrap: wrap; }
.badge { display: inline-block; font-size: .86rem; font-weight: 700; padding: .25rem .65rem;
         color: var(--ink); background: #e2e8de; border-radius: .2rem; }
.badge.pass { color: var(--ok); background: #dcebdd; }
.badge.fail { color: var(--bad); background: #f3e2d7; }
.badge.error, .badge.invalid { color: var(--warn); background: #f2ebd2; }
.prompt { line-height: 1.55; margin: .65rem 0 1.2rem; max-width: 80ch; white-space: pre-wrap; overflow-wrap: anywhere; }
dl { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; margin: 0; }
dl div { border-top: 1px solid var(--line); padding-top: .55rem; min-width: 0; }
dt { color: var(--muted); } dd { margin: .2rem 0 0; overflow-wrap: anywhere; }
.note { line-height: 1.55; margin: 1rem 0 0; color: var(--muted); overflow-wrap: anywhere; white-space: pre-wrap; }
details { border-top: 1px solid var(--line); margin-top: 1rem; padding-top: .65rem; }
summary { cursor: pointer; color: var(--ink); padding: .65rem 0; font-weight: 600; }
.meta { margin-top: .55rem; } code, pre { font: .84rem/1.55 ui-monospace, "SFMono-Regular", monospace; }
pre { max-width: 100%; margin: .65rem 0 0; padding: .9rem; background: #182729; color: #ebf0e5; overflow: auto; }
footer { color: var(--muted); max-width: 82ch; margin-top: 2rem; line-height: 1.55; }
@media (max-width: 620px) {
  main { width: calc(100% - 28px); } dl { grid-template-columns: 1fr; gap: .55rem; }
  header { margin-bottom: 1.5rem; } .casehead { align-items: flex-start; } pre { max-height: 55vh; }
}
@media print { main { width: 100%; } nav { display: none; } article { break-inside: avoid; } }
"""

LABEL = {
    "pass": "Passed",
    "fail": "Failed",
    "error": "Run error",
    "invalid": "Invalid case",
}


def _control_text(value: str) -> str:
    """Use neutral phrasing so expected failures read as valid baseline evidence."""
    return {"fail": "Check fails", "pass": "Check passes", "error": "Check error"}.get(
        value, "Unavailable"
    )


def _field(label: str, value: str) -> str:
    """Return a description-list field with dynamic content escaped."""
    return f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"


def _case(row: ReplayResult, index: int) -> str:
    """Render a recorded task and the data needed to audit its verdict."""
    status = row["status"]
    status_label = LABEL[status]
    seconds = row["seconds"]
    elapsed = "Timing unavailable" if seconds is None else f"{seconds:,.1f} s"
    controls = row["controls"]
    checks = "".join(
        (
            _field("Pre-fix control", _control_text(controls["base"])),
            _field("Historical fix control", _control_text(controls["reference"])),
            _field("Agent time", elapsed),
        )
    )
    evidence = ""
    if "control_details" in row:
        logs = row["control_details"]
        snippets = []
        for key, label in (
            ("base", "Pre-fix output"),
            ("reference", "Historical fix output"),
        ):
            output = escape(logs[key]) or "No output was recorded."
            snippets.append(f'<h3>{label}</h3><pre tabindex="0">{output}</pre>')
        evidence = (
            '<details><summary>Inspect control outputs</summary><div class="control-evidence">'
            + "".join(snippets)
            + "</div></details>"
        )
    metadata = "".join(
        (
            _field("Repository", row["repo"]),
            _field("Pre-fix commit", row["base"]),
            _field("Historical fix commit", row["reference"]),
        )
    )
    detail = f'<p class="note">{escape(row["detail"])}</p>' if row["detail"] else ""
    patch_section = (
        f'<details><summary>Inspect candidate patch</summary><pre tabindex="0"><code>{escape(row["patch"])}</code></pre></details>'
        if row["patch"]
        else '<p class="note">No candidate patch was recorded.</p>'
    )
    return f"""
<article id="case-{index}">
  <p class="eyebrow">{escape(row["agent"])}</p>
  <div class="casehead"><h2>{_title(row["id"])}</h2>
    <span class="badge {escape(status)}">{escape(status_label)}</span></div>
  <p class="prompt">{escape(row["prompt"])}</p>
  <dl>{checks}</dl>{detail}
  {patch_section}{evidence}
  <details><summary>Repository and revisions</summary><dl class="meta">{metadata}</dl></details>
</article>"""


def _title(identifier: str) -> str:
    """Display human-readable case names while preserving the manifest IDs."""
    words = identifier.replace("-", " ").replace("_", " ").strip()
    return escape(words[:1].upper() + words[1:])


def _source_link(url: str | None) -> str:
    """Limit the optional repository action to fully qualified web URLs."""
    if url is None:
        return ""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("source_url must be an absolute http or https URL")
    return f'<a class="action" href="{escape(url, quote=True)}">Run on your repo</a>'


def write_report(
    results: list[dict],
    output: Path,
    *,
    source_url: str | None = None,
    show_partial: bool = False,
) -> None:
    """Write an offline HTML summary for all attempts with an optional project link."""
    rows = cast(list[ReplayResult], results)
    total = len(rows)
    if total:
        noun = "case" if total == 1 else "cases"
        passed = sum(row["status"] == "pass" for row in rows)
        headline = f"{passed} of {total} {noun} passed."
    else:
        headline = "No replays recorded."
    cases = "".join(_case(row, n) for n, row in enumerate(rows, 1))
    links = "".join(
        f'<a href="#case-{n}">{_title(row["id"])}</a>' for n, row in enumerate(rows, 1)
    )
    example_link = (
        '<p class="note"><a href="partial.html">See why a plausible timestamp fix failed</a></p>'
        if show_partial
        else ""
    )
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Repo Replay | Experiment results</title><style>{STYLE}</style></head><body>
<main><header><strong>Repo Replay</strong>{_source_link(source_url)}</header>
<section aria-labelledby="outcome"><p class="eyebrow">Experiment results</p><h1 id="outcome">{headline}</h1>
<p class="lead">Use a fixed issue from your project to see how Codex handles the same task.
In a live replay, Codex receives the issue description and the selected files as they stood before the fix.
The runner applies its edits and checks the behavior with a test held out of the prompt.</p>{example_link}</section>
<nav aria-label="Jump to a case">{links}</nav>{cases}
<footer>These results cover the selected cases and recorded attempts. Estimating team-wide performance or time savings
requires a representative task sample and a measured human baseline.</footer></main></body></html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
