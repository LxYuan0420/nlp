# Repo Replay

Evaluate Codex on a bug your engineering team has already fixed. Give it the original problem and selected source files. Inspect its patch and check whether it restores the behavior that mattered to the user.

[Open the public run](https://huggingface.co/spaces/lxyuan/repo-replay) · [Inspect the recorded evidence](evidence/) · [Try a deliberately incomplete fix](fixtures/partial/)

The included cases come from two real fixes in [boltons](https://github.com/mahmoud/boltons). One fixes broken log retention. The other fixes fractional-second parsing. Each case pins the original and fixed commits. Its independently written behavioral test must fail on the original and pass on the upstream fix before a model attempt can count.

**Pilot result.** Codex produced patches that passed both case checks. Both passed again from fresh snapshots. The same evaluator rejected a handmade patch that fixed three-digit milliseconds but mishandled one-digit fractions. [See the run record](evidence/README.md).

## Reproduce the public run

Use Python 3.12+, Git and a running Docker Engine with access to the checkout and temporary directory. From the root of this repository:

```sh
cd experiments/repo-replay
git clone https://github.com/mahmoud/boltons.git /tmp/boltons-replay
docker pull python@sha256:a2b82f3c48559aa0a8446d9af49826b6e2b2016f4cd2afabfe6013ec53729170
python3 replay.py --repo /tmp/boltons-replay --patches evidence/patches --out runs/reproduced
```

Open `runs/reproduced/index.html`. This checks the recorded patches again and makes zero model calls. Each run uses a new output directory so previous evidence stays intact.

To generate fresh edits using the installed Codex CLI and an existing ChatGPT login:

```sh
codex login status
python3 replay.py --repo /tmp/boltons-replay --out runs/live-01
```

The live path sends the case prompt and the explicitly listed source files to Codex. Use code authorized for that use. The runner specifies its model, starts in an empty directory, disables tools, and applies only uniquely matching edits in allowed files. Separate Docker containers execute the checks with read-only mounts, a writable temporary directory, no network, and a pinned Python image. No API key or inference service is needed for the published report or saved-patch replay.

## Try a patch that looks plausible

```sh
python3 replay.py --repo /tmp/boltons-replay --case timestamp-precision \
  --patches fixtures/partial --out runs/partial
```

The included handmade patch parses `.017` as 17 milliseconds. It parses `.4` as four microseconds. This run should exit 1 and show the expected and actual times in its report. A failure during setup gets a separate error status.

## Bring a case from your own repository

Copy an example directory into a new case collection. Set the following fields in `case.json`:

| Field | Value |
| --- | --- |
| `id`, `repo` | Unique case ID and the upstream repository URL |
| `base`, `reference` | Full Git SHAs before and after the known fix |
| `prompt` | An issue description written from the user's perspective |
| `paths` | UTF-8 source files the model may read and change |
| `test` | Relative path to a separate Python behavior check |

Write a small standard-library check. Return 0 for correct behavior, 1 for an observed mismatch, or 2 for an unexpected test or environment error. An assertion failure also counts as a mismatch. Run `python3 replay.py --repo /path/to/clone --cases /path/to/collection --out runs/my-team-01`. The two example prompts were written for this replay from the historical symptoms.

## Reading the evidence

The report shows the original failure, upstream result, candidate diff, model and agent wall time. A passing case means the patch met that case's check. File selection is supplied and the reference histories are public, so prior model exposure is possible. The pilot measures bounded repairs on two selected tasks. Claims about developer time savings need comparable human measurements.

Repo Replay is licensed under Apache-2.0. The excerpts in the sample diffs come from boltons under its [BSD license](THIRD_PARTY_LICENSE.txt).
