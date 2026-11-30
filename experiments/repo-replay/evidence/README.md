# Recorded pilot

On 1 December 2026, Repo Replay gave Codex CLI 0.170.0 with gpt-6.2-sol two written problem descriptions and one pre-fix source file per problem. The runner supplied neither the reference fix nor the independent check in the model input.

| Case | Original | Historical fix | Codex patch | Agent wall time |
| --- | --- | --- | --- | --- |
| Log rotation | Failed | Passed | Passed | 10.31 s |
| Timestamp precision | Failed | Passed | Passed | 13.29 s |

[Model attempts](results.json) · [Actual patches](patches/) · [Fresh replay without model calls](reproduced.json) · [Handmade partial fix result](partial.json)

The two Codex patches each passed a fresh replay. A separate handmade patch handled three-digit milliseconds but failed a one-digit fraction. The partial fix is a negative control, excluded from the model result.

During development, the first sandbox implementation failed to start Python on this machine. The released runner uses the pinned Docker image. The first pair of CLI calls on Docker completed but the tool rejected the records after misclassifying a pre-turn configuration notice. The published pair was generated after correcting that parser. The issue prompts and behavior checks stayed fixed. These times describe the recorded agent calls only.

## Upstream provenance

The original bug fixes predate Repo Replay. For log rotation, [oyeong011 proposed a fix in #483](https://github.com/mahmoud/boltons/pull/483) and [mahmoud landed the repair in #610](https://github.com/mahmoud/boltons/pull/610). For timestamp precision, [santhreal proposed a fix in #431](https://github.com/mahmoud/boltons/pull/431) and [mahmoud landed the repair in #443](https://github.com/mahmoud/boltons/pull/443). The new patches here were generated for this replay and evaluated locally.
