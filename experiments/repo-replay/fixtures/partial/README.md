# Handwritten partial fix

`timestamp-precision.patch` is a deliberately incomplete control for the `timestamp-precision` case. It was written by the project authors for this demonstration. Codex did not produce it in a measured run.

The patch handles exactly three fractional digits. A timestamp ending in `.017` correctly produces 17,000 microseconds. A timestamp ending in `.4` still produces 4 microseconds instead of 400,000, so the full behavior check rejects the patch.
