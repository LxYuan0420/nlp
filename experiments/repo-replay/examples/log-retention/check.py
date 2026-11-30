"""Check backup contents across successive rotations in a disposable directory."""

import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory


def check() -> int:
    """Compare actual files with the requested history after each rotation."""
    from boltons.fileutils import rotate_file

    for keep, name in [(3, "dispatch.log"), (1, "journal"), (2, "audit.daily.log")]:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            active = root / name
            history: list[str] = []
            for batch in range(keep + 3):
                entry = f"completed batch {batch}"
                active.write_text(entry, encoding="utf-8")
                rotate_file(active, keep=keep)
                history = [entry, *history][:keep]
                expected = {
                    f"{active.stem}.{rank}{active.suffix}": previous
                    for rank, previous in enumerate(history, start=1)
                }
                observed = {
                    path.name: path.read_text(encoding="utf-8")
                    for path in root.iterdir()
                }
                if expected != observed:
                    print(
                        f"{name} (keep={keep}), batch {batch}: expected {expected}, got {observed}"
                    )
                    return 1
    print("Rotated archives retain the requested generations and their contents.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(check())
    except Exception:  # noqa: BLE001 — process boundary maps unexpected failures to exit 2.
        # Unanticipated exceptions are infrastructure errors, distinct from observed mismatches.
        traceback.print_exc()
        sys.exit(2)
