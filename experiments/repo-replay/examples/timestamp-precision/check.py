"""Compare parsed event times with independently calculated datetime values."""

import sys
import traceback
from datetime import datetime, timedelta


def check() -> int:
    """Exercise multiple fraction lengths, precision boundaries and date-only input."""
    from boltons.timeutils import isoparse

    event = datetime.fromisoformat("2024-02-29T16:20:08")
    cases = [
        (event.date().isoformat(), event.replace(hour=0, minute=0, second=0)),
        (event.isoformat(), event),
    ]
    for digits, micros in [
        ("4", 400000),
        ("06", 60000),
        ("017", 17000),
        ("004701", 4701),
        ("0000019", 1),
        ("987654999", 987654),
    ]:
        cases.append(
            (f"{event.isoformat()}.{digits}", event + timedelta(microseconds=micros))
        )
    for timestamp, expected in cases:
        try:
            actual = isoparse(timestamp)
        except (ValueError, OverflowError) as exc:
            print(f"{timestamp}: failed to parse a supported event time: {exc!s}")
            return 1
        if actual != expected:
            print(
                f"{timestamp}: expected {expected.isoformat()}, got {actual.isoformat()}"
            )
            return 1
    print(
        "Event timestamps preserve microsecond precision across all input precisions."
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(check())
    except Exception:  # noqa: BLE001 — process boundary maps unexpected failures to exit 2.
        # Unanticipated exceptions are infrastructure errors, distinct from observed mismatches.
        traceback.print_exc()
        sys.exit(2)
