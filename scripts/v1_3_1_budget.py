"""Pre-flight budget gate for the V1.3.1 GPU pilot.

    python scripts/v1_3_1_budget.py --epoch-seconds 90 --epochs 20 \
        --hourly-rate 0.85 --startup-minutes 10 --budget 3.00

Exits non-zero if the projected run exceeds the approved budget. Values must come
from a measured GPU epoch, not from assumptions.
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch-seconds", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--hourly-rate", type=float, required=True)
    parser.add_argument("--startup-minutes", type=float, default=10.0)
    parser.add_argument(
        "--eval-overhead", type=float, default=0.1, help="fraction added for validation/eval time"
    )
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--hard-stop", type=float, default=7.0)
    args = parser.parse_args(argv)

    training_seconds = args.epochs * args.epoch_seconds * (1.0 + args.eval_overhead)
    total_hours = (args.startup_minutes * 60.0 + training_seconds) / 3600.0
    cost = total_hours * args.hourly_rate
    print(f"projected hours: {total_hours:.3f}")
    print(
        f"projected cost:  ${cost:.2f} (budget ${args.budget:.2f}, hard stop ${args.hard_stop:.2f})"
    )
    if cost > args.budget:
        print("REFUSED: projected cost exceeds the approved pilot budget")
        return 1
    if cost > args.hard_stop:
        print("REFUSED: projected cost exceeds the hard stop")
        return 1
    print("OK: within budget; record start/stop time and measured epoch time")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
