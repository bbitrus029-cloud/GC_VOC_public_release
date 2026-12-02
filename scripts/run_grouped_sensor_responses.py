"""Reproduce and check the frozen grouped sensor response summary."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.grouped_sensor_responses import GroupedResponseError, verify_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep the verified CSV at a new file path (default: temporary).")
    args, unknown = parser.parse_known_args()
    if unknown:
        parser.exit(2, "Unrecognized arguments. See --help for usage.\n")
    try:
        result = verify_summary(args.output)
    except GroupedResponseError as exc:
        parser.exit(1, f"Grouped response check failed: {exc}.\n")
    except Exception as exc:
        parser.exit(1, f"Grouped response input/output check failed ({type(exc).__name__}).\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
