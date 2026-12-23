"""
Run a market scan from the command line.

Usage:
    python -m backend.monitoring.run_scan [--source NAME] [--scenario NAME]
"""
import argparse
import sys

from backend.core.config import settings
from backend.monitoring.scanner import (
    InvalidScanRequestError,
    MonitoringDisabledError,
    NoSourceError,
    run_monitoring_scan,
)


def main() -> int:
    """Run one scan. Returns 0 only if every source was read completely."""
    parser = argparse.ArgumentParser(description="Marktbeobachtung einmal ausführen")
    parser.add_argument("--source", action="append", help="nur diese Quelle (mehrfach möglich)")
    parser.add_argument("--scenario", default="standard", help="Demo-Szenario")
    parser.add_argument("--max-items", type=int, default=settings.MONITORING_MAX_ITEMS_PER_SCAN)
    args = parser.parse_args()

    try:
        result = run_monitoring_scan(args.source, args.max_items, args.scenario)
    except (InvalidScanRequestError, MonitoringDisabledError, NoSourceError) as e:
        print(e, file=sys.stderr)
        return 2

    print(result.model_dump_json(indent=2))
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
