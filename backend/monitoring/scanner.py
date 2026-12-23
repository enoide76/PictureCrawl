"""
Market monitoring scanner - main orchestration module.

Source adapters deliver items. Storing them, counting changes and recording
outages happens here, the same way for every source.
"""
import uuid
from typing import Dict, List, Optional

from backend.core.config import settings
from backend.core.database import db
from backend.core.logging import log
from backend.core.models import MarketScanResponse
from backend.monitoring.marketplace_scanner.base_scanner import BaseMarketplaceScanner
from backend.monitoring.marketplace_scanner.mock_scanner import (
    MockMarketplaceScanner,
    list_mock_sources,
    list_scenarios,
)


class MonitoringDisabledError(RuntimeError):
    """Monitoring is switched off in the configuration."""


class NoSourceError(RuntimeError):
    """No real source is connected."""


class InvalidScanRequestError(ValueError):
    """Unknown source or scenario."""


COUNTERS = (
    "items_read", "items_new", "items_changed", "items_unchanged", "items_failed", "artworks_found"
)


def _build_scanners(sources: Optional[List[str]], scenario: str) -> List[BaseMarketplaceScanner]:
    """Select the source adapters for a scan."""
    if not settings.MOCK_MARKETPLACES:
        raise NoSourceError(
            "Es ist noch keine echte Quelle angeschlossen. "
            "Mit MOCK_MARKETPLACES=true laufen die Beispielangebote."
        )

    available = list_mock_sources()
    unknown = [s for s in sources or [] if s not in available]
    if unknown:
        raise InvalidScanRequestError(
            f"Unbekannte Quelle: {', '.join(unknown)}. Verfügbar: {', '.join(available)}"
        )
    if scenario not in list_scenarios():
        raise InvalidScanRequestError(f"Unbekanntes Demo-Szenario: {scenario}")

    selected = list(dict.fromkeys(sources)) if sources else available
    return [MockMarketplaceScanner(source, scenario) for source in selected]


def run_monitoring_scan(
    sources: Optional[List[str]] = None,
    max_items: int = 100,
    scenario: str = "standard",
    run_key: Optional[str] = None
) -> MarketScanResponse:
    """
    Run market monitoring scan across specified sources.

    Args:
        sources: List of sources to scan (None = all enabled sources)
        max_items: Maximum items to process per source
        scenario: Demo scenario, only used with sample data
        run_key: Repeating a scan with the same key returns the stored result

    Returns:
        Counters in total and per source

    Raises:
        MonitoringDisabledError: If monitoring is switched off
        NoSourceError: If no real source is connected
        InvalidScanRequestError: If a source or scenario does not exist
    """
    if not settings.MONITORING_ENABLED:
        raise MonitoringDisabledError("Die Marktbeobachtung ist in der Konfiguration abgeschaltet.")

    scanners = _build_scanners(sources, scenario)
    run_key = run_key or uuid.uuid4().hex
    mode = "demo" if settings.MOCK_MARKETPLACES else "live"

    runs = []
    repeated = 0
    for scanner in scanners:
        earlier = db.find_scan_run(run_key, scanner.source_name)
        if earlier and earlier["status"] in ("completed", "partial"):
            runs.append(earlier)
            repeated += 1
            continue
        runs.append(_scan_source(scanner, max_items, run_key, mode, scenario))

    states = {run["status"] for run in runs}
    status = states.pop() if len(states) == 1 else "partial"
    errors = [f"{run['source']}: {run['error']}" for run in runs if run["error"]]

    response = MarketScanResponse(
        success=status == "completed",
        status=status,
        mode=mode,
        repeated=repeated == len(runs),
        items_scanned=sum(run["items_read"] for run in runs),
        **{name: sum(run[name] for run in runs) for name in COUNTERS if name != "items_read"},
        runs=runs,
        error="; ".join(errors) or None
    )
    log.info(f"Scan {status}: {response.items_scanned} read, {response.items_new} new, "
             f"{response.items_changed} changed, {response.items_failed} failed")
    return response


def _scan_source(
    scanner: BaseMarketplaceScanner, max_items: int, run_key: str, mode: str, scenario: str
) -> Dict:
    """Retrieve one source and store what was seen, including a failure."""
    run_id = db.start_scan_run(
        run_key, scanner.source_name, mode, scenario if mode == "demo" else None
    )
    counts = dict.fromkeys(COUNTERS, 0)

    try:
        items = scanner.scan(max_items)
    except Exception as e:
        # Known items stay untouched: an outage says nothing about them
        log.error(f"Retrieval from {scanner.source_name} failed: {e}")
        return db.finish_scan_run(run_id, "failed", counts, f"Abruf fehlgeschlagen: {e}")

    last_error = None
    for item in items:
        counts["items_read"] += 1
        try:
            _, change = db.record_observation(item, run_id)
            if change != "repeated":
                counts[f"items_{change}"] += 1
            counts["artworks_found"] += int(item.is_artwork)
        except Exception as e:
            counts["items_failed"] += 1
            last_error = f"Angebot nicht gespeichert ({item.url}): {e}"
            log.error(last_error)

    return db.finish_scan_run(run_id, "partial" if last_error else "completed", counts, last_error)
