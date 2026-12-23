"""
Mock marketplace scanner.

Uses sample data from data/mock_marketplace/. The scenarios change single
values or simulate an outage, so that a price change and a failed retrieval
can be tried without a real marketplace.
"""
import json
from typing import Dict, List

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import MarketItem
from backend.monitoring.marketplace_scanner.base_scanner import (
    BaseMarketplaceScanner,
    SourceUnavailableError,
)

LISTINGS_FILE = "sample_listings.json"
SCENARIOS_FILE = "scenarios.json"


def _load_json(filename: str):
    """Read a sample file."""
    path = settings.MOCK_MARKETPLACE_DIR / filename
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SourceUnavailableError(f"Beispieldaten nicht lesbar ({path.name}): {e}") from e


def list_mock_sources() -> List[str]:
    """Names of all sources in the sample data."""
    return list(dict.fromkeys(listing["source"] for listing in _load_json(LISTINGS_FILE)))


def list_scenarios() -> Dict[str, str]:
    """Available scenarios with their labels."""
    return {name: scenario["label"] for name, scenario in _load_json(SCENARIOS_FILE).items()}


class MockMarketplaceScanner(BaseMarketplaceScanner):
    """
    Mock scanner that reads one source from the local sample files.

    Useful for testing without hitting real marketplaces.
    """

    def __init__(self, source_name: str = "mock_marketplace", scenario: str = "standard"):
        """
        Initialize mock scanner.

        Args:
            source_name: Source within the sample data
            scenario: Name of a scenario from scenarios.json
        """
        super().__init__(source_name)
        self.scenario = scenario

    def scan(self, max_items: int = 100) -> List[MarketItem]:
        """
        Scan mock marketplace data.

        Args:
            max_items: Maximum items to return

        Returns:
            List of MarketItem objects

        Raises:
            SourceUnavailableError: If the source is down in this scenario
        """
        scenario = _load_json(SCENARIOS_FILE)[self.scenario]
        if self.source_name in scenario.get("unreachable_sources", []):
            raise SourceUnavailableError("Quelle nicht erreichbar (simulierter Ausfall)")

        overrides = scenario.get("overrides", {})
        items = []

        for listing in _load_json(LISTINGS_FILE):
            if listing["source"] != self.source_name:
                continue
            if len(items) >= max_items:
                break

            listing = {**listing, **overrides.get(listing["id"], {})}
            items.append(MarketItem(
                source=self.source_name,
                external_id=listing["id"],
                data_origin="demo",
                url=listing["url"],
                title=listing["title"],
                description=listing.get("description"),
                price=listing["price"],
                price_type="auction_unspecified" if "auction_date" in listing else "asking",
                currency=listing.get("currency", "EUR"),
                seller=listing.get("seller"),
                location=listing.get("location"),
                image_urls=listing.get("image_urls", []),
                # Taken from the sample file, no image was checked
                is_artwork=listing.get("potential_artwork", False)
            ))

        log.info(f"Found {len(items)} items in {self.source_name}")
        return items
