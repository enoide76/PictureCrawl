"""
Market valuation engine for artworks.

Estimates market value based on artist, style, condition, and comparable sales.
"""
import json
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import ArtistCandidate, ConditionAnalysis, ValuationResult


OPEN_REASONS = {
    "not_analyzed": "Das Angebot wurde noch nicht analysiert.",
    "model_unavailable": "Ohne KI-Modell sind Stil und Künstler nicht bestimmt.",
    "no_artist_candidate": "Es gibt keinen belastbaren Künstlerkandidaten.",
    "no_comparable_sales": "Es liegen keine belegten Vergleichsverkäufe vor.",
    "too_few_comparable_sales": "Es liegen zu wenige belegte Vergleichsverkäufe vor.",
    "sample_data_excluded": "Mitgelieferte Beispielpreise werden nicht verwendet.",
}


class ValuationEngine:
    """
    Estimates market value of artworks from documented sales.

    Without enough documented sales the market value stays open. Style, epoch
    or similarity alone never lead to an amount.
    """

    def __init__(self, historical_data_path: Optional[Path] = None):
        """
        Initialize valuation engine.

        Args:
            historical_data_path: Path to historical price data JSON
        """
        self.historical_data_path = historical_data_path or (
            settings.HISTORICAL_PRICES_DIR / "sample_prices.json"
        )

        self.historical_prices = []
        self._load_historical_data()

    def _load_historical_data(self):
        """Load historical price data from JSON file."""
        if not self.historical_data_path.exists():
            log.warning(f"Historical price data not found at {self.historical_data_path}")
            return

        with open(self.historical_data_path, "r", encoding="utf-8") as f:
            self.historical_prices = json.load(f)

        log.info(f"Loaded {len(self.historical_prices)} historical price records")

    def estimate_value(
        self,
        artist_candidates: List[ArtistCandidate],
        style: Optional[str],
        epoch: Optional[str],
        condition: ConditionAnalysis,
        authenticity_score: Optional[int],
        model_ready: bool = True
    ) -> ValuationResult:
        """
        Estimate market value of an artwork.

        Args:
            artist_candidates: List of potential artists
            style: Art style
            epoch: Art epoch
            condition: Condition analysis
            authenticity_score: Authenticity score (0-100)
            model_ready: False if style and artist could not be determined

        Returns:
            ValuationResult. The value stays open unless enough documented
            sales of the same artist are available.
        """
        log.info("Estimating artwork value...")

        if not model_ready:
            return self.open_value(["model_unavailable", "no_comparable_sales"])

        if not artist_candidates or authenticity_score is None:
            return self.open_value(["no_artist_candidate", "no_comparable_sales"])

        comparables, samples_skipped = self._find_comparable_sales(artist_candidates[0])

        if len(comparables) < settings.VALUATION_MIN_COMPARABLES:
            reasons = ["too_few_comparable_sales" if comparables else "no_comparable_sales"]
            if samples_skipped:
                reasons.append("sample_data_excluded")
            return self.open_value(reasons, len(comparables))

        # Calculate base value from comparables
        base_value = np.mean([c["price_realized_eur"] for c in comparables])

        # Apply adjustments
        adjusted_value = self._apply_adjustments(
            base_value,
            condition,
            authenticity_score,
            artist_candidates[0].similarity
        )

        # Calculate confidence
        confidence = self._calculate_confidence(
            len(comparables),
            artist_candidates[0].similarity,
            authenticity_score
        )

        # Calculate range
        min_value, max_value = self._calculate_range(adjusted_value, confidence)

        # Generate rationale
        rationale = self._generate_rationale(
            artist_candidates[0],
            len(comparables),
            condition,
            authenticity_score
        )

        result = ValuationResult(
            status="estimated",
            estimated_value=float(adjusted_value),
            min=float(min_value),
            max=float(max_value),
            confidence=confidence,
            rationale=rationale,
            comparable_sales=len(comparables)
        )

        log.info(f"Estimated value: €{adjusted_value:,.0f} (confidence: {confidence})")
        return result

    def open_value(self, reason_codes: List[str], comparable_sales: int = 0) -> ValuationResult:
        """Build a result without amounts, with the reasons why the value is open."""
        rationale = "Marktwert offen. " + " ".join(OPEN_REASONS[code] for code in reason_codes)
        log.info(f"Market value open: {', '.join(reason_codes)}")
        return ValuationResult(
            status="open",
            reason_codes=reason_codes,
            rationale=rationale,
            comparable_sales=comparable_sales
        )

    def _find_comparable_sales(self, candidate: ArtistCandidate) -> tuple[List[dict], int]:
        """
        Find documented sales of the best matching artist.

        A record counts only if it is marked as documented and names its
        source. The bundled sample records do neither.

        Returns:
            Tuple of (documented sales, number of skipped undocumented records)
        """
        records = [r for r in self.historical_prices if r["artist"] == candidate.name]
        documented = [
            r for r in records
            if r.get("data_origin") == "documented" and r.get("source_url")
        ]
        return documented, len(records) - len(documented)

    def _apply_adjustments(
        self,
        base_value: float,
        condition: ConditionAnalysis,
        authenticity_score: int,
        artist_similarity: float
    ) -> float:
        """Apply adjustments to base value based on various factors."""
        adjusted_value = base_value

        # Condition adjustment
        # damage_score: 0 = mint, 1 = heavily damaged
        condition_factor = 1.0 - (condition.damage_score * 0.5)
        adjusted_value *= condition_factor

        # Authenticity adjustment
        # 100 = certain, 0 = fake
        authenticity_factor = 0.5 + (authenticity_score / 200)  # Range: 0.5 to 1.0
        adjusted_value *= authenticity_factor

        # Artist similarity adjustment
        similarity_factor = 0.7 + (artist_similarity * 0.3)  # Range: 0.7 to 1.0
        adjusted_value *= similarity_factor

        log.debug(
            f"Adjustments: condition={condition_factor:.2f}, "
            f"authenticity={authenticity_factor:.2f}, "
            f"similarity={similarity_factor:.2f}"
        )

        return max(0, adjusted_value)

    def _calculate_confidence(
        self,
        num_comparables: int,
        artist_similarity: float,
        authenticity_score: int
    ) -> Literal["low", "medium", "high"]:
        """Calculate confidence level for valuation."""
        # Score based on multiple factors
        score = 0

        # Number of comparable sales
        if num_comparables >= 10:
            score += 3
        elif num_comparables >= 5:
            score += 2
        elif num_comparables >= 1:
            score += 1

        # Artist match quality
        if artist_similarity > 0.8:
            score += 2
        elif artist_similarity > 0.6:
            score += 1

        # Authenticity confidence
        if authenticity_score > 80:
            score += 2
        elif authenticity_score > 60:
            score += 1

        # Determine confidence level
        if score >= 6:
            return "high"
        elif score >= 3:
            return "medium"
        else:
            return "low"

    def _calculate_range(
        self,
        estimated_value: float,
        confidence: Literal["low", "medium", "high"]
    ) -> tuple[float, float]:
        """Calculate min/max value range based on confidence."""
        if confidence == "high":
            range_factor = 0.15  # ±15%
        elif confidence == "medium":
            range_factor = 0.30  # ±30%
        else:
            range_factor = 0.50  # ±50%

        min_value = estimated_value * (1 - range_factor)
        max_value = estimated_value * (1 + range_factor)

        return min_value, max_value

    def _generate_rationale(
        self,
        top_artist: ArtistCandidate,
        num_comparables: int,
        condition: ConditionAnalysis,
        authenticity_score: int
    ) -> str:
        """Generate human-readable rationale for valuation."""
        parts = []

        # Comparable sales
        if num_comparables > 0:
            parts.append(
                f"Grundlage: {num_comparables} belegte Vergleichsverkäufe"
            )
        else:
            parts.append("Keine direkten Vergleichsverkäufe")

        # Artist match
        if top_artist.similarity > 0.8:
            parts.append(f"Hohe Ähnlichkeit zu {top_artist.name}")
        elif top_artist.similarity > 0.6:
            parts.append(f"Mittlere Ähnlichkeit zu {top_artist.name}")

        # Condition
        if condition.damage_score < 0.2:
            parts.append("Auf dem Foto kaum Zustandsauffälligkeiten")
        elif condition.damage_score < 0.5:
            parts.append("Auf dem Foto einige Alterungsspuren")
        else:
            parts.append("Zustandsauffälligkeiten mindern den Wert")

        # Authenticity
        if authenticity_score >= 80:
            parts.append("Hohe Echtheitsindikatoren")
        elif authenticity_score >= 60:
            parts.append("Mittlere Echtheitsindikatoren")
        else:
            parts.append("Niedrige Echtheitsindikatoren mindern den Wert deutlich")

        return ". ".join(parts) + "."


# Global valuation engine instance
valuation_engine = ValuationEngine()
