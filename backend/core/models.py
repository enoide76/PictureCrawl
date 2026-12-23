"""
Pydantic models for data structures used throughout the system.
"""
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    """Current time with an explicit UTC offset."""
    return datetime.now(timezone.utc)


# ============================================================================
# Vision & Analysis Models
# ============================================================================


class ModelStatus(BaseModel):
    """State of the vision model behind an analysis."""

    state: Literal["not_loaded", "ready", "unavailable", "error"] = Field(
        ..., description="'unavailable': could not be loaded, 'error': failed on this image"
    )
    name: str = Field(..., description="Model identifier")
    device: str = Field(..., description="Configured device")
    revision: Optional[str] = Field(None, description="Model revision, if known")
    detail: Optional[str] = Field(None, description="Reason if no result is available")


class StyleEstimation(BaseModel):
    """Style and epoch estimation result."""

    epoch: str = Field(..., description="Art epoch (e.g., Impressionism, Baroque)")
    style: str = Field(..., description="Specific art style")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


class ArtistCandidate(BaseModel):
    """Artist candidate with similarity score."""

    name: str = Field(..., description="Artist name")
    similarity: float = Field(..., ge=0.0, le=1.0, description="Similarity score")
    epoch: Optional[str] = Field(None, description="Artist's primary epoch")
    style: Optional[str] = Field(None, description="Artist's primary style")


class AuthenticityExplanations(BaseModel):
    """Detailed explanations for authenticity scoring."""

    style_match: str = Field(..., description="Style matching explanation")
    signature: str = Field(..., description="Signature analysis")
    texture: str = Field(..., description="Texture/brushstroke analysis")
    material: Optional[str] = Field(None, description="Material analysis")
    provenance: Optional[str] = Field(None, description="Provenance notes")


class AuthenticityResult(BaseModel):
    """Authenticity assessment result."""

    authenticity_score: int = Field(..., ge=0, le=100, description="Overall score 0-100")
    explanations: AuthenticityExplanations


class ConditionAnalysis(BaseModel):
    """Artwork condition analysis."""

    craquele: bool = Field(..., description="Craquelé pattern detected")
    yellowing: bool = Field(..., description="Yellowing detected")
    stains: bool = Field(..., description="Stains detected")
    cracks: List[str] = Field(default_factory=list, description="Crack locations")
    damage_score: float = Field(..., ge=0.0, le=1.0, description="Damage score (0=mint, 1=heavily damaged)")
    notes: str = Field(..., description="Additional condition notes")


class ValuationResult(BaseModel):
    """
    Market valuation result.

    With status "open" there is no supported value, and all amounts are None.
    """

    status: Literal["open", "estimated"] = Field(..., description="Whether a value is supported")
    reason_codes: List[str] = Field(default_factory=list, description="Why the value is open")
    estimated_value: Optional[float] = Field(None, gt=0, description="Estimated value in EUR")
    min: Optional[float] = Field(None, ge=0, description="Minimum estimated value")
    max: Optional[float] = Field(None, ge=0, description="Maximum estimated value")
    confidence: Optional[Literal["low", "medium", "high"]] = Field(None, description="Confidence level")
    rationale: str = Field(..., description="Explanation of valuation")
    comparable_sales: int = Field(default=0, description="Number of comparable sales used")

    @model_validator(mode="after")
    def _amounts_match_status(self):
        """Amounts exist exactly when the status claims a value."""
        amounts = (self.estimated_value, self.min, self.max, self.confidence)
        if self.status == "open" and any(a is not None for a in amounts):
            raise ValueError("an open valuation must not contain amounts")
        if self.status == "estimated" and any(a is None for a in amounts):
            raise ValueError("an estimated valuation needs all amounts")
        return self


class AuctionHistory(BaseModel):
    """Single auction history record."""

    date: str = Field(..., description="Sale date")
    auction_house: str = Field(..., description="Auction house name")
    price_realized: float = Field(..., description="Realized price")
    currency: str = Field(default="EUR", description="Currency")
    title: Optional[str] = Field(None, description="Lot title")


class ProvenanceResult(BaseModel):
    """Provenance research result."""

    reverse_image_hits: int = Field(..., ge=0, description="Number of reverse image search hits")
    auction_history: List[AuctionHistory] = Field(default_factory=list)
    notes: str = Field(..., description="Additional provenance notes")
    sources: List[str] = Field(default_factory=list, description="Information sources")


class AnalysisMetadata(BaseModel):
    """Metadata for analysis."""

    source: str = Field(..., description="Source of the image (user_upload, marketplace:name, etc.)")
    created_at: datetime = Field(default_factory=utc_now)
    notes: Optional[str] = Field(None, description="User-provided notes")
    processing_time_seconds: Optional[float] = Field(None, description="Total processing time")


class AnalysisResult(BaseModel):
    """Complete artwork analysis result - the standard format used throughout the system."""

    analysis_id: Optional[str] = Field(None, description="ID under which the result is stored")
    image_path: str = Field(..., description="Path to analyzed image")
    model: ModelStatus
    style_estimation: Optional[StyleEstimation] = Field(None, description="None without a model result")
    artist_candidates: List[ArtistCandidate]
    authenticity_score: Optional[int] = Field(None, ge=0, le=100, description="None without a model result")
    condition: ConditionAnalysis
    valuation: ValuationResult
    provenance: ProvenanceResult
    metadata: AnalysisMetadata


# ============================================================================
# Market Monitoring Models
# ============================================================================


class PricePoint(BaseModel):
    """A price as it was observed at a point in time."""

    price: float
    currency: str
    observed_at: datetime = Field(..., description="First time this price was observed")
    last_observed_at: datetime = Field(..., description="Last time this price was observed in a row")
    observations: int = Field(default=1, description="Consecutive observations of this price")


class PriceChange(BaseModel):
    """Difference between the two most recent prices in the same currency."""

    previous: float
    current: float
    currency: str
    difference: float
    percent: Optional[float] = None


class ReviewMark(BaseModel):
    """Manual note to look at an item again. Independent of any valuation."""

    status: Literal["open", "closed"] = "open"
    note: Optional[str] = None
    due_date: Optional[date] = None
    created_at: datetime
    updated_at: datetime


class ReviewMarkRequest(BaseModel):
    """Request to set or close a review mark."""

    status: Literal["open", "closed"] = "open"
    note: Optional[str] = Field(None, max_length=2000)
    due_date: Optional[date] = None


class MarketItem(BaseModel):
    """Market item discovered during monitoring."""

    id: Optional[int] = None
    source: str = Field(..., description="Source platform (ebay, willhaben, etc.)")
    external_id: Optional[str] = Field(None, description="ID of the listing at the source")
    data_origin: Literal["demo", "live", "unknown"] = Field(
        default="unknown", description="Sample data, real retrieval, or not documented"
    )
    url: str = Field(..., description="Item URL")
    title: str = Field(..., description="Item title")
    description: Optional[str] = Field(None, description="Item description")
    price: float = Field(..., ge=0, description="Most recently observed price")
    currency: str = Field(default="EUR")
    price_type: Literal["asking", "auction_unspecified", "unknown"] = Field(
        default="unknown", description="What the price at the source stands for"
    )
    seller: Optional[str] = Field(None, description="Seller name/ID")
    location: Optional[str] = Field(None, description="Item location")
    timestamp_found: datetime = Field(default_factory=utc_now, description="First observation")
    last_seen_at: Optional[datetime] = Field(None, description="Most recent observation")
    image_urls: List[str] = Field(default_factory=list)
    image_hash: Optional[str] = Field(None, description="Perceptual hash of primary image")
    analysis_result: Optional[AnalysisResult] = Field(None, description="Full artwork analysis")
    is_artwork: bool = Field(default=False, description="Classified as artwork (by the source, unless analyzed)")


class MarketItemView(MarketItem):
    """Market item as shown to the user."""

    market_value: ValuationResult
    price_change: Optional[PriceChange] = None
    review: Optional[ReviewMark] = None


class MarketItemDetail(MarketItemView):
    """Market item with its price history."""

    price_history: List[PricePoint]


class Alert(BaseModel):
    """Alert for interesting market items."""

    id: Optional[int] = None
    item_id: int = Field(..., description="Associated market item ID")
    alert_level: Literal["info", "warning", "critical"] = Field(..., description="Alert severity")
    reason: str = Field(..., description="Reason for alert")
    created_at: datetime = Field(default_factory=utc_now)
    notified: bool = Field(default=False, description="Whether notification was sent")


# ============================================================================
# API Request/Response Models
# ============================================================================


class AnalyzeImageRequest(BaseModel):
    """Request for image analysis."""

    notes: Optional[str] = Field(None, description="Optional notes about the artwork")


class AnalyzeImageResponse(BaseModel):
    """Response for image analysis."""

    success: bool
    result: Optional[AnalysisResult] = None
    error: Optional[str] = None


class GenerateReportResponse(BaseModel):
    """Response for report generation."""

    success: bool
    analysis_id: str
    report_id: str
    download_url: str


class ScanRun(BaseModel):
    """One retrieval from one source."""

    id: int
    source: str
    mode: Literal["demo", "live"]
    scenario: Optional[str] = None
    status: Literal["running", "completed", "partial", "failed"]
    started_at: datetime
    finished_at: Optional[datetime] = None
    items_read: int = 0
    items_new: int = 0
    items_changed: int = 0
    items_unchanged: int = 0
    items_failed: int = 0
    artworks_found: int = 0
    error: Optional[str] = None


class MarketScanResponse(BaseModel):
    """
    Response for market scan.

    "completed": every source was read. "partial": some sources or listings
    failed. "failed": no source could be read, which says nothing about the market.
    """

    success: bool
    status: Literal["completed", "partial", "failed"]
    mode: Literal["demo", "live"]
    repeated: bool = Field(default=False, description="Stored result of an identical earlier request")
    items_scanned: int = 0
    items_new: int = 0
    items_changed: int = 0
    items_unchanged: int = 0
    items_failed: int = 0
    artworks_found: int = 0
    alerts_created: int = 0
    runs: List[ScanRun] = Field(default_factory=list)
    error: Optional[str] = None


class MarketItemsResponse(BaseModel):
    """Response for market items query."""

    items: List[MarketItemView]
    total: int = Field(..., description="Matching items before limit and offset")
    limit: int
    offset: int
