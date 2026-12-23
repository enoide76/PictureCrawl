"""
FastAPI application for Gemäldeagent.

Provides REST API endpoints for artwork analysis and market monitoring.
"""
import uuid
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.core.config import settings
from backend.core.database import db
from backend.core.logging import log
from backend.core.models import (
    AnalysisResult,
    AnalyzeImageResponse,
    GenerateReportResponse,
    MarketItemDetail,
    MarketItemsResponse,
    MarketScanResponse,
    PriceChange,
    ReviewMark,
    ReviewMarkRequest,
    ScanRun,
)
from backend.core.pipeline import analyze_artwork
from backend.monitoring.marketplace_scanner.mock_scanner import list_mock_sources, list_scenarios
from backend.monitoring.scanner import (
    InvalidScanRequestError,
    MonitoringDisabledError,
    NoSourceError,
    run_monitoring_scan,
)
from backend.pdf_reports.report_builder import report_builder
from backend.valuation.valuation import valuation_engine
from backend.vision.embedding_generator import embedding_generator
from backend.vision.image_processor import InvalidImageError, validate_upload

# Create FastAPI app
app = FastAPI(
    title="Gemäldeagent API",
    description="Intelligent Artwork Analysis System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    log.info("Starting Gemäldeagent API...")
    log.info(f"CORS origins: {settings.cors_origins_list}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    log.info("Shutting down Gemäldeagent API...")


# ============================================================================
# Health & Info Endpoints
# ============================================================================


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Gemäldeagent API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "app": "/app/",
        "endpoints": {
            "analyze_image": "/api/analyze-image",
            "analyze_and_report": "/api/analyze-and-report",
            "market_items": "/api/market/items",
            "market_scan": "/api/monitoring/run-scan"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/status")
async def get_status():
    """What is real and what is sample data right now."""
    demo = settings.MOCK_MARKETPLACES
    return {
        "monitoring_enabled": settings.MONITORING_ENABLED,
        "mode": "demo" if demo else "live",
        "sources": list_mock_sources() if demo else [],
        "scenarios": list_scenarios() if demo else {},
        "model": embedding_generator.status()
    }


# ============================================================================
# Artwork Analysis Endpoints
# ============================================================================


async def _analyze_upload(image: UploadFile, notes: Optional[str]) -> AnalysisResult:
    """Validate an upload, analyze it and store the result under its ID."""
    limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    image_bytes = await image.read(limit + 1)
    if len(image_bytes) > limit:
        raise HTTPException(
            status_code=413, detail=f"Die Datei ist größer als {settings.MAX_UPLOAD_SIZE_MB} MB."
        )
    try:
        validate_upload(image_bytes)
    except InvalidImageError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        # In a worker thread, so the market list stays usable while a model loads
        result = await run_in_threadpool(
            analyze_artwork, image=image_bytes, notes=notes, source="user_upload"
        )
        db.add_analysis(result)
        return result
    except Exception as e:
        log.error(f"Error analyzing image: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analyse fehlgeschlagen: {e}")


def _create_report(result: AnalysisResult, format: str) -> GenerateReportResponse:
    """Write a report for a stored analysis and register the file."""
    report_id = uuid.uuid4().hex
    filename = f"gemaeldeagent_{report_id}.{format}"
    try:
        report_builder.generate_report(
            analysis_result=result,
            output_path=str(report_builder.output_dir / filename),
            format=format,
            include_image=False  # Uploaded images are not kept
        )
        db.add_report(report_id, result.analysis_id, format, filename)
    except Exception as e:
        log.error(f"Error generating report: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Bericht fehlgeschlagen: {e}")

    return GenerateReportResponse(
        success=True,
        analysis_id=result.analysis_id,
        report_id=report_id,
        download_url=f"/api/reports/{report_id}/download"
    )


@app.post("/api/analyze-image", response_model=AnalyzeImageResponse)
async def analyze_image(
    image: UploadFile = File(..., description="Image file to analyze"),
    notes: str = Form(None, description="Optional notes about the artwork")
):
    """
    Analyze an artwork image.

    Without a usable model the response still succeeds, with empty style and
    artist, an open market value, and the reason in ``result.model``.
    """
    log.info("Received analysis request")
    return AnalyzeImageResponse(success=True, result=await _analyze_upload(image, notes))


@app.post("/api/analyze-and-report")
async def analyze_and_report(
    image: UploadFile = File(...),
    notes: str = Form(None),
    format: Literal["pdf", "docx"] = Form("pdf", description="Report format: pdf or docx")
):
    """
    Analyze an artwork and generate a downloadable report.

    Returns analysis result and link to generated report.
    """
    log.info("Received analysis+report request")
    result = await _analyze_upload(image, notes)
    report = _create_report(result, format)
    return {**report.model_dump(), "analysis": result}


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResult)
async def get_analysis(analysis_id: str):
    """Get a stored analysis."""
    result = db.get_analysis(analysis_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Analyse nicht gefunden")
    return result


@app.post("/api/analyses/{analysis_id}/report", response_model=GenerateReportResponse)
async def create_report(
    analysis_id: str,
    format: Literal["pdf", "docx"] = Query("pdf", description="Report format: pdf or docx")
):
    """Generate a report from a stored analysis, without analyzing again."""
    return _create_report(await get_analysis(analysis_id), format)


@app.get("/api/reports/{report_id}/download")
async def download_report(report_id: str):
    """Download a registered report. File paths are never taken from the request."""
    report = db.get_report(report_id)
    path = report_builder.output_dir / report["filename"] if report else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Bericht nicht gefunden")

    media_types = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    return FileResponse(path=str(path), media_type=media_types[report["format"]], filename=path.name)


# ============================================================================
# Market Monitoring Endpoints
# ============================================================================


def _present_item(item: dict) -> dict:
    """Add the market value and the latest price change to a stored item."""
    analysis = item["analysis_result"]
    item["market_value"] = (
        analysis["valuation"] if analysis
        else valuation_engine.open_value(["not_analyzed", "no_comparable_sales"])
    )

    history = item["price_history"]
    item["price_change"] = None
    if len(history) > 1 and history[-1]["currency"] == history[-2]["currency"]:
        previous, current = history[-2]["price"], history[-1]["price"]
        item["price_change"] = PriceChange(
            previous=previous,
            current=current,
            currency=history[-1]["currency"],
            difference=round(current - previous, 2),
            percent=round((current - previous) / previous * 100, 1) if previous else None
        )
    return item


@app.get("/api/market/items", response_model=MarketItemsResponse)
async def get_market_items(
    source: str = Query(None, description="Filter by source (ebay, willhaben, etc.)"),
    is_artwork: bool = Query(None, description="Filter by artwork classification"),
    min_price: float = Query(None, description="Minimum price"),
    max_price: float = Query(None, description="Maximum price"),
    marked: bool = Query(None, description="Only items with (or without) an open review mark"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum results"),
    offset: int = Query(0, ge=0, description="Results offset")
):
    """
    Query market items from monitoring database.

    ``total`` counts all matches, independent of ``limit`` and ``offset``.
    """
    filters = {
        "source": source, "is_artwork": is_artwork, "min_price": min_price,
        "max_price": max_price, "marked": marked
    }
    return {
        "items": [_present_item(i) for i in db.get_market_items(**filters, limit=limit, offset=offset)],
        "total": db.count_market_items(**filters),
        "limit": limit,
        "offset": offset
    }


@app.get("/api/market/items/{item_id}", response_model=MarketItemDetail)
async def get_market_item(item_id: int):
    """Get one market item with its price history."""
    item = db.get_market_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Angebot nicht gefunden")
    return _present_item(item)


@app.put("/api/market/items/{item_id}/review", response_model=ReviewMark)
async def set_review(item_id: int, review: ReviewMarkRequest):
    """Mark an item for review or close the mark. Works without a valuation."""
    if db.get_market_item(item_id) is None:
        raise HTTPException(status_code=404, detail="Angebot nicht gefunden")
    return db.set_review(
        item_id,
        review.status,
        (review.note or "").strip() or None,
        review.due_date.isoformat() if review.due_date else None
    )


@app.post("/api/monitoring/run-scan", response_model=MarketScanResponse)
async def run_market_scan(
    sources: list[str] = Query(None, description="Specific sources to scan"),
    max_items: int = Query(None, ge=1, description="Max items to scan per source"),
    scenario: str = Query("standard", description="Demo scenario, see /api/status"),
    run_key: str = Query(None, max_length=100, description="Repeating a key returns the stored result")
):
    """
    Manually trigger a market monitoring scan.

    400: unknown source or scenario. 403: monitoring disabled. 501: no real
    source connected. 502: no source could be read.
    """
    try:
        result = run_monitoring_scan(
            sources=sources,
            max_items=max_items or settings.MONITORING_MAX_ITEMS_PER_SCAN,
            scenario=scenario,
            run_key=run_key
        )
    except InvalidScanRequestError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except MonitoringDisabledError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except NoSourceError as e:
        raise HTTPException(status_code=501, detail=str(e))

    if result.status == "failed":
        return JSONResponse(status_code=502, content=result.model_dump(mode="json"))
    return result


@app.get("/api/monitoring/runs", response_model=list[ScanRun])
async def get_scan_runs(limit: int = Query(20, ge=1, le=200, description="Maximum results")):
    """Get the most recent scan runs, one entry per source."""
    return db.get_scan_runs(limit)


@app.get("/api/monitoring/alerts")
async def get_alerts(
    notified: bool = Query(None, description="Filter by notification status"),
    limit: int = Query(100, description="Maximum results")
):
    """Get alerts from market monitoring."""
    try:
        alerts = db.get_alerts(notified=notified, limit=limit)

        return {
            "success": True,
            "alerts": alerts,
            "count": len(alerts)
        }

    except Exception as e:
        log.error(f"Error getting alerts: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Statistics & Analytics Endpoints
# ============================================================================


@app.get("/api/stats/overview")
async def get_stats_overview():
    """Get overview statistics."""
    return {
        "total_items": db.count_market_items(),
        "total_artworks": db.count_market_items(is_artwork=True),
        "marked_items": db.count_market_items(marked=True),
        "total_alerts": db.count_alerts(),
        "unnotified_alerts": db.count_alerts(notified=False)
    }


# Same origin as the API, so one command starts everything
app.mount("/app", StaticFiles(directory=settings.PROJECT_ROOT / "frontend", html=True), name="app")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD,
        workers=settings.API_WORKERS
    )
