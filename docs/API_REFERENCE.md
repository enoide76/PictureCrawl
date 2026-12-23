## Gemäldeagent API Reference

Complete API documentation for the Gemäldeagent REST API.

## Base URL

```
http://127.0.0.1:8000
```

## Authentication

The API has no authentication and listens on `127.0.0.1` by default. Do not expose it to a network without adding access control.

---

## Endpoints

### Health & Info

#### `GET /`

Root endpoint with API information.

**Response:**
```json
{
  "name": "Gemäldeagent API",
  "version": "1.0.0",
  "status": "running",
  "docs": "/docs",
  "endpoints": {...}
}
```

#### `GET /api/status`

Demo or live mode, available sources and scenarios, and the model state.

#### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

---

### Artwork Analysis

#### `POST /api/analyze-image`

Analyze an artwork image and return complete analysis.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`

**Parameters:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| image | File | Yes | Image file (JPEG, PNG, WebP) |
| notes | String | No | Optional notes about the artwork |

**Response:**
```json
{
  "success": true,
  "result": {
    "analysis_id": "3f2a...",
    "image_path": "uploaded_image",
    "model": {
      "state": "ready",
      "name": "openai/clip-vit-base-patch32",
      "device": "cpu",
      "revision": "...",
      "detail": null
    },
    "style_estimation": {
      "epoch": "Impressionism",
      "style": "Landscape Impressionism",
      "confidence": 0.92
    },
    "artist_candidates": [
      {
        "name": "Claude Monet",
        "similarity": 0.83,
        "epoch": "Impressionism",
        "style": "Impressionism"
      }
    ],
    "authenticity_score": 78,
    "condition": {
      "craquele": true,
      "yellowing": false,
      "stains": true,
      "cracks": ["lower_right"],
      "damage_score": 0.22,
      "notes": "Some visible surface cracks and stains in lower right quadrant."
    },
    "valuation": {
      "status": "open",
      "reason_codes": ["no_comparable_sales", "sample_data_excluded"],
      "estimated_value": null,
      "min": null,
      "max": null,
      "confidence": null,
      "rationale": "Marktwert offen. ...",
      "comparable_sales": 0
    },
    "provenance": {
      "reverse_image_hits": 0,
      "auction_history": [],
      "notes": "No matches in local provenance dataset.",
      "sources": []
    },
    "metadata": {
      "source": "user_upload",
      "created_at": "2024-01-15T10:30:00Z",
      "notes": "User suspected: Monet",
      "processing_time_seconds": 2.34
    }
  }
}
```

If the model is not available, `model.state` is `unavailable` (or `error` if it failed on this
image), `style_estimation` and `authenticity_score` are `null`, `artist_candidates` is empty, and
the market value is open. Amounts are only set with `status: "estimated"`.

**Errors:** `400` unreadable file or format not allowed, `413` file too large, `500` analysis failed.

#### `POST /api/analyze-and-report`

Analyze an artwork and generate a downloadable PDF/DOCX report.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`

**Parameters:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| image | File | Yes | Image file |
| notes | String | No | Optional notes |
| format | String | No | Report format: "pdf" (default) or "docx" |

**Response:**
```json
{
  "success": true,
  "analysis": {...},
  "analysis_id": "3f2a...",
  "report_id": "9b1c...",
  "download_url": "/api/reports/9b1c.../download"
}
```

#### `GET /api/analyses/{analysis_id}`

Get a stored analysis.

#### `POST /api/analyses/{analysis_id}/report?format=pdf|docx`

Create a report from a stored analysis without analyzing again.

#### `GET /api/reports/{report_id}/download`

Download a generated report. Only reports registered by the API are served, never a file path.

**Response:**
- Content-Type: `application/pdf` or `application/vnd.openxmlformats-officedocument.wordprocessingml.document`
- File download

---

### Market Monitoring

#### `GET /api/market/items`

Query market items from monitoring database.

**Parameters:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| source | String | No | Filter by source (ebay, willhaben, etc.) |
| is_artwork | Boolean | No | Filter by artwork classification |
| min_price | Float | No | Minimum price filter |
| max_price | Float | No | Maximum price filter |
| marked | Boolean | No | Only items with (or without) an open review mark |
| limit | Integer | No | Maximum results (default: 100, max: 1000) |
| offset | Integer | No | Results offset (default: 0) |

**Response:**
```json
{
  "items": [
    {
      "id": 1,
      "source": "mock_marketplace",
      "url": "https://example.com/item/12345",
      "title": "Antique Oil Painting - Landscape",
      "description": "Beautiful old oil painting...",
      "price": 450,
      "currency": "EUR",
      "seller": "antique_collector_42",
      "location": "Vienna, Austria",
      "timestamp_found": "2024-01-10T12:00:00Z",
      "image_hash": "abc123...",
      "is_artwork": true,
      "external_id": "mock_001",
      "data_origin": "demo",
      "price_type": "asking",
      "last_seen_at": "2024-01-12T12:00:00Z",
      "image_urls": ["https://..."],
      "market_value": {"status": "open", "estimated_value": null, "...": "..."},
      "price_change": {"previous": 450, "current": 320, "currency": "EUR", "difference": -130, "percent": -28.9},
      "review": {"status": "open", "note": "...", "due_date": null, "...": "..."}
    }
  ],
  "total": 150,
  "limit": 100,
  "offset": 0
}
```

`total` counts all matches, independent of `limit` and `offset`.

#### `GET /api/market/items/{item_id}`

One item with `price_history` (one entry per observed price, oldest first).

#### `PUT /api/market/items/{item_id}/review`

Set or close a review mark. Body: `{"status": "open"|"closed", "note": "...", "due_date": "2027-01-10"}`

#### `GET /api/monitoring/runs`

Most recent scan runs, one entry per source.

#### `POST /api/monitoring/run-scan`

Manually trigger a market monitoring scan.

**Parameters:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| sources | Array[String] | No | Specific sources to scan |
| max_items | Integer | No | Max items to scan per source |
| scenario | String | No | Demo scenario, see `GET /api/status` |
| run_key | String | No | Repeating a key returns the stored result |

**Response:**
```json
{
  "success": false,
  "status": "partial",
  "mode": "demo",
  "repeated": false,
  "items_scanned": 1,
  "items_new": 0,
  "items_changed": 0,
  "items_unchanged": 1,
  "items_failed": 0,
  "artworks_found": 1,
  "alerts_created": 0,
  "runs": [{"source": "mock_marketplace", "status": "failed", "...": "..."}],
  "error": "mock_marketplace: Abruf fehlgeschlagen: ..."
}
```

**Errors:** `400` unknown source or scenario, `403` monitoring disabled, `501` no real source
connected, `502` no source could be read (body as above).

#### `GET /api/monitoring/alerts`

Get alerts from market monitoring.

**Parameters:**
| Name | Type | Required | Description |
|------|------|----------|-------------|
| notified | Boolean | No | Filter by notification status |
| limit | Integer | No | Maximum results (default: 100) |

**Response:**
```json
{
  "success": true,
  "alerts": [
    {
      "id": 1,
      "item_id": 42,
      "alert_level": "critical",
      "reason": "Potential bargain: Listed at €450, estimated value €4,500",
      "created_at": "2024-01-15T14:30:00Z",
      "notified": false,
      "title": "Antique Oil Painting",
      "url": "https://...",
      "price": 450
    }
  ],
  "count": 5
}
```

---

### Statistics

#### `GET /api/stats/overview`

Get overview statistics for the system.

**Response:**
```json
{
  "total_items": 150,
  "total_artworks": 45,
  "total_alerts": 12,
  "unnotified_alerts": 5
}
```

---

## Error Handling

All endpoints return standard HTTP status codes:

- `200 OK`: Successful request
- `400 Bad Request`: Invalid request parameters
- `404 Not Found`: Resource not found
- `500 Internal Server Error`: Server error

Error responses include a descriptive message:

```json
{
  "detail": "Error description"
}
```

---

## Rate Limiting

Currently, no rate limiting is enforced. In production, implement rate limiting based on IP address or API key.

---

## CORS

CORS is configured to allow requests from:
- `http://localhost:3000`
- `http://localhost:8000`

Configure additional origins in `.env`:

```env
CORS_ORIGINS=http://localhost:3000,https://yourdomain.com
```

---

## Interactive Documentation

Visit `/docs` for interactive Swagger UI documentation.

Visit `/redoc` for ReDoc documentation.
