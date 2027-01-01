import json
from unittest.mock import MagicMock, patch

from applypilot.database import close_connection, init_db
from applypilot.enrichment.detail import (
    _clean_url,
    classify_detail_redirect,
    normalize_canonical_job_urls,
    scrape_detail_page,
)


def test_clean_url_passes_real_urls_through():
    assert _clean_url("https://example.com/apply") == "https://example.com/apply"
    assert _clean_url("  https://example.com/a  ") == "https://example.com/a"


def test_clean_url_rejects_sentinel_strings():
    for bad in ("None", "none", "null", "NULL", "", "   "):
        assert _clean_url(bad) is None


def test_clean_url_rejects_non_strings():
    assert _clean_url(None) is None
    assert _clean_url(123) is None
    assert _clean_url({"url": "https://x"}) is None


def test_classify_detail_redirect_detects_removed_search_redirect():
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/99999999",
            "https://id.jobstreet.com/jobs",
        )
        == "redirect_listing_removed"
    )
    assert (
        classify_detail_redirect(
            "https://dealls.com/loker/product-intern~acme",
            "https://dealls.com/loker",
        )
        == "redirect_listing_removed"
    )
    assert (
        classify_detail_redirect(
            "https://www.kalibrr.com/c/acme/jobs/123/pm",
            "https://www.kalibrr.com/",
        )
        == "redirect_listing_removed"
    )
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/99999999",
            "https://id.jobstreet.com/product-manager-jobs",
        )
        == "redirect_listing_removed"
    )
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/99999999",
            "https://id.jobstreet.com/id/jobs",
        )
        == "redirect_listing_removed"
    )
    assert (
        classify_detail_redirect(
            "https://glints.com/id/en/opportunities/jobs/pm/abc",
            "https://glints.com/id/en/opportunities/jobs",
        )
        == "redirect_listing_removed"
    )


def test_classify_detail_redirect_detects_login_wall():
    assert (
        classify_detail_redirect(
            "https://www.linkedin.com/jobs/view/123456",
            "https://www.linkedin.com/authwall?trk=bf",
        )
        == "redirect_login"
    )
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/123",
            "https://id.jobstreet.com/login?returnUrl=/job/123",
        )
        == "redirect_login"
    )


def test_classify_detail_redirect_detects_expired_banner():
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/123",
            "https://id.jobstreet.com/job/123",
            body_text="Sorry, this job is no longer advertised on JobStreet.",
        )
        == "expired"
    )
    assert (
        classify_detail_redirect(
            "https://id.jobstreet.com/job/123",
            "https://id.jobstreet.com/job/123",
            body_text="Maaf, lowongan ini sudah tidak tersedia lagi.",
        )
        == "expired"
    )
    assert (
        classify_detail_redirect(
            "https://www.linkedin.com/jobs/view/123",
            "https://www.linkedin.com/jobs/view/123",
            body_text="No longer accepting applications",
        )
        == "expired"
    )
    assert (
        classify_detail_redirect(
            "https://example.com/jobs/123",
            "https://example.com/jobs/123",
            body_text="This position has been filled.",
        )
        == "expired"
    )
    # Active boilerplate must NOT trigger false-positive expiry
    assert (
        classify_detail_redirect(
            "https://example.com/jobs/123",
            "https://example.com/jobs/123",
            body_text="Applications remain open until the position has been filled.",
        )
        is None
    )


def test_classify_detail_redirect_allows_canonical_domain_upgrade():
    assert (
        classify_detail_redirect(
            "https://www.jobstreet.co.id/job/96529416",
            "https://id.jobstreet.com/job/96529416",
            page_title="Product Analyst - JobStreet",
            body_text="We are hiring a Product Analyst in Jakarta.",
        )
        is None
    )


def test_scrape_detail_page_stops_on_expired_redirect_without_llm():
    page = MagicMock()
    resp = MagicMock()
    resp.status = 200
    page.goto.return_value = resp
    page.url = "https://id.jobstreet.com/jobs"
    page.title.return_value = "Jobs in Indonesia"
    page.evaluate.return_value = "Search jobs in Indonesia"

    with patch("applypilot.enrichment.detail.extract_with_llm") as mock_llm:
        result = scrape_detail_page(page, "https://id.jobstreet.com/job/999999")

    assert result["status"] == "expired"
    assert result["error"] == "redirect_listing_removed"
    mock_llm.assert_not_called()


def test_scrape_detail_page_marks_http_404_and_410_as_expired():
    for code in (404, 410):
        page = MagicMock()
        resp = MagicMock()
        resp.status = code
        page.goto.return_value = resp
        with patch("applypilot.enrichment.detail.extract_with_llm") as mock_llm:
            result = scrape_detail_page(page, f"https://id.jobstreet.com/job/{code}")
        assert result["status"] == "expired"
        assert result["error"] == f"HTTP {code}"
        mock_llm.assert_not_called()


def test_scrape_detail_page_extracts_jobstreet_redux_without_llm():
    blob = {
        "jobdetails": {
            "result": {
                "job": {
                    "id": "96529416",
                    "status": "Active",
                    "isExpired": False,
                    "content": "<p>" + ("Design user flows and analyze product metrics. " * 4) + "</p>",
                }
            }
        }
    }
    page = MagicMock()
    resp = MagicMock()
    resp.status = 200
    page.goto.return_value = resp
    page.url = "https://id.jobstreet.com/job/96529416"
    page.title.return_value = "Product Analyst - JobStreet"
    page.query_selector_all.return_value = []
    page.query_selector.return_value = None
    page.evaluate.return_value = "Product Analyst in Jakarta"
    page.content.return_value = f"<script>window.SEEK_REDUX_DATA = {json.dumps(blob)};</script>"

    with patch("applypilot.enrichment.detail.extract_with_llm") as mock_llm:
        result = scrape_detail_page(page, "https://id.jobstreet.com/job/96529416")

    assert result["status"] in ("ok", "partial")
    assert result["tier_used"] == 1
    assert "Design user flows" in (result["full_description"] or "")
    mock_llm.assert_not_called()


def test_normalize_canonical_job_urls_migrates_and_dedupes(tmp_path):
    db_path = tmp_path / "migrate.db"
    conn = init_db(db_path)
    conn.execute(
        "INSERT INTO jobs (url, title, site, application_url, detail_error, detail_scraped_at) VALUES (?, ?, ?, ?, ?, ?)",
        (
            "https://www.jobstreet.co.id/job/111",
            "Product Intern",
            "JobStreet",
            "https://www.jobstreet.co.id/job/111/apply",
            None,
            None,
        ),
    )
    # Collision pair: both old and new URLs exist
    conn.execute(
        "INSERT INTO jobs (url, title, site) VALUES (?, ?, ?)",
        ("https://www.jobstreet.co.id/job/222", "Old Duplicate", "JobStreet"),
    )
    conn.execute(
        "INSERT INTO jobs (url, title, site, full_description) VALUES (?, ?, ?, ?)",
        ("https://id.jobstreet.com/job/222", "Canonical Row", "JobStreet", "Full desc"),
    )
    conn.commit()

    stats = normalize_canonical_job_urls(conn)
    assert stats["migrated"] == 1
    assert stats["deduped"] == 1

    urls = [r[0] for r in conn.execute("SELECT url FROM jobs ORDER BY url").fetchall()]
    assert urls == [
        "https://id.jobstreet.com/job/111",
        "https://id.jobstreet.com/job/222",
    ]
    app_url = conn.execute(
        "SELECT application_url FROM jobs WHERE url = ?",
        ("https://id.jobstreet.com/job/111",),
    ).fetchone()[0]
    assert app_url == "https://id.jobstreet.com/job/111/apply"
    close_connection(db_path)


def test_normalize_canonical_job_urls_merges_rich_legacy_row_on_collision(tmp_path):
    db_path = tmp_path / "merge_collision.db"
    conn = init_db(db_path)
    # Legacy row carries full pipeline state & applied history
    conn.execute(
        "INSERT INTO jobs (url, title, site, full_description, fit_score, score_reasoning, "
        "tailored_resume_path, cover_letter_path, applied_at, apply_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "https://www.jobstreet.co.id/job/333",
            "Product Analyst",
            "JobStreet",
            "Rich legacy description",
            9,
            "Strong hybrid match",
            "/tailored/cv_333.pdf",
            "/cover/cl_333.pdf",
            "2026-12-30T10:00:00Z",
            "applied",
        ),
    )
    # Freshly discovered canonical row has no enrichment/apply progress yet
    conn.execute(
        "INSERT INTO jobs (url, title, site) VALUES (?, ?, ?)",
        ("https://id.jobstreet.com/job/333", "Product Analyst", "JobStreet"),
    )
    conn.commit()

    stats = normalize_canonical_job_urls(conn)
    assert stats["deduped"] == 1

    row = conn.execute(
        "SELECT full_description, fit_score, score_reasoning, tailored_resume_path, "
        "cover_letter_path, applied_at, apply_status FROM jobs WHERE url = ?",
        ("https://id.jobstreet.com/job/333",),
    ).fetchone()
    assert row["full_description"] == "Rich legacy description"
    assert row["fit_score"] == 9
    assert row["score_reasoning"] == "Strong hybrid match"
    assert row["tailored_resume_path"] == "/tailored/cv_333.pdf"
    assert row["cover_letter_path"] == "/cover/cl_333.pdf"
    assert row["applied_at"] == "2026-12-30T10:00:00Z"
    assert row["apply_status"] == "applied"
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    close_connection(db_path)
