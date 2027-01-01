import json
from datetime import datetime, timedelta, timezone

from applypilot.database import close_connection, init_db
from applypilot.discovery.dealls import (
    build_detail_api_url,
    build_job_url,
    build_search_url,
    discover_dealls,
    is_dealls_job_eligible,
    normalize_dealls_job,
)

RECENT_ISO = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()

SAMPLE_DOC = {
    "id": "job-1",
    "slug": "product-marketing-intern",
    "role": "Product Marketing Intern",
    "status": "active",
    "closed": False,
    "workplaceType": "hybrid",
    "employmentTypes": ["internship"],
    "publishedAt": RECENT_ISO,
    "salaryType": "paid",
    "salaryRange": {"start": 3500000, "end": 5000000, "currency": "IDR"},
    "city": {"id": 1, "name": "Jakarta Selatan"},
    "country": {"id": 102, "name": "Indonesia"},
    "company": {"id": "c1", "name": "PT Contoh Digital", "slug": "pt-contoh-digital"},
    "skills": [{"name": "Product Marketing"}, {"name": "SQL"}],
    "externalPlatformApplyUrl": None,
}

SAMPLE_DETAIL = {
    "id": "job-1",
    "slug": "product-marketing-intern",
    "closed": False,
    "status": "active",
    "description": "<p>Join our digital growth squad.</p>",
    "responsibilities": "<ul><li>Run go-to-market campaigns</li><li>Analyze funnel conversion</li></ul>",
    "requirements": "<ul><li>Fresh graduate in Digital Business</li><li>Strong SQL and Excel</li></ul>",
    "externalPlatformApplyUrl": "https://careers.contoh.id/apply/1",
}


def test_url_builders_and_missing_company_slug():
    search_url = build_search_url("Product Marketing", page=2, limit=20)
    assert search_url.startswith("https://api.sejutacita.id/v1/explore-job/job?")
    assert "page=2" in search_url
    assert "limit=20" in search_url
    assert "sortParam=mostRelevant" in search_url
    assert "search=Product+Marketing" in search_url

    assert (
        build_detail_api_url("product-marketing-intern")
        == "https://api.sejutacita.id/v1/job-portal/job/slug/product-marketing-intern"
    )
    assert (
        build_job_url("product-marketing-intern", "pt-contoh-digital")
        == "https://dealls.com/loker/product-marketing-intern~pt-contoh-digital"
    )
    # Review Focus #4: never generate malformed ~None URLs.
    assert build_job_url("product-marketing-intern", None) is None
    assert build_job_url("product-marketing-intern", "") is None
    assert build_job_url("", "pt-contoh-digital") is None


def test_is_dealls_job_eligible_filters_closed_stale_irrelevant_and_foreign():
    assert is_dealls_job_eligible(
        SAMPLE_DOC,
        accept_locations=["Jakarta", "Bandung"],
        reject_locations=["Singapore"],
        max_days_old=14,
    )

    assert not is_dealls_job_eligible(dict(SAMPLE_DOC, closed=True), max_days_old=14)
    assert not is_dealls_job_eligible(dict(SAMPLE_DOC, status="inactive"), max_days_old=14)
    assert not is_dealls_job_eligible(
        dict(SAMPLE_DOC, publishedAt="2020-01-01T00:00:00Z"),
        max_days_old=14,
    )
    assert not is_dealls_job_eligible(
        dict(SAMPLE_DOC, role="Senior Forklift Driver"),
        max_days_old=14,
    )
    assert not is_dealls_job_eligible(
        dict(
            SAMPLE_DOC,
            workplaceType="onSite",
            city={"name": "Singapore"},
            country={"name": "Singapore"},
        ),
        accept_locations=["Jakarta"],
        reject_locations=["Singapore"],
        max_days_old=14,
    )


def test_normalize_dealls_job_merges_detail_and_guards_missing_company_slug():
    job = normalize_dealls_job(SAMPLE_DOC, SAMPLE_DETAIL)
    assert job is not None
    assert job.url == "https://dealls.com/loker/product-marketing-intern~pt-contoh-digital"
    assert job.title == "Product Marketing Intern"
    assert job.company == "PT Contoh Digital"
    assert job.site == "Dealls"
    assert job.strategy == "dealls_api"
    assert job.location == "Jakarta Selatan (Hybrid, Internship)"
    assert job.salary == "IDR 3,500,000 - 5,000,000"
    assert job.application_url == "https://careers.contoh.id/apply/1"
    assert job.posted_at == RECENT_ISO
    assert "Run go-to-market campaigns" in (job.full_description or "")
    assert "Fresh graduate in Digital Business" in (job.full_description or "")

    # Closed in detail response must be dropped even if search card looked open
    assert normalize_dealls_job(SAMPLE_DOC, dict(SAMPLE_DETAIL, closed=True)) is None

    # Missing company slug returns None cleanly
    no_slug_doc = dict(SAMPLE_DOC, company={"name": "No Slug Co"})
    assert normalize_dealls_job(no_slug_doc, SAMPLE_DETAIL) is None


def test_discover_dealls_prefilters_and_survives_detail_error(tmp_path):
    second_doc = dict(
        SAMPLE_DOC,
        id="job-2",
        slug="growth-analyst-broken-detail",
        role="Growth Analyst",
    )
    irrelevant_doc = dict(
        SAMPLE_DOC,
        id="job-3",
        slug="truck-driver",
        role="Heavy Truck Driver",
    )
    calls = []

    def fake_get(url: str) -> str:
        calls.append(url)
        if "/explore-job/job?" in url:
            return json.dumps(
                {
                    "code": 200,
                    "data": {
                        "docs": [SAMPLE_DOC, second_doc, irrelevant_doc],
                        "totalDocs": 3,
                        "totalPages": 1,
                        "page": 1,
                    },
                }
            )
        if "growth-analyst-broken-detail" in url:
            raise RuntimeError("404 detail missing")
        if "product-marketing-intern" in url:
            return json.dumps({"code": 200, "data": {"result": SAMPLE_DETAIL}})
        raise AssertionError(f"Unexpected URL: {url}")

    db_path = tmp_path / "dealls.db"
    conn = init_db(db_path)
    res = discover_dealls(
        {
            "queries": [{"query": "Product Marketing", "tier": 1}],
            "location_accept": ["Jakarta"],
            "discovery": {
                "adapter_config": {
                    "dealls": {"max_tier": 1, "max_pages_per_query": 1, "delay_seconds": 0}
                }
            },
        },
        http_get=fake_get,
        conn=conn,
        sleep=lambda _: None,
    )

    # Irrelevant job must never trigger a detail API request
    assert not any("truck-driver" in u for u in calls)
    assert res["status"] == "ok"
    assert res["new"] == 2  # both stored; job-1 has full_description, job-2 falls back gracefully

    rows = conn.execute("SELECT title, full_description, detail_scraped_at FROM jobs ORDER BY title").fetchall()
    by_title = {r["title"]: dict(r) for r in rows}
    assert by_title["Product Marketing Intern"]["full_description"] is not None
    assert by_title["Product Marketing Intern"]["detail_scraped_at"] is not None
    assert by_title["Growth Analyst"]["full_description"] is None
    assert by_title["Growth Analyst"]["detail_scraped_at"] is None
    close_connection(db_path)


def test_dealls_rejects_sales_executive_even_with_marketing_skills():
    sales_doc = dict(
        SAMPLE_DOC,
        role="Sales Executive",
        skills=[{"name": "CRM"}, {"name": "Business"}, {"name": "Marketing"}],
    )
    assert not is_dealls_job_eligible(sales_doc, accept_locations=["Jakarta"], max_days_old=14)


def test_dealls_enforces_max_min_experience_from_fields_requirements_and_title():
    assert not is_dealls_job_eligible(
        dict(SAMPLE_DOC, minExperience=3),
        accept_locations=["Jakarta"],
        max_min_experience=1,
    )
    assert is_dealls_job_eligible(
        dict(SAMPLE_DOC, minExperience=3),
        accept_locations=["Jakarta"],
        max_min_experience=3,
    )
    # Senior-only title rejected for fresh-grad cap, while Associate Product Manager passes
    assert not is_dealls_job_eligible(
        dict(SAMPLE_DOC, role="Product Marketing Supervisor"),
        accept_locations=["Jakarta"],
        max_min_experience=1,
    )
    assert is_dealls_job_eligible(
        dict(SAMPLE_DOC, role="Associate Product Manager"),
        accept_locations=["Jakarta"],
        max_min_experience=1,
    )
    # Detail requirements mentioning "Minimum 5+ years" rejected
    senior_detail = dict(
        SAMPLE_DETAIL,
        requirements="<ul><li>Minimum 5+ years experience in product management</li></ul>",
    )
    assert normalize_dealls_job(SAMPLE_DOC, senior_detail, max_min_experience=1) is None


def test_dealls_rejects_foreign_remote_and_non_accepted_indonesian_city():
    foreign_remote = dict(
        SAMPLE_DOC,
        workplaceType="remote",
        city={"name": "Singapore"},
        country={"name": "Singapore"},
    )
    assert not is_dealls_job_eligible(
        foreign_remote,
        accept_locations=["Jakarta", "Bandung"],
        reject_locations=["Singapore"],
        max_days_old=14,
    )

    surabaya_onsite = dict(
        SAMPLE_DOC,
        workplaceType="onSite",
        city={"name": "Surabaya"},
        country={"name": "Indonesia"},
    )
    assert not is_dealls_job_eligible(
        surabaya_onsite,
        accept_locations=["Jakarta", "Bandung"],
        reject_locations=["Singapore"],
        max_days_old=14,
    )

    # Remote listing with region-lock fine print in detail description rejected
    locked_detail = dict(
        SAMPLE_DETAIL,
        requirements="<p>Candidates must be based in Singapore.</p>",
    )
    assert normalize_dealls_job(
        dict(SAMPLE_DOC, workplaceType="remote"),
        locked_detail,
        max_min_experience=1,
    ) is None
