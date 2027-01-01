import json
from datetime import datetime, timedelta, timezone

from applypilot.database import close_connection, init_db
from applypilot.discovery.techinasia import (
    build_list_url,
    discover_techinasia,
    is_tia_job_eligible,
    normalize_tia_job,
)

RECENT_STR = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")

SAMPLE_ITEM = {
    "id": "bafac4aa-3d1d-4118-a6f5-44a6e9355f3a",
    "status": "published",
    "title": "Growth Marketing Associate",
    "is_remote": False,
    "work_arrangement": "hybrid",
    "is_salary_visible": True,
    "salary_min": 6000000,
    "salary_max": 8500000,
    "period": "monthly",
    "experience_min": 0,
    "experience_max": 1,
    "description": "<p>Own user acquisition funnels and campaign analytics.</p><ul><li>SQL &amp; GA4</li></ul>",
    "external_link": "",
    "published_at": RECENT_STR,
    "city": {
        "name": "Jakarta, Java",
        "country": {"name": "Indonesia", "alpha2": "ID"},
    },
    "company": {"name": "Contoh Tech ID"},
    "currency": {"currency_code": "IDR"},
    "job_skills": [{"name": "Growth Marketing"}, {"name": "SQL"}],
    "job_type": {"name": "Full-time"},
}


def test_build_list_url():
    url = build_list_url(page=2, per_page=30, country="Indonesia")
    assert url.startswith("https://www.techinasia.com/api/2.0/job-postings?")
    assert "page=2" in url
    assert "per_page=30" in url
    assert "country_name%5B%5D=Indonesia" in url


def test_normalize_tia_job_maps_fields_and_handles_null_nested_objects():
    job = normalize_tia_job(SAMPLE_ITEM, max_min_experience=1)
    assert job is not None
    assert job.url == "https://www.techinasia.com/jobs/bafac4aa-3d1d-4118-a6f5-44a6e9355f3a"
    assert job.title == "Growth Marketing Associate"
    assert job.company == "Contoh Tech ID"
    assert job.site == "TechInAsia"
    assert job.strategy == "techinasia_api"
    assert job.salary == "IDR 6,000,000 - 8,500,000 / monthly"
    assert "Jakarta, Java" in (job.location or "")
    assert "Hybrid" in (job.location or "")
    assert "Own user acquisition funnels" in (job.full_description or "")
    assert job.application_url == job.url
    assert job.posted_at == RECENT_STR

    # Rejects senior roles above max_min_experience
    assert normalize_tia_job(dict(SAMPLE_ITEM, experience_min=4), max_min_experience=1) is None

    # Review Focus #5: null nested dicts must not crash
    null_nested = {
        "id": "job-null-1",
        "status": "published",
        "title": "Product Intern",
        "is_remote": True,
        "work_arrangement": None,
        "is_salary_visible": True,
        "salary_min": 5000000,
        "salary_max": None,
        "experience_min": 0,
        "description": "<p>Remote product internship</p>",
        "external_link": None,
        "published_at": RECENT_STR,
        "city": None,
        "company": None,
        "currency": None,
        "job_skills": None,
        "job_type": None,
    }
    job_null = normalize_tia_job(null_nested, max_min_experience=1)
    assert job_null is not None
    assert job_null.company is None
    assert job_null.location == "Remote"
    assert job_null.salary == "5,000,000"


def test_is_tia_job_eligible_checks_freshness_title_and_location():
    job = normalize_tia_job(SAMPLE_ITEM)
    assert job is not None
    assert is_tia_job_eligible(
        job,
        SAMPLE_ITEM,
        accept_locations=["Jakarta", "Bandung"],
        reject_locations=["Singapore"],
        max_days_old=30,
    )

    old_item = dict(SAMPLE_ITEM, published_at="2020-01-01 00:00:00")
    old_job = normalize_tia_job(old_item)
    assert old_job is not None
    assert not is_tia_job_eligible(old_job, old_item, max_days_old=30)

    irrelevant_item = dict(SAMPLE_ITEM, title="Senior Forklift Mechanic", job_skills=[])
    irrelevant_job = normalize_tia_job(irrelevant_item)
    assert irrelevant_job is not None
    assert not is_tia_job_eligible(irrelevant_job, irrelevant_item, max_days_old=30)

    # Review Issue #2: Sales Executive must not slip through via generic skill tags
    sales_item = dict(
        SAMPLE_ITEM,
        title="Sales Executive",
        job_skills=[{"name": "CRM"}, {"name": "Business"}, {"name": "Marketing"}],
    )
    sales_job = normalize_tia_job(sales_item)
    assert sales_job is not None
    assert not is_tia_job_eligible(
        sales_job,
        sales_item,
        accept_locations=["Jakarta", "Bandung"],
        max_days_old=30,
    )

    # Review Issue #4: non-accepted Indonesian onsite city must not pass
    surabaya_item = dict(
        SAMPLE_ITEM,
        is_remote=False,
        work_arrangement="on-site",
        city={"name": "Surabaya, Java", "country": {"name": "Indonesia"}},
    )
    surabaya_job = normalize_tia_job(surabaya_item)
    assert surabaya_job is not None
    assert not is_tia_job_eligible(
        surabaya_job,
        surabaya_item,
        accept_locations=["Jakarta", "Bandung"],
        max_days_old=30,
    )


def test_discover_techinasia_paginates_stops_cleanly_and_persists(tmp_path):
    page2_item = dict(
        SAMPLE_ITEM,
        id="job-page-2",
        title="Product Analyst Intern",
    )
    calls = []

    def fake_get(url: str) -> str:
        calls.append(url)
        if "page=1" in url:
            return json.dumps({"data": [SAMPLE_ITEM], "current_page": 1, "last_page": 2})
        if "page=2" in url:
            return json.dumps({"data": [page2_item], "current_page": 2, "last_page": 2})
        raise AssertionError(f"Pagination did not stop at last_page: {url}")

    db_path = tmp_path / "tia.db"
    conn = init_db(db_path)
    res = discover_techinasia(
        {
            "queries": [{"query": "Product Analyst", "tier": 1}],
            "location_accept": ["Jakarta", "Bandung"],
            "discovery": {
                "adapter_config": {
                    "techinasia": {
                        "max_pages": 5,
                        "per_page": 30,
                        "max_min_experience": 1,
                        "max_days_old": 30,
                        "delay_seconds": 0,
                    }
                }
            },
        },
        http_get=fake_get,
        conn=conn,
        sleep=lambda _: None,
    )

    assert len(calls) == 2
    assert res["status"] == "ok"
    assert res["new"] == 2
    rows = conn.execute("SELECT title, full_description, detail_scraped_at FROM jobs").fetchall()
    assert len(rows) == 2
    assert all(r["full_description"] and r["detail_scraped_at"] for r in rows)
    close_connection(db_path)
