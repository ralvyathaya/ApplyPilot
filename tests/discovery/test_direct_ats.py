import pytest
from unittest.mock import MagicMock, patch

from applypilot.database import close_connection, init_db
from applypilot.discovery.direct_ats import (
    discover_direct_ats,
    fetch_ashby_jobs,
    fetch_greenhouse_jobs,
    fetch_lever_jobs,
    fetch_smartrecruiters_jobs,
    fetch_workable_jobs,
    is_job_eligible,
    load_companies,
)
from applypilot.discovery.models import DiscoveredJob


def test_load_companies_returns_bundled_registry():
    companies = load_companies()
    assert isinstance(companies, dict)
    assert len(companies) > 0
    assert "gitlab" in companies
    assert companies["gitlab"]["ats"] == "greenhouse"
    assert "linear" in companies
    assert companies["linear"]["ats"] == "ashby"
    assert "palantir" in companies
    assert companies["palantir"]["ats"] == "lever"


def test_is_job_eligible_title_and_location():
    # Eligible Indonesian role
    assert is_job_eligible(
        title="Junior UI/UX Designer",
        location_text="Jakarta, Indonesia",
        description_text="Design user interfaces",
    )

    # Eligible Remote / Worldwide role
    assert is_job_eligible(
        title="Product Designer",
        location_text="Remote - Worldwide",
        description_text="Work from anywhere with our team",
    )

    # Ineligible role due to region lock in description
    assert not is_job_eligible(
        title="UX Researcher",
        location_text="Remote",
        description_text="Must be based in the United States. US work authorization required.",
    )

    # Ineligible role due to locked location
    assert not is_job_eligible(
        title="UI Designer",
        location_text="San Francisco, CA, USA",
        description_text="Onsite design work",
        reject_locations=["USA", "United States"],
    )

    # Ineligible role due to irrelevant title
    assert not is_job_eligible(
        title="Senior Heavy Duty Truck Driver",
        location_text="Jakarta",
        description_text="Transportation and logistics",
    )

    # Cutoff test: old job exceeding max_days_old is rejected
    assert not is_job_eligible(
        title="Product Designer",
        location_text="Remote",
        description_text="Design flows",
        posted_at="2020-01-01T00:00:00Z",
        max_days_old=30,
    )


def test_fetch_greenhouse_jobs_parsing():
    sample_gh_payload = {
        "jobs": [
            {
                "id": 12345,
                "title": "Junior Product Designer",
                "absolute_url": "https://boards.greenhouse.io/example/jobs/12345",
                "location": {"name": "Remote, Indonesia"},
                "content": "<p>We are looking for a product designer.</p>",
                "updated_at": "2026-09-20T12:00:00Z",
            }
        ]
    }
    client = MagicMock()
    response = MagicMock()
    response.json.return_value = sample_gh_payload
    client.get.return_value = response

    jobs = fetch_greenhouse_jobs(client, "example", "Example Co")
    assert len(jobs) == 1
    job = jobs[0]
    assert job.title == "Junior Product Designer"
    assert job.company == "Example Co"
    assert job.site == "greenhouse"
    assert job.strategy == "direct_ats"
    assert job.location == "Remote, Indonesia"
    assert "product designer" in (job.full_description or "")
    assert job.application_url == "https://boards.greenhouse.io/example/jobs/12345"
    assert job.posted_at == "2026-09-20T12:00:00Z"


def test_fetch_ashby_jobs_parsing():
    sample_ashby_payload = {
        "jobs": [
            {
                "id": "ashby-99",
                "title": "UI Designer",
                "jobUrl": "https://jobs.ashbyhq.com/example/ashby-99",
                "applyUrl": "https://jobs.ashbyhq.com/example/ashby-99/apply",
                "location": "Jakarta",
                "isRemote": True,
                "descriptionPlain": "Full job description text",
                "publishedAt": "2026-09-22T08:00:00Z",
            }
        ]
    }
    client = MagicMock()
    response = MagicMock()
    response.json.return_value = sample_ashby_payload
    client.get.return_value = response

    jobs = fetch_ashby_jobs(client, "example", "Example Co")
    assert len(jobs) == 1
    job = jobs[0]
    assert job.title == "UI Designer"
    assert job.site == "ashby"
    assert job.location == "Jakarta (Remote)"
    assert job.application_url == "https://jobs.ashbyhq.com/example/ashby-99/apply"
    assert job.full_description == "Full job description text"
    assert job.posted_at == "2026-09-22T08:00:00Z"


def test_fetch_lever_jobs_parsing():
    sample_lever_payload = [
        {
            "id": "lever-11",
            "text": "Product Designer, Associate",
            "hostedUrl": "https://jobs.lever.co/example/lever-11",
            "applyUrl": "https://jobs.lever.co/example/lever-11/apply",
            "categories": {"location": "Remote"},
            "workplaceType": "remote",
            "description": "<p>Design systems and components.</p>",
            "createdAt": 1726000000000,
        }
    ]
    client = MagicMock()
    response = MagicMock()
    response.json.return_value = sample_lever_payload
    client.get.return_value = response

    jobs = fetch_lever_jobs(client, "example", "Example Co")
    assert len(jobs) == 1
    job = jobs[0]
    assert job.title == "Product Designer, Associate"
    assert job.site == "lever"
    assert job.location == "Remote (Remote)" or "Remote" in (job.location or "")
    assert job.application_url == "https://jobs.lever.co/example/lever-11/apply"
    assert "Design systems" in (job.full_description or "")
    assert job.posted_at is not None


def test_discover_direct_ats_with_mocked_network(tmp_path):
    test_db = tmp_path / "test.db"
    conn = init_db(test_db)

    mock_job = DiscoveredJob(
        url="https://boards.greenhouse.io/mock/jobs/1",
        title="Junior UI/UX Designer",
        site="greenhouse",
        strategy="direct_ats",
        company="Mock Co",
        location="Jakarta, Indonesia",
        full_description="Great junior role",
        application_url="https://boards.greenhouse.io/mock/jobs/1",
    )

    with patch("applypilot.discovery.direct_ats.fetch_company_jobs", return_value=[mock_job]):
        search_config = {
            "discovery": {
                "adapter_config": {
                    "direct_ats": {"companies": ["gitlab"], "max_tier": 1}
                }
            },
            "queries": [{"query": "Junior UI/UX Designer", "tier": 1}],
            "location_accept": ["Jakarta"],
        }
        res = discover_direct_ats(search_config, conn=conn)
        assert res["status"] == "ok"
        assert res["discovered"] == 1
        assert res["new"] == 1
        assert res["duplicates"] == 0

    close_connection(test_db)


def test_load_companies_includes_indonesia_employers():
    companies = load_companies()
    for key, expected_ats in (
        ("xendit", "greenhouse"),
        ("acommerce", "greenhouse"),
        ("airwallex", "ashby"),
        ("ninjavan", "lever"),
        ("grab", "smartrecruiters"),
        ("cermati", "smartrecruiters"),
        ("ajaib", "workable"),
        ("amartha", "workable"),
    ):
        assert key in companies, f"Missing Indonesia employer '{key}'"
        assert companies[key]["ats"] == expected_ats


def test_fetch_smartrecruiters_jobs_prefilters_before_detail_fetch():
    list_payload = {
        "totalFound": 3,
        "content": [
            {
                "id": "sr-1",
                "name": "Product Analyst",
                "releasedDate": "2026-12-31T04:24:28Z",
                "location": {"city": "Jakarta", "country": "id", "fullLocation": "Jakarta, Indonesia", "remote": False},
                "ref": "https://api.smartrecruiters.com/v1/companies/Cermaticom/postings/sr-1",
            },
            {
                "id": "sr-2",
                "name": "Growth Marketing Associate",
                "releasedDate": "2026-12-31T04:24:28Z",
                "location": {"city": "Jakarta", "country": "id", "fullLocation": "Jakarta, Indonesia", "remote": False},
                "ref": "https://api.smartrecruiters.com/v1/companies/Cermaticom/postings/sr-2",
            },
            {
                "id": "sr-3",
                "name": "Forklift Operator",
                "releasedDate": "2026-12-31T04:24:28Z",
                "location": {"city": "Berlin", "country": "de", "fullLocation": "Berlin, Germany", "remote": False},
                "ref": "https://api.smartrecruiters.com/v1/companies/Cermaticom/postings/sr-3",
            },
        ],
    }
    detail_payload = {
        "id": "sr-1",
        "name": "Product Analyst",
        "postingUrl": "https://jobs.smartrecruiters.com/Cermaticom/sr-1-product-analyst",
        "applyUrl": "https://jobs.smartrecruiters.com/Cermaticom/sr-1-product-analyst?oga=true",
        "jobAd": {
            "sections": {
                "jobDescription": {"text": "<p>Analyze funnel metrics and SQL cohorts.</p>"},
                "qualifications": {"text": "<p>Fresh graduate welcome.</p>"},
            }
        },
    }

    called_urls = []

    def fake_get(url, timeout=15.0):
        called_urls.append(url)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "/postings?" in url or url.endswith("/postings"):
            resp.json.return_value = list_payload
            return resp
        if url.endswith("/sr-1"):
            resp.json.return_value = detail_payload
            return resp
        if url.endswith("/sr-2"):
            raise RuntimeError("transient 404 on sr-2")
        raise AssertionError(f"Should not fetch ineligible detail: {url}")

    client = MagicMock()
    client.get.side_effect = fake_get

    jobs = fetch_smartrecruiters_jobs(
        client,
        "Cermaticom",
        "Cermati",
        prefilter=lambda title, loc, posted: "jakarta" in (loc or "").lower() and "forklift" not in title.lower(),
    )

    assert not any("sr-3" in u for u in called_urls)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.site == "smartrecruiters"
    assert job.company == "Cermati"
    assert job.url == "https://jobs.smartrecruiters.com/Cermaticom/sr-1-product-analyst"
    assert job.application_url == "https://jobs.smartrecruiters.com/Cermaticom/sr-1-product-analyst?oga=true"
    assert "Analyze funnel metrics" in (job.full_description or "")
    assert "Fresh graduate welcome" in (job.full_description or "")


def test_fetch_workable_jobs_prefilters_before_detail_fetch():
    list_payload = {
        "total": 2,
        "results": [
            {
                "id": 1,
                "shortcode": "ABC123",
                "title": "Product Marketing Associate",
                "remote": False,
                "location": {"city": "South Jakarta", "country": "Indonesia"},
                "published": "2026-12-31T00:00:00Z",
            },
            {
                "id": 2,
                "shortcode": "SKIP99",
                "title": "Warehouse Guard",
                "remote": False,
                "location": {"city": "London", "country": "United Kingdom"},
                "published": "2026-12-31T00:00:00Z",
            },
        ],
    }
    detail_payload = {
        "shortcode": "ABC123",
        "title": "Product Marketing Associate",
        "description": "<p>Drive lifecycle campaigns and go-to-market launches.</p>",
        "requirements": "<p>Digital Business or Marketing fresh graduate.</p>",
    }

    post_resp = MagicMock()
    post_resp.raise_for_status.return_value = None
    post_resp.json.return_value = list_payload

    get_calls = []

    def fake_get(url, timeout=15.0):
        get_calls.append(url)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = detail_payload
        return resp

    client = MagicMock()
    client.post.return_value = post_resp
    client.get.side_effect = fake_get

    jobs = fetch_workable_jobs(
        client,
        "ajaib",
        "Ajaib",
        prefilter=lambda title, loc, posted: "indonesia" in (loc or "").lower(),
    )

    assert len(get_calls) == 1
    assert "ABC123" in get_calls[0]
    assert len(jobs) == 1
    job = jobs[0]
    assert job.site == "workable"
    assert job.company == "Ajaib"
    assert job.url == "https://apply.workable.com/ajaib/j/ABC123/"
    assert job.application_url == "https://apply.workable.com/ajaib/j/ABC123/apply/"
    assert "Drive lifecycle campaigns" in (job.full_description or "")
    assert "Digital Business or Marketing" in (job.full_description or "")


def test_is_job_eligible_rejects_non_accepted_indonesian_onsite_city():
    assert not is_job_eligible(
        title="Product Analyst",
        location_text="Surabaya, Indonesia",
        description_text="Onsite analytics role in Surabaya.",
        accept_locations=["Jakarta", "Bandung"],
    )
    assert is_job_eligible(
        title="Product Analyst",
        location_text="Indonesia",
        description_text="Country-level Indonesia role.",
        accept_locations=["Jakarta", "Bandung"],
    )
    assert is_job_eligible(
        title="Product Analyst",
        location_text="Remote, Indonesia",
        description_text="Work from anywhere in Indonesia.",
        accept_locations=["Jakarta", "Bandung"],
    )


def test_fetch_workable_and_smartrecruiters_warn_on_page_cap_truncation(caplog):
    import logging

    # Workable truncation when nextPage remains after max_pages
    wk_resp = MagicMock()
    wk_resp.raise_for_status.return_value = None
    wk_resp.json.return_value = {
        "total": 200,
        "nextPage": "cursor-page-2",
        "results": [
            {
                "shortcode": "W1",
                "title": "Product Analyst",
                "remote": False,
                "location": {"city": "Jakarta", "country": "Indonesia"},
            }
        ],
    }
    wk_detail = MagicMock()
    wk_detail.raise_for_status.return_value = None
    wk_detail.json.return_value = {"description": "<p>Desc</p>"}
    wk_client = MagicMock()
    wk_client.post.return_value = wk_resp
    wk_client.get.return_value = wk_detail

    sleeps = []
    with caplog.at_level(logging.WARNING):
        fetch_workable_jobs(
            wk_client,
            "amartha",
            "Amartha",
            max_pages=1,
            detail_delay_seconds=0.25,
            sleep=sleeps.append,
        )
    assert any("truncat" in rec.message.lower() or "max_pages" in rec.message.lower() for rec in caplog.records)
    assert sleeps == [0.25]

    caplog.clear()
    sr_resp = MagicMock()
    sr_resp.raise_for_status.return_value = None
    sr_resp.json.return_value = {
        "totalFound": 250,
        "content": [
            {
                "id": "s1",
                "name": "Product Analyst",
                "location": {"fullLocation": "Jakarta, Indonesia"},
                "ref": "https://api.smartrecruiters.com/v1/companies/Grab/postings/s1",
            }
        ] * 100,
    }
    sr_client = MagicMock()
    sr_client.get.return_value = sr_resp
    with caplog.at_level(logging.WARNING):
        fetch_smartrecruiters_jobs(
            sr_client,
            "Grab",
            "Grab",
            prefilter=lambda *_: False,
            max_pages=1,
        )
    assert any("truncat" in rec.message.lower() or "max_pages" in rec.message.lower() for rec in caplog.records)
