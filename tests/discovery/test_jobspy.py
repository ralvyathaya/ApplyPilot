from unittest.mock import patch

import pandas as pd

from applypilot.database import close_connection, init_db
from applypilot.discovery.jobspy import (
    _clean_str,
    _location_ok,
    run_discovery,
    store_jobspy_results,
)


def _row(**overrides):
    base = {
        "job_url": "https://www.linkedin.com/jobs/view/123",
        "title": "UI/UX Designer",
        "company": "Example Co",
        "location": "Jakarta",
        "description": "d" * 250,
        "site": "linkedin",
        "job_url_direct": None,
        "min_amount": None,
        "max_amount": None,
        "interval": None,
        "currency": None,
    }
    base.update(overrides)
    return base


def test_clean_str_rejects_sentinel_values():
    for bad in (None, "None", "none", "nan", "NaN", "null", "NaT", "", "   "):
        assert _clean_str(bad) is None
    assert _clean_str("None", "") == ""
    assert _clean_str(float("nan")) is None
    assert _clean_str("https://x.com/apply") == "https://x.com/apply"
    assert _clean_str("  padded  ") == "padded"


def test_store_jobspy_results_none_direct_url_stays_null(tmp_path):
    """Regression: job_url_direct=None used to be stored as the string 'None'."""
    db_path = tmp_path / "jobs.db"
    conn = init_db(db_path)
    df = pd.DataFrame([_row()])

    new, existing = store_jobspy_results(conn, df, "linkedin")
    assert (new, existing) == (1, 0)

    row = conn.execute("SELECT * FROM jobs").fetchone()
    assert row["application_url"] is None
    assert row["title"] == "UI/UX Designer"
    assert row["company"] == "Example Co"
    close_connection(db_path)


def test_store_jobspy_results_keeps_real_direct_url(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = init_db(db_path)
    df = pd.DataFrame([_row(job_url_direct="https://jobs.example.com/apply/1")])

    store_jobspy_results(conn, df, "indeed")

    row = conn.execute("SELECT * FROM jobs").fetchone()
    assert row["application_url"] == "https://jobs.example.com/apply/1"
    close_connection(db_path)


ACCEPT_LOCS = ["Jakarta", "Jabodetabek", "Bandung", "West Java", "Indonesia"]
REJECT_LOCS = ["United States", "USA", "Canada", "Spain", "India", "Australia"]


def test_location_ok_rejects_foreign_regions_even_when_remote():
    """Regression: remote-labeled foreign regions used to bypass the reject list."""
    assert not _location_ok("Remote - Spain", ACCEPT_LOCS, REJECT_LOCS)
    assert not _location_ok("Canada (Remote)", ACCEPT_LOCS, REJECT_LOCS)
    assert not _location_ok("United States", ACCEPT_LOCS, REJECT_LOCS)


def test_location_ok_keeps_unlabeled_remote_and_local_matches():
    assert _location_ok("Remote", ACCEPT_LOCS, REJECT_LOCS)
    assert _location_ok("Anywhere", ACCEPT_LOCS, REJECT_LOCS)
    assert _location_ok("Work from home", ACCEPT_LOCS, REJECT_LOCS)
    assert _location_ok(None, ACCEPT_LOCS, REJECT_LOCS)
    assert _location_ok("Jakarta, Indonesia", ACCEPT_LOCS, REJECT_LOCS)
    # "India" must not match inside "Indonesia".
    assert _location_ok("Bandung, West Java, Indonesia", ACCEPT_LOCS, REJECT_LOCS)
    assert not _location_ok("Surabaya, East Java", ACCEPT_LOCS, REJECT_LOCS)


def test_store_jobspy_results_reactivates_expired_job(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = init_db(db_path)
    df = pd.DataFrame([_row()])

    new1, existing1 = store_jobspy_results(conn, df, "linkedin")
    assert (new1, existing1) == (1, 0)

    conn.execute(
        "UPDATE jobs SET apply_status = 'expired', fit_score = 4 WHERE url = ?",
        ("https://www.linkedin.com/jobs/view/123",),
    )
    conn.commit()

    new2, existing2 = store_jobspy_results(conn, df, "linkedin")
    assert (new2, existing2) == (1, 0)

    row = conn.execute("SELECT apply_status, fit_score FROM jobs WHERE url = ?", ("https://www.linkedin.com/jobs/view/123",)).fetchone()
    assert row["apply_status"] is None
    assert row["fit_score"] is None
    close_connection(db_path)


def test_run_discovery_respects_adapter_config_max_tier_and_delay():
    captured = {}

    def fake_crawl(**kwargs):
        captured.update(kwargs)
        return {"new": 0, "existing": 0, "errors": 0, "db_total": 0, "queries": 0}

    cfg = {
        "sites": ["indeed", "linkedin"],
        "defaults": {"results_per_site": 50, "hours_old": 72},
        "discovery": {
            "adapter_config": {
                "jobspy": {
                    "max_tier": 2,
                    "results_per_site": 25,
                    "hours_old": 48,
                    "delay_seconds": 2.5,
                }
            }
        },
        "queries": [
            {"query": "UI/UX Designer", "tier": 1},
            {"query": "Product Analyst", "tier": 2},
            {"query": "MT Digital", "tier": 3},
        ],
        "locations": [{"location": "Jakarta, Indonesia", "remote": False}],
    }

    with patch("applypilot.discovery.jobspy._full_crawl", side_effect=fake_crawl):
        run_discovery(cfg)

    assert captured["tiers"] == [1, 2]
    assert captured["results_per_site"] == 25
    assert captured["hours_old"] == 48
    assert captured["delay_seconds"] == 2.5
