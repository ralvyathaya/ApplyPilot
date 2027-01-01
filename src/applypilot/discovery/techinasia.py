"""Discovery adapter for Tech in Asia Jobs Indonesia via public JSON API.

Tech in Asia serves active Indonesian startup/tech postings with full HTML
descriptions, experience ranges, work arrangement, and salary directly in its
paginated /api/2.0/job-postings endpoint. Zero browser and zero LLM enrichment
calls are needed.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlencode

import httpx

from applypilot import config
from applypilot.database import init_db, store_discovered_jobs
from applypilot.discovery._util import (
    adapter_config,
    clean_html_text,
    published_within_days,
    selected_queries,
)
from applypilot.discovery.models import DiscoveredJob
from applypilot.discovery.remoteboards import (
    location_is_worldwide,
    region_lock_detected,
    title_is_relevant,
)

log = logging.getLogger(__name__)

API_URL = "https://www.techinasia.com/api/2.0/job-postings"
WEB_BASE = "https://www.techinasia.com"
DEFAULT_PER_PAGE = 30
DEFAULT_MAX_PAGES = 10
DEFAULT_MAX_MIN_EXPERIENCE = 1
DEFAULT_MAX_DAYS_OLD = 30
DEFAULT_DELAY = 0.5
DEFAULT_TIMEOUT = 15.0
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
)


def build_list_url(
    page: int = 1,
    per_page: int = DEFAULT_PER_PAGE,
    country: str = "Indonesia",
) -> str:
    """Build a Tech in Asia paginated Indonesia job postings API URL."""
    params = [
        ("page", str(max(1, int(page)))),
        ("per_page", str(max(1, int(per_page)))),
        ("country_name[]", str(country)),
    ]
    return f"{API_URL}?{urlencode(params)}"


def _format_salary(item: dict[str, Any]) -> str | None:
    if item.get("is_salary_visible") is False:
        return None
    low = item.get("salary_min")
    high = item.get("salary_max")
    if low is None and high is None:
        return None
    currency_obj = item.get("currency")
    curr = (
        currency_obj.get("currency_code") or currency_obj.get("currency_symbol") or ""
        if isinstance(currency_obj, dict)
        else ""
    )
    period = str(item.get("period") or "").strip()
    try:
        if low is not None and high is not None and int(high) > 0:
            base = f"{curr} {int(low):,} - {int(high):,}".strip()
        elif low is not None and int(low) > 0:
            base = f"{curr} {int(low):,}".strip()
        elif high is not None and int(high) > 0:
            base = f"{curr} {int(high):,}".strip()
        else:
            return None
    except (TypeError, ValueError):
        return None
    return f"{base} / {period}" if period else base


def _format_location(item: dict[str, Any]) -> str | None:
    city_obj = item.get("city") if isinstance(item.get("city"), dict) else {}
    country_obj = city_obj.get("country") if isinstance(city_obj.get("country"), dict) else {}
    city_name = str(city_obj.get("name") or "").strip()
    country_name = str(country_obj.get("name") or "").strip()

    base = city_name or country_name or None
    extras: list[str] = []
    if item.get("is_remote"):
        extras.append("Remote")
    arrangement = str(item.get("work_arrangement") or "").strip()
    if arrangement and arrangement.lower() != "remote":
        extras.append(arrangement.replace("-", " ").title())
    job_type = item.get("job_type")
    if isinstance(job_type, dict) and job_type.get("name"):
        extras.append(str(job_type["name"]).strip())

    if extras:
        suffix = ", ".join(dict.fromkeys(extras))
        return f"{base} ({suffix})" if base else suffix
    return base


def normalize_tia_job(
    item: dict[str, Any],
    *,
    max_min_experience: int = DEFAULT_MAX_MIN_EXPERIENCE,
) -> DiscoveredJob | None:
    """Normalize one Tech in Asia API posting; None when unusable or too senior."""
    if not isinstance(item, dict):
        return None
    status = str(item.get("status") or "published").strip().lower()
    if status not in ("published", "active", "open", ""):
        return None

    job_id = item.get("id")
    title = str(item.get("title") or "").strip()
    if not job_id or not title:
        return None

    exp_min = item.get("experience_min")
    if isinstance(exp_min, (int, float)) and max_min_experience >= 0 and exp_min > max_min_experience:
        return None

    company_obj = item.get("company") if isinstance(item.get("company"), dict) else {}
    company_name = str(company_obj.get("name") or "").strip() or None

    full_desc = clean_html_text(item.get("description"))
    short_desc = full_desc[:500] if full_desc else None

    job_url = f"{WEB_BASE}/jobs/{job_id}"
    ext_link = str(item.get("external_link") or "").strip()
    app_url = ext_link if ext_link.startswith(("http://", "https://")) else job_url
    posted_at = item.get("published_at") or item.get("updated_at") or item.get("created_at")

    return DiscoveredJob(
        url=job_url,
        title=title,
        company=company_name,
        salary=_format_salary(item),
        description=short_desc,
        location=_format_location(item),
        site="TechInAsia",
        strategy="techinasia_api",
        full_description=full_desc,
        application_url=app_url,
        posted_at=str(posted_at) if posted_at else None,
    )


def is_tia_job_eligible(
    job: DiscoveredJob,
    item: dict[str, Any],
    *,
    search_queries: list[str] | None = None,
    accept_locations: list[str] | None = None,
    reject_locations: list[str] | None = None,
    max_days_old: int = DEFAULT_MAX_DAYS_OLD,
) -> bool:
    """Filter Tech in Asia postings by freshness, role relevance, and location."""
    if max_days_old > 0 and job.posted_at:
        if not published_within_days(job.posted_at, max_days_old):
            return False

    title_lower = job.title.lower()
    matches_token = title_is_relevant(job.title)
    matches_query = False
    if search_queries:
        for q in search_queries:
            q_words = [w for w in q.lower().split() if len(w) > 2]
            if q_words and all(w in title_lower for w in q_words):
                matches_query = True
                break
    if not (matches_token or matches_query):
        return False

    loc_lower = (job.location or "").lower()
    reject = reject_locations or []
    if bool(item.get("is_remote")):
        if any(r.lower() in loc_lower for r in reject):
            return False
        if region_lock_detected(job.location, job.full_description):
            return False
        return True

    accept = accept_locations or ["jakarta", "jabodetabek", "bandung", "west java", "tangerang", "bekasi", "depok", "bogor"]
    if any(a.lower() in loc_lower for a in accept):
        return True

    if any(r.lower() in loc_lower for r in reject):
        return False

    city_obj = item.get("city") if isinstance(item.get("city"), dict) else {}
    city_name = str(city_obj.get("name") or "").strip()
    if city_name:
        return False

    return location_is_worldwide(job.location) and not region_lock_detected(job.location, job.full_description)


def _discover_with_http(
    search_config: dict[str, Any],
    http_get: Callable[[str], str],
    conn: Any,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    settings = adapter_config(search_config, "techinasia")
    max_tier = int(settings.get("max_tier", 2))
    max_pages = max(1, int(settings.get("max_pages", DEFAULT_MAX_PAGES)))
    per_page = max(1, int(settings.get("per_page", DEFAULT_PER_PAGE)))
    max_min_experience = int(settings.get("max_min_experience", DEFAULT_MAX_MIN_EXPERIENCE))
    max_days_old = int(settings.get("max_days_old", DEFAULT_MAX_DAYS_OLD))
    delay = max(0.0, float(settings.get("delay_seconds", DEFAULT_DELAY)))
    country = str(settings.get("country", "Indonesia"))

    queries = selected_queries(search_config, max_tier)
    accept_loc = search_config.get("location_accept")
    reject_loc = search_config.get("location_reject_non_remote")

    found = new = existing = errors = pages_fetched = 0
    seen_urls: set[str] = set()

    for page in range(1, max_pages + 1):
        try:
            payload = json.loads(http_get(build_list_url(page=page, per_page=per_page, country=country)))
        except Exception as exc:  # noqa: BLE001
            errors += 1
            log.warning("TechInAsia page %d failed: %s", page, exc)
            break

        pages_fetched += 1
        items = payload.get("data") if isinstance(payload, dict) else []
        if not isinstance(items, list) or not items:
            break

        batch: list[DiscoveredJob] = []
        for item in items:
            job = normalize_tia_job(item, max_min_experience=max_min_experience)
            if job is None or job.url in seen_urls:
                continue
            if not is_tia_job_eligible(
                job,
                item,
                search_queries=queries,
                accept_locations=accept_loc,
                reject_locations=reject_loc,
                max_days_old=max_days_old,
            ):
                continue
            seen_urls.add(job.url)
            batch.append(job)

        found += len(batch)
        inserted, duplicates = store_discovered_jobs(conn, batch)
        new += inserted
        existing += duplicates

        last_page = payload.get("last_page") if isinstance(payload, dict) else None
        if isinstance(last_page, int) and page >= last_page:
            break
        if delay and page < max_pages:
            sleep(delay)

    status = "error" if errors and pages_fetched == 0 else "partial" if errors else "ok"
    return {
        "status": status,
        "found": found,
        "new": new,
        "existing": existing,
        "errors": errors,
        "pages": pages_fetched,
    }


def discover_techinasia(
    search_config: dict | None = None,
    *,
    http_get: Callable[[str], str] | None = None,
    conn=None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Discover Tech in Asia Indonesia jobs and persist normalized records."""
    search_config = search_config if search_config is not None else config.load_search_config()
    conn = conn or init_db()

    if http_get is not None:
        return _discover_with_http(search_config, http_get, conn, sleep)

    settings = adapter_config(search_config, "techinasia")
    timeout = float(settings.get("timeout_seconds", DEFAULT_TIMEOUT))

    with httpx.Client(
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=timeout,
        follow_redirects=True,
    ) as client:

        def _get(url: str) -> str:
            response = client.get(url)
            response.raise_for_status()
            return response.text

        return _discover_with_http(search_config, _get, conn, sleep)
