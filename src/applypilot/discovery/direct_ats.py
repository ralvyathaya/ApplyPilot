"""Discovery adapter for direct company career portals via public ATS APIs.

Scrapes verified company postings directly from ATS engines:
  - Greenhouse: boards-api.greenhouse.io
  - Ashby: api.ashbyhq.com/posting-api
  - Lever: api.lever.co/v0/postings

Zero bot challenges, zero recruiter spam, 100% genuine active jobs directly
from the employer's HR system.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import yaml

from applypilot import config
from applypilot.config import APP_DIR, CONFIG_DIR
from applypilot.database import get_connection, init_db, store_discovered_jobs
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

DEFAULT_TIMEOUT = 15.0
DEFAULT_MAX_WORKERS = 5
DEFAULT_MAX_DAYS_OLD = 30
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def load_companies(custom_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load company registry from user APP_DIR or package CONFIG_DIR."""
    candidates = [
        custom_path,
        APP_DIR / "companies.yaml",
        CONFIG_DIR / "companies.yaml",
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            try:
                data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
                companies = data.get("companies") or {}
                if companies:
                    log.debug("Loaded %d companies from %s", len(companies), candidate)
                    return companies
            except Exception as exc:
                log.warning("Failed to load companies from %s: %s", candidate, exc)

    log.warning("No companies.yaml found in %s or %s", APP_DIR, CONFIG_DIR)
    return {}


def is_job_eligible(
    title: str,
    location_text: str | None,
    description_text: str | None,
    search_queries: list[str] | None = None,
    accept_locations: list[str] | None = None,
    reject_locations: list[str] | None = None,
    posted_at: str | None = None,
    max_days_old: int = 0,
) -> bool:
    """Filter jobs by title relevance, posting date, and location suitability."""
    # 0. Cutoff date check (undated postings pass)
    if max_days_old > 0 and posted_at:
        if not published_within_days(posted_at, max_days_old):
            return False

    # 1. Title relevance
    title_lower = title.lower()
    matches_token = title_is_relevant(title)
    matches_query = False
    if search_queries:
        for q in search_queries:
            q_words = [w for w in q.lower().split() if len(w) > 2]
            if q_words and all(w in title_lower for w in q_words):
                matches_query = True
                break

    if not (matches_token or matches_query):
        return False

    # 2. Location filtering
    loc_clean = (location_text or "").strip()
    loc_lower = loc_clean.lower()

    # Explicit accept matches (e.g. Indonesia, Jakarta, Bandung, West Java)
    accept = accept_locations or ["indonesia", "jakarta", "bandung", "west java"]
    if any(a.lower() in loc_lower for a in accept):
        return True

    # Country-level "Indonesia" without a specific rejected/non-accepted city
    if loc_lower in ("indonesia", "id"):
        return True

    # Worldwide / open remote check (avoid accepting non-remote non-accepted Indonesian cities like "Surabaya, Indonesia")
    is_remote_or_global = any(
        tok in loc_lower for tok in ("remote", "worldwide", "anywhere", "global", "distributed", "wfh")
    )
    if is_remote_or_global and location_is_worldwide(loc_clean):
        if region_lock_detected(loc_clean, description_text):
            return False
        return True

    # If location explicitly matches a reject region (e.g. US, UK, Germany) without remote/Indonesia
    reject = reject_locations or []
    if any(r.lower() in loc_lower for r in reject):
        return False

    # If location is empty, check description for lock phrases
    if not loc_clean:
        return not region_lock_detected(title, description_text)

    return False


def fetch_greenhouse_jobs(
    client: httpx.Client,
    slug: str,
    company_name: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[DiscoveredJob]:
    """Fetch jobs from Greenhouse public JSON API."""
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    resp = client.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json() or {}

    jobs: list[DiscoveredJob] = []
    for item in payload.get("jobs", []):
        job_url = item.get("absolute_url")
        title = item.get("title")
        if not job_url or not title:
            continue

        loc_data = item.get("location")
        loc_str = loc_data.get("name") if isinstance(loc_data, dict) else (str(loc_data) if loc_data else None)
        desc = clean_html_text(item.get("content"))
        posted_at = item.get("updated_at") or item.get("first_published")

        jobs.append(
            DiscoveredJob(
                url=job_url,
                title=title.strip(),
                site="greenhouse",
                strategy="direct_ats",
                company=company_name,
                location=loc_str.strip() if loc_str else None,
                full_description=desc,
                application_url=job_url,
                posted_at=posted_at,
            )
        )
    return jobs


def fetch_ashby_jobs(
    client: httpx.Client,
    slug: str,
    company_name: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[DiscoveredJob]:
    """Fetch jobs from Ashby public JSON API."""
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    resp = client.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json() or {}

    jobs: list[DiscoveredJob] = []
    for item in payload.get("jobs", []):
        job_url = item.get("jobUrl")
        title = item.get("title")
        if not job_url or not title:
            continue

        loc = item.get("location") or ""
        is_remote = item.get("isRemote")
        if is_remote and loc:
            location_str = f"{loc} (Remote)"
        elif is_remote:
            location_str = "Remote"
        else:
            location_str = loc or None

        desc_plain = item.get("descriptionPlain")
        desc = desc_plain.strip() if desc_plain else clean_html_text(item.get("descriptionHtml"))
        app_url = item.get("applyUrl") or job_url
        posted_at = item.get("publishedAt")

        jobs.append(
            DiscoveredJob(
                url=job_url,
                title=title.strip(),
                site="ashby",
                strategy="direct_ats",
                company=company_name,
                location=location_str.strip() if location_str else None,
                full_description=desc,
                application_url=app_url,
                posted_at=posted_at,
            )
        )
    return jobs


def fetch_lever_jobs(
    client: httpx.Client,
    slug: str,
    company_name: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[DiscoveredJob]:
    """Fetch jobs from Lever public JSON API."""
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    resp = client.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json() or []
    if not isinstance(payload, list):
        return []

    jobs: list[DiscoveredJob] = []
    for item in payload:
        job_url = item.get("hostedUrl")
        title = item.get("text")
        if not job_url or not title:
            continue

        categories = item.get("categories") or {}
        location_str = categories.get("location")
        workplace_type = item.get("workplaceType")
        if workplace_type and workplace_type.lower() == "remote" and location_str:
            location_str = f"{location_str} (Remote)"
        elif workplace_type and workplace_type.lower() == "remote":
            location_str = "Remote"

        desc_plain = item.get("descriptionPlain")
        desc = desc_plain.strip() if desc_plain else clean_html_text(item.get("description"))
        app_url = item.get("applyUrl") or job_url

        created_at = item.get("createdAt")
        posted_at = None
        if created_at and isinstance(created_at, (int, float)):
            try:
                posted_at = datetime.fromtimestamp(created_at / 1000.0, tz=timezone.utc).isoformat()
            except (ValueError, OSError):
                posted_at = None
        elif created_at:
            posted_at = str(created_at)

        jobs.append(
            DiscoveredJob(
                url=job_url,
                title=title.strip(),
                site="lever",
                strategy="direct_ats",
                company=company_name,
                location=location_str.strip() if location_str else None,
                full_description=desc,
                application_url=app_url,
                posted_at=posted_at,
            )
        )
    return jobs


def _format_sr_location(loc: Any) -> str | None:
    if not isinstance(loc, dict):
        return str(loc).strip() if loc else None
    base = loc.get("fullLocation")
    if not base:
        parts = [p for p in (loc.get("city"), loc.get("region"), loc.get("country")) if p]
        base = ", ".join(str(p) for p in parts)
    tags = []
    if loc.get("remote"):
        tags.append("Remote")
    if loc.get("hybrid"):
        tags.append("Hybrid")
    if tags:
        suffix = ", ".join(tags)
        return f"{base} ({suffix})" if base else suffix
    return str(base).strip() if base else None


def fetch_smartrecruiters_jobs(
    client: httpx.Client,
    slug: str,
    company_name: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    prefilter: Callable[[str, str | None, str | None], bool] | None = None,
    query: str | None = None,
    max_pages: int = 5,
    detail_delay_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[DiscoveredJob]:
    """Fetch jobs from SmartRecruiters public JSON API with pre-detail filtering."""
    jobs: list[DiscoveredJob] = []
    limit = 100
    offset = 0
    total_found = 0
    reached_end = False

    for _ in range(max(1, max_pages)):
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if query:
            params["q"] = query
        url = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings?{urlencode(params)}"
        resp = client.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        content = payload.get("content") or []
        if not isinstance(content, list) or not content:
            reached_end = True
            break

        for item in content:
            if not isinstance(item, dict):
                continue
            title = str(item.get("name") or "").strip()
            posting_id = item.get("id")
            if not title or not posting_id:
                continue
            loc_str = _format_sr_location(item.get("location"))
            posted_at = item.get("releasedDate")

            if prefilter is not None and not prefilter(title, loc_str, posted_at):
                continue

            detail_url = item.get("ref") or (
                f"https://api.smartrecruiters.com/v1/companies/{slug}/postings/{posting_id}"
            )
            try:
                d_resp = client.get(detail_url, timeout=timeout)
                d_resp.raise_for_status()
                detail = d_resp.json() or {}
            except Exception as exc:  # noqa: BLE001
                log.debug("SmartRecruiters detail skipped for %s/%s: %s", slug, posting_id, exc)
                continue

            if detail_delay_seconds > 0:
                sleep(detail_delay_seconds)

            sections = ((detail.get("jobAd") or {}).get("sections") or {})
            desc_parts = []
            for key in ("companyDescription", "jobDescription", "qualifications", "additionalInformation"):
                sec = sections.get(key)
                html_text = sec.get("text") if isinstance(sec, dict) else (sec if isinstance(sec, str) else None)
                cleaned = clean_html_text(html_text)
                if cleaned:
                    desc_parts.append(cleaned)
            full_desc = "\n\n".join(desc_parts) or None

            job_url = detail.get("postingUrl") or f"https://jobs.smartrecruiters.com/{slug}/{posting_id}"
            app_url = detail.get("applyUrl") or job_url

            jobs.append(
                DiscoveredJob(
                    url=str(job_url),
                    title=title,
                    site="smartrecruiters",
                    strategy="direct_ats",
                    company=company_name,
                    location=loc_str,
                    description=(full_desc[:500] if full_desc else None),
                    full_description=full_desc,
                    application_url=str(app_url),
                    posted_at=str(posted_at) if posted_at else None,
                )
            )

        offset += len(content)
        total_found = int(payload.get("totalFound") or 0)
        if len(content) < limit or (total_found and offset >= total_found):
            reached_end = True
            break

    if not reached_end and total_found and offset < total_found:
        log.warning(
            "SmartRecruiters '%s' truncated at max_pages=%d (%d/%d postings fetched)",
            slug,
            max_pages,
            offset,
            total_found,
        )

    return jobs


def _format_workable_location(item: dict[str, Any]) -> str | None:
    loc = item.get("location")
    parts: list[str] = []
    if isinstance(loc, dict):
        for k in ("city", "region", "country"):
            if loc.get(k):
                parts.append(str(loc[k]).strip())
    elif isinstance(loc, str) and loc.strip():
        parts.append(loc.strip())
    base = ", ".join(dict.fromkeys(parts)) or None
    if item.get("remote"):
        return f"{base} (Remote)" if base else "Remote"
    return base


def fetch_workable_jobs(
    client: httpx.Client,
    slug: str,
    company_name: str,
    timeout: float = DEFAULT_TIMEOUT,
    *,
    prefilter: Callable[[str, str | None, str | None], bool] | None = None,
    max_pages: int = 10,
    detail_delay_seconds: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[DiscoveredJob]:
    """Fetch jobs from Workable public v3 list + v2 detail APIs with pre-filtering."""
    jobs: list[DiscoveredJob] = []
    next_token: str | None = None
    pages_fetched = 0

    for _ in range(max(1, max_pages)):
        body: dict[str, Any] = {
            "query": "",
            "location": [],
            "department": [],
            "worktype": [],
            "remote": [],
        }
        if next_token:
            body["token"] = next_token

        url = f"https://apply.workable.com/api/v3/accounts/{slug}/jobs"
        resp = client.post(url, json=body, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json() or {}
        pages_fetched += 1
        results = payload.get("results") or []
        if not isinstance(results, list) or not results:
            next_token = None
            break

        for item in results:
            if not isinstance(item, dict):
                continue
            shortcode = str(item.get("shortcode") or "").strip()
            title = str(item.get("title") or "").strip()
            if not shortcode or not title:
                continue

            loc_str = _format_workable_location(item)
            posted_at = item.get("published")
            if prefilter is not None and not prefilter(title, loc_str, posted_at):
                continue

            detail_url = f"https://apply.workable.com/api/v2/accounts/{slug}/jobs/{shortcode}"
            try:
                d_resp = client.get(detail_url, timeout=timeout)
                d_resp.raise_for_status()
                detail = d_resp.json() or {}
            except Exception as exc:  # noqa: BLE001
                log.debug("Workable detail skipped for %s/%s: %s", slug, shortcode, exc)
                continue

            if detail_delay_seconds > 0:
                sleep(detail_delay_seconds)

            desc_parts = []
            for label, key in (("", "description"), ("Requirements:\n", "requirements"), ("Benefits:\n", "benefits")):
                cleaned = clean_html_text(detail.get(key))
                if cleaned:
                    desc_parts.append(f"{label}{cleaned}")
            full_desc = "\n\n".join(desc_parts) or None

            job_url = f"https://apply.workable.com/{slug}/j/{shortcode}/"
            app_url = f"https://apply.workable.com/{slug}/j/{shortcode}/apply/"

            jobs.append(
                DiscoveredJob(
                    url=job_url,
                    title=title,
                    site="workable",
                    strategy="direct_ats",
                    company=company_name,
                    location=loc_str,
                    description=(full_desc[:500] if full_desc else None),
                    full_description=full_desc,
                    application_url=app_url,
                    posted_at=str(posted_at) if posted_at else None,
                )
            )

        next_token = payload.get("nextPage")
        if not next_token:
            break

    if next_token:
        log.warning(
            "Workable '%s' truncated at max_pages=%d (%d pages fetched, more results remain)",
            slug,
            max_pages,
            pages_fetched,
        )

    return jobs


def fetch_company_jobs(
    client: httpx.Client,
    company_info: dict[str, Any],
    timeout: float = DEFAULT_TIMEOUT,
    *,
    prefilter: Callable[[str, str | None, str | None], bool] | None = None,
    max_pages: int | None = None,
    detail_delay_seconds: float = 0.0,
) -> list[DiscoveredJob]:
    """Route company fetch according to ATS type."""
    ats = str(company_info.get("ats") or "").lower().strip()
    slug = str(company_info.get("slug") or "").strip()
    name = str(company_info.get("name") or slug)

    if not slug:
        return []

    comp_max_pages = company_info.get("max_pages") or max_pages

    if ats == "greenhouse":
        return fetch_greenhouse_jobs(client, slug, name, timeout=timeout)
    elif ats == "ashby":
        return fetch_ashby_jobs(client, slug, name, timeout=timeout)
    elif ats == "lever":
        return fetch_lever_jobs(client, slug, name, timeout=timeout)
    elif ats == "smartrecruiters":
        return fetch_smartrecruiters_jobs(
            client,
            slug,
            name,
            timeout=timeout,
            prefilter=prefilter,
            query=company_info.get("query"),
            max_pages=int(comp_max_pages) if comp_max_pages else 5,
            detail_delay_seconds=detail_delay_seconds,
        )
    elif ats == "workable":
        return fetch_workable_jobs(
            client,
            slug,
            name,
            timeout=timeout,
            prefilter=prefilter,
            max_pages=int(comp_max_pages) if comp_max_pages else 10,
            detail_delay_seconds=detail_delay_seconds,
        )
    else:
        log.warning("Unsupported ATS type '%s' for company '%s'", ats, name)
        return []


def discover_direct_ats(
    search_config: dict | None = None,
    conn: Any | None = None,
) -> dict[str, Any]:
    """Run Direct ATS discovery across configured company portals."""
    cfg = search_config or config.load_search_config()
    adapter_cfg = adapter_config(cfg, "direct_ats")

    max_tier = int(adapter_cfg.get("max_tier", 2))
    max_days_old = int(adapter_cfg.get("max_days_old", DEFAULT_MAX_DAYS_OLD))
    timeout = float(adapter_cfg.get("timeout_seconds", DEFAULT_TIMEOUT))
    max_workers = int(adapter_cfg.get("max_workers", DEFAULT_MAX_WORKERS))
    max_pages = adapter_cfg.get("max_pages")
    detail_delay_seconds = max(0.0, float(adapter_cfg.get("detail_delay_seconds", 0.0)))
    queries = selected_queries(cfg, max_tier)

    accept_loc = cfg.get("location_accept")
    reject_loc = cfg.get("location_reject_non_remote")

    all_companies = load_companies()
    only_companies = adapter_cfg.get("companies")
    if only_companies and isinstance(only_companies, list):
        target_companies = {
            k: v for k, v in all_companies.items() if k in only_companies
        }
    else:
        target_companies = all_companies

    if not target_companies:
        log.info("No target companies configured for direct_ats discovery")
        return {"status": "ok", "discovered": 0, "new": 0, "duplicates": 0, "errors": 0}

    discovered: list[DiscoveredJob] = []
    errors = 0

    def _prefilter(title: str, location_text: str | None, posted_at: str | None) -> bool:
        return is_job_eligible(
            title=title,
            location_text=location_text,
            description_text=None,
            search_queries=queries,
            accept_locations=accept_loc,
            reject_locations=reject_loc,
            posted_at=posted_at,
            max_days_old=max_days_old,
        )

    with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_company = {
                executor.submit(
                    fetch_company_jobs,
                    client,
                    comp_data,
                    timeout,
                    prefilter=_prefilter,
                    max_pages=max_pages,
                    detail_delay_seconds=detail_delay_seconds,
                ): comp_key
                for comp_key, comp_data in target_companies.items()
            }
            for future in as_completed(future_to_company):
                comp_key = future_to_company[future]
                try:
                    jobs = future.result()
                    for job in jobs:
                        if is_job_eligible(
                            title=job.title,
                            location_text=job.location,
                            description_text=job.full_description,
                            search_queries=queries,
                            accept_locations=accept_loc,
                            reject_locations=reject_loc,
                            posted_at=job.posted_at,
                            max_days_old=max_days_old,
                        ):
                            discovered.append(job)
                except Exception as exc:
                    log.warning("Error fetching direct ATS jobs for %s: %s", comp_key, exc)
                    errors += 1

    # Deduplicate within this run by url
    seen_urls: set[str] = set()
    unique_jobs: list[DiscoveredJob] = []
    for j in discovered:
        if j.url not in seen_urls:
            seen_urls.add(j.url)
            unique_jobs.append(j)

    if conn is None:
        init_db()
        conn = get_connection()
    new_count, dup_count = store_discovered_jobs(conn, unique_jobs)

    log.info(
        "Direct ATS discovery complete: discovered=%d, new=%d, duplicates=%d, errors=%d",
        len(unique_jobs),
        new_count,
        dup_count,
        errors,
    )
    return {
        "status": "partial" if errors and new_count == 0 else "ok",
        "discovered": len(unique_jobs),
        "new": new_count,
        "duplicates": dup_count,
        "errors": errors,
    }
