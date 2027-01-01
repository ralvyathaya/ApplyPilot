"""Discovery adapter for Dealls Indonesia via public SejutaCita JSON APIs.

Dealls is one of Indonesia's primary fresh-graduate, internship, startup, and
corporate MT job boards. Both search listings and full job details are served
over unauthenticated JSON endpoints, so zero browser and zero LLM enrichment
calls are needed.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlencode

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

API_BASE = "https://api.sejutacita.id"
WEB_BASE = "https://dealls.com"
DEFAULT_LIMIT = 20
DEFAULT_MAX_PAGES = 2
DEFAULT_MAX_DAYS_OLD = 14
DEFAULT_MAX_MIN_EXPERIENCE = 1
DEFAULT_DELAY = 0.5
DEFAULT_TIMEOUT = 15.0

_MIN_EXP_RE = re.compile(
    r"(?:min(?:imum|\.)?|at\s+least|minimal)\s*(\d+)\s*\+?\s*(?:years?|yrs?|tahun)",
    re.IGNORECASE,
)
_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|lead|principal|staff|head|vp|director|supervisor|manager)\b",
    re.IGNORECASE,
)
_ENTRY_QUALIFIER_RE = re.compile(
    r"\b(?:associate|assistant|junior|jr\.?|intern|internship|trainee|fresh|entry|management\s+trainee)\b",
    re.IGNORECASE,
)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
)


def build_search_url(query: str, page: int = 1, limit: int = DEFAULT_LIMIT) -> str:
    """Build a Dealls explore-job search API URL."""
    params = urlencode(
        {
            "page": max(1, int(page)),
            "limit": max(1, int(limit)),
            "search": str(query).strip(),
            "sortParam": "mostRelevant",
        }
    )
    return f"{API_BASE}/v1/explore-job/job?{params}"


def build_detail_api_url(slug: str) -> str:
    """Build a Dealls job detail JSON API URL from job slug."""
    return f"{API_BASE}/v1/job-portal/job/slug/{quote(str(slug).strip(), safe='')}"


def build_job_url(slug: str | None, company_slug: str | None) -> str | None:
    """Build canonical Dealls public job URL; None when either slug is missing."""
    s = str(slug or "").strip()
    c = str(company_slug or "").strip()
    if not s or not c:
        return None
    return f"{WEB_BASE}/loker/{s}~{c}"


def _format_workplace(value: Any) -> str | None:
    if not value:
        return None
    mapping = {
        "onsite": "On-site",
        "onSite": "On-site",
        "hybrid": "Hybrid",
        "remote": "Remote",
    }
    text = str(value).strip()
    return mapping.get(text) or mapping.get(text.lower()) or text.replace("_", " ").title()


def _format_employment_types(values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, str):
        values = [values]
    mapping = {
        "fulltime": "Full-time",
        "parttime": "Part-time",
        "internship": "Internship",
        "contract": "Contract",
        "freelance": "Freelance",
    }
    out = []
    for v in values:
        if not v:
            continue
        key = str(v).strip().lower().replace("_", "").replace("-", "")
        out.append(mapping.get(key) or str(v).strip().title())
    return out


def _format_location(item: dict[str, Any]) -> str | None:
    city = item.get("city")
    city_name = city.get("name") if isinstance(city, dict) else (str(city) if city else None)
    country = item.get("country")
    country_name = country.get("name") if isinstance(country, dict) else (str(country) if country else None)

    base = city_name or country_name
    extras = []
    wp = _format_workplace(item.get("workplaceType"))
    if wp:
        extras.append(wp)
    extras.extend(_format_employment_types(item.get("employmentTypes")))
    if extras:
        suffix = ", ".join(dict.fromkeys(extras))
        return f"{base} ({suffix})" if base else suffix
    return base


def _format_salary(item: dict[str, Any]) -> str | None:
    sr = item.get("salaryRange")
    if not isinstance(sr, dict):
        return None
    low = sr.get("start") if sr.get("start") is not None else sr.get("min")
    high = sr.get("end") if sr.get("end") is not None else sr.get("max")
    curr = sr.get("currency") or "IDR"
    try:
        if low is not None and high is not None:
            return f"{curr} {int(low):,} - {int(high):,}".strip()
        if low is not None:
            return f"{curr} {int(low):,}".strip()
        if high is not None:
            return f"{curr} {int(high):,}".strip()
    except (TypeError, ValueError):
        return None
    return None


def _extract_min_experience_years(
    item: dict[str, Any],
    detail: dict[str, Any] | None = None,
) -> int | None:
    """Extract explicit minimum years of experience from fields or requirements text."""
    for src in (item, detail):
        if not isinstance(src, dict):
            continue
        for key in ("minExperience", "minYearsOfExperience", "experienceMin"):
            val = src.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(val)
    if isinstance(detail, dict):
        req_text = clean_html_text(detail.get("requirements")) or ""
        matches = [int(m.group(1)) for m in _MIN_EXP_RE.finditer(req_text)]
        if matches:
            return min(matches)
    return None


def _title_is_too_senior(title: str, max_min_experience: int) -> bool:
    """Reject senior/manager-only titles when capped at fresh-grad/entry experience."""
    if max_min_experience < 0 or max_min_experience > 1:
        return False
    if not _SENIOR_TITLE_RE.search(title):
        return False
    return _ENTRY_QUALIFIER_RE.search(title) is None


def is_dealls_job_eligible(
    item: dict[str, Any],
    *,
    search_queries: list[str] | None = None,
    accept_locations: list[str] | None = None,
    reject_locations: list[str] | None = None,
    max_days_old: int = DEFAULT_MAX_DAYS_OLD,
    max_min_experience: int = DEFAULT_MAX_MIN_EXPERIENCE,
) -> bool:
    """Filter Dealls list items before issuing per-job detail requests."""
    if not isinstance(item, dict):
        return False
    if item.get("closed"):
        return False
    status = str(item.get("status") or "active").strip().lower()
    if status not in ("active", "published", "open", ""):
        return False

    title = str(item.get("role") or item.get("title") or "").strip()
    if not title:
        return False

    min_exp = _extract_min_experience_years(item)
    if min_exp is not None and max_min_experience >= 0 and min_exp > max_min_experience:
        return False
    if _title_is_too_senior(title, max_min_experience):
        return False

    posted_at = item.get("publishedAt") or item.get("updatedAt") or item.get("createdAt")
    if max_days_old > 0 and posted_at and not published_within_days(posted_at, max_days_old):
        return False

    # Title relevance (do not match via raw skills to prevent non-target sales/HR noise)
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

    # Location compatibility
    workplace = str(item.get("workplaceType") or "").strip().lower()
    city = item.get("city")
    country = item.get("country")
    city_name = (city.get("name") if isinstance(city, dict) else str(city or "")).strip()
    country_name = (country.get("name") if isinstance(country, dict) else str(country or "")).strip()
    loc_combined = " ".join(part for part in (city_name, country_name) if part).lower()
    formatted_loc = _format_location(item) or ""
    reject = reject_locations or []

    if workplace == "remote":
        if any(r.lower() in loc_combined for r in reject):
            return False
        if region_lock_detected(formatted_loc):
            return False
        return True

    accept = accept_locations or ["jakarta", "jabodetabek", "bandung", "west java", "tangerang", "bekasi", "depok", "bogor"]
    if any(a.lower() in loc_combined for a in accept):
        return True

    if any(r.lower() in loc_combined for r in reject):
        return False

    if city_name:
        return False

    if country_name and country_name.lower() == "indonesia":
        return True
    return not loc_combined


def normalize_dealls_job(
    item: dict[str, Any],
    detail: dict[str, Any] | None = None,
    *,
    max_min_experience: int = DEFAULT_MAX_MIN_EXPERIENCE,
) -> DiscoveredJob | None:
    """Normalize a Dealls listing + optional detail payload into DiscoveredJob."""
    if not isinstance(item, dict):
        return None
    if item.get("closed"):
        return None
    if isinstance(detail, dict):
        if detail.get("closed"):
            return None
        d_status = str(detail.get("status") or "active").strip().lower()
        if d_status not in ("active", "published", "open", ""):
            return None

    min_exp = _extract_min_experience_years(item, detail)
    if min_exp is not None and max_min_experience >= 0 and min_exp > max_min_experience:
        return None

    slug = item.get("slug") or (detail.get("slug") if isinstance(detail, dict) else None)
    company_obj = item.get("company") if isinstance(item.get("company"), dict) else {}
    detail_company = detail.get("company") if isinstance(detail, dict) and isinstance(detail.get("company"), dict) else {}
    company_slug = company_obj.get("slug") or detail_company.get("slug")
    job_url = build_job_url(slug, company_slug)
    title = str(item.get("role") or item.get("title") or "").strip()
    if not job_url or not title:
        return None

    company_name = company_obj.get("name") or detail_company.get("name")
    posted_at = (
        (detail.get("publishedAt") if isinstance(detail, dict) else None)
        or item.get("publishedAt")
        or item.get("updatedAt")
        or item.get("createdAt")
    )

    sections: list[str] = []
    if isinstance(detail, dict):
        desc_text = clean_html_text(detail.get("description"))
        resp_text = clean_html_text(detail.get("responsibilities"))
        req_text = clean_html_text(detail.get("requirements"))
        if desc_text:
            sections.append(desc_text)
        if resp_text:
            sections.append(f"Responsibilities:\n{resp_text}")
        if req_text:
            sections.append(f"Requirements:\n{req_text}")

    full_description = "\n\n".join(sections) or None
    formatted_loc = _format_location(item)
    workplace = str(item.get("workplaceType") or "").strip().lower()
    if workplace == "remote" and region_lock_detected(formatted_loc, full_description):
        return None

    skills = [
        str(s.get("name") if isinstance(s, dict) else s)
        for s in (item.get("skills") or [])
        if s and (not isinstance(s, dict) or s.get("name"))
    ]
    if full_description:
        short_desc = full_description[:500]
    elif skills:
        short_desc = ("Skills: " + ", ".join(skills))[:500]
    else:
        short_desc = None

    ext_apply = (
        (detail.get("externalPlatformApplyUrl") if isinstance(detail, dict) else None)
        or item.get("externalPlatformApplyUrl")
    )
    app_url = str(ext_apply).strip() if isinstance(ext_apply, str) and ext_apply.strip() else job_url

    salary = _format_salary(detail) if isinstance(detail, dict) and detail.get("salaryRange") else _format_salary(item)

    return DiscoveredJob(
        url=job_url,
        title=title,
        company=str(company_name).strip() if company_name else None,
        salary=salary,
        description=short_desc,
        location=formatted_loc,
        site="Dealls",
        strategy="dealls_api",
        full_description=full_description,
        application_url=app_url,
        posted_at=str(posted_at) if posted_at else None,
    )


def _discover_with_http(
    search_config: dict[str, Any],
    http_get: Callable[[str], str],
    conn: Any,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    settings = adapter_config(search_config, "dealls")
    max_tier = int(settings.get("max_tier", 2))
    max_pages = max(1, int(settings.get("max_pages_per_query", DEFAULT_MAX_PAGES)))
    limit = max(1, int(settings.get("limit_per_query", DEFAULT_LIMIT)))
    max_days_old = int(settings.get("max_days_old", DEFAULT_MAX_DAYS_OLD))
    max_min_experience = int(settings.get("max_min_experience", DEFAULT_MAX_MIN_EXPERIENCE))
    delay = max(0.0, float(settings.get("delay_seconds", DEFAULT_DELAY)))

    queries = selected_queries(search_config, max_tier)
    accept_loc = search_config.get("location_accept")
    reject_loc = search_config.get("location_reject_non_remote")

    if not queries:
        return {"status": "ok", "found": 0, "new": 0, "existing": 0, "errors": 0, "queries": 0}

    found = new = existing = errors = 0
    seen_slugs: set[str] = set()
    seen_urls: set[str] = set()

    for query_index, query in enumerate(queries):
        for page in range(1, max_pages + 1):
            try:
                raw_json = json.loads(http_get(build_search_url(query, page=page, limit=limit)))
            except Exception as exc:  # noqa: BLE001
                errors += 1
                log.warning("Dealls query '%s' page %d failed: %s", query, page, exc)
                break

            data = raw_json.get("data") if isinstance(raw_json, dict) else {}
            docs = data.get("docs") if isinstance(data, dict) else []
            if not isinstance(docs, list) or not docs:
                break

            batch: list[DiscoveredJob] = []
            for doc in docs:
                if not isinstance(doc, dict):
                    continue
                slug = str(doc.get("slug") or "").strip()
                if not slug or slug in seen_slugs:
                    continue
                if not is_dealls_job_eligible(
                    doc,
                    search_queries=queries,
                    accept_locations=accept_loc,
                    reject_locations=reject_loc,
                    max_days_old=max_days_old,
                    max_min_experience=max_min_experience,
                ):
                    continue
                seen_slugs.add(slug)

                detail_result: dict[str, Any] | None = None
                try:
                    detail_payload = json.loads(http_get(build_detail_api_url(slug)))
                    detail_data = detail_payload.get("data") if isinstance(detail_payload, dict) else {}
                    if isinstance(detail_data, dict):
                        detail_result = detail_data.get("result")
                except Exception as exc:  # noqa: BLE001
                    log.debug("Dealls detail fetch skipped for '%s': %s", slug, exc)

                job = normalize_dealls_job(
                    doc,
                    detail_result,
                    max_min_experience=max_min_experience,
                )
                if job is None or job.url in seen_urls:
                    continue
                seen_urls.add(job.url)
                batch.append(job)

            found += len(batch)
            inserted, duplicates = store_discovered_jobs(conn, batch)
            new += inserted
            existing += duplicates

            total_pages = int(data.get("totalPages") or 1) if isinstance(data, dict) else 1
            if page >= total_pages:
                break
            if delay:
                sleep(delay)

        if delay and query_index < len(queries) - 1:
            sleep(delay)

    status = "error" if queries and errors == len(queries) else "partial" if errors else "ok"
    return {
        "status": status,
        "found": found,
        "new": new,
        "existing": existing,
        "errors": errors,
        "queries": len(queries),
    }


def discover_dealls(
    search_config: dict | None = None,
    *,
    http_get: Callable[[str], str] | None = None,
    conn=None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Discover Dealls Indonesia jobs and persist normalized records."""
    search_config = search_config if search_config is not None else config.load_search_config()
    conn = conn or init_db()

    if http_get is not None:
        return _discover_with_http(search_config, http_get, conn, sleep)

    settings = adapter_config(search_config, "dealls")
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
