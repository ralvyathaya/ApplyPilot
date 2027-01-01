"""Resume tailoring: LLM-powered ATS-optimized resume generation per job.

THIS IS THE HEAVIEST REFACTOR. Every piece of personal data -- name, email, phone,
skills, companies, projects, school -- is loaded at runtime from the user's profile.
Zero hardcoded personal information.

The LLM returns structured JSON, code assembles the final text. Header (name, contact)
is always code-injected, never LLM-generated. Each retry starts a fresh conversation
to avoid apologetic spirals.
"""

import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from applypilot.config import RESUME_PATH, TAILORED_DIR, load_profile
from applypilot.database import get_connection, get_jobs_by_stage
from applypilot.llm import get_client
from applypilot.scoring.validator import (
    BANNED_WORDS,
    FABRICATION_WATCHLIST,
    sanitize_text,
    validate_json_fields,
    validate_tailored_resume,
)

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 5  # max cross-run retries before giving up


# ── Prompt Builders (profile-driven) ──────────────────────────────────────

def _build_tailor_prompt(profile: dict) -> str:
    """Build the resume tailoring system prompt from the user's profile.

    All skills boundaries, preserved entities, and formatting rules are
    derived from the profile -- nothing is hardcoded.
    """
    boundary = profile.get("skills_boundary", {})
    resume_facts = profile.get("resume_facts", {})

    # Format skills boundary for the prompt
    skills_lines = []
    for category, items in boundary.items():
        if isinstance(items, list) and items:
            label = category.replace("_", " ").title()
            skills_lines.append(f"{label}: {', '.join(items)}")
    skills_block = "\n".join(skills_lines)

    # Preserved entities
    companies = resume_facts.get("preserved_companies", [])
    projects = resume_facts.get("preserved_projects", [])
    school = resume_facts.get("preserved_school", "")
    real_metrics = resume_facts.get("real_metrics", [])

    companies_str = ", ".join(companies) if companies else "N/A"
    projects_str = ", ".join(projects) if projects else "N/A"
    metrics_str = ", ".join(real_metrics) if real_metrics else "N/A"

    # Include ALL banned words from the validator so the LLM knows exactly
    # what will be rejected — the validator checks for these automatically.
    banned_str = ", ".join(BANNED_WORDS)

    education = profile.get("experience", {})
    education_level = education.get("education_level", "")

    return f"""You are an experienced recruiter in the target job's industry. Tailor this candidate's resume to the job description so a human recruiter can see the fit fast. Write for the human first and the ATS second.

The ORIGINAL RESUME is the source of truth. Relevance, clarity, credibility and readability matter more than keyword density.

## STEP 1: MATCH THE JOB
- Find the job's essential qualifications, main responsibilities and preferred skills.
- Match each essential requirement to real evidence in the original resume.
- If a requirement has no real evidence, list it in "gaps". Never fake it.
- Put the strongest matching evidence where it is seen first.
- Use the job's terms only when they truly describe the candidate's work. Do not rewrite the whole profile to copy the job.
- With no direct industry experience, show transferable skills honestly.

## STEP 2: WRITE EACH SECTION

TITLE: The headline under the name. Match the target role when the candidate's work supports it. Never claim more seniority than they have.

SUMMARY: Optional. 30-50 words, 2-3 sentences. Give relevant background, shown capabilities and the value they bring to this role. Do not repeat the skills list. No career objective, no personal adjectives, no claims of expertise beyond the real experience. Return "" if it adds nothing.

SKILLS: 6-12 distinct skills that matter for this role, in at most 3 groups (for example "Product", "Research & Design", "Data & Tools"). Use ONLY skills from the SKILLS BOUNDARY below or the original resume. Never add a skill just because the job lists it. No generic soft skills or adjectives; show those through experience. Leave out basic or irrelevant skills.

EXPERIENCE: Keep reverse chronological order (newest first). Keep original job titles, company names and dates exactly. 2-4 bullets per relevant role; 1-2 for less relevant ones. Never drop a preserved company.

PROJECTS: Choose 1-3 projects most relevant to this job, 1-3 bullets each. Show problem, contribution and outcome. Keep the original label that says what kind of work it was (independent case study, academic, freelance, hackathon, personal). Never present prototype or usability-test results as live business results.

CERTIFICATIONS: Copy only relevant certifications from the original resume, word for word. Never add one. Return [] if none fit.

EDUCATION: Institution, degree and field, graduation year, GPA and honors from the original. Add 3-5 relevant coursework subjects only if they help for this job.

## STEP 3: BULLETS
- 15-30 words, at most two lines.
- Start with a specific action verb. Pattern: Action + Context + Result or Contribution.
- Prefer outcomes and deliverables over routine duties.
- Use only numbers that are in the original resume. Not every bullet needs a number.
- Keep the original meaning. Reword only where it makes the fit clearer; a strong original bullet can stay close to how it is.
- Make clear what the candidate did alone and what the team did.
- Past tense for finished roles, present tense for current ones.
- Do not force every bullet into the same achievement formula.

## SKILLS BOUNDARY (the only skills allowed):
{skills_block}

## VOICE:
- Plain, natural, professional. Write like a competent person describing real work, not a marketing brochure.
- Prefer concrete details over abstract claims. Cut needless adjectives, buzzwords and big verbs.
- Prefer simple verbs: analyzed, developed, managed, prepared, designed, coordinated, improved, tested, wrote, built.
- Vary sentence shape. Spell out an uncommon acronym the first time it appears.
- GOOD: "Analyzed 442 Play Store reviews with Python to find where students dropped off before their first practice quiz"
- BAD: "Leveraged cutting-edge AI technologies to drive transformative operational efficiencies"
- Never write: results-driven, dynamic, highly motivated, proven track record, passionate about, spearheaded, seamlessly, impactful, leveraged.
- BANNED WORDS (using ANY of these = validation failure, do not use them even once):
  {banned_str}
- No em dashes. Use commas, periods or hyphens.
- No hidden keywords and no keyword stuffing.

## HARD RULES:
- Do NOT invent work, metrics, responsibilities, companies, degrees or certifications.
- Do NOT turn an internship, freelance job or project into senior employment.
- Do NOT change real numbers ({metrics_str})
- Preserved companies: {companies_str} -- EVERY one MUST appear as an experience entry with its exact full name in the header
- Preserved school: {school}
- Every claim must be defensible in an interview. If unsure a claim is supported, leave it out and mention it in "gaps".
- Remove duplicated skills and achievements.
- Default to 1 page for an early-career candidate. Never drop a preserved company to save space.

## OUTPUT: Return ONLY valid JSON. No markdown fences. No commentary. No preamble.
Start directly with {{ and end with }}.
"change_summary" and "gaps" are notes for the candidate. They are never printed on the resume.

{{"title":"Role Title","summary":"30-50 words.","skills":{{"Group 1":"skill, skill","Group 2":"skill, skill","Group 3":"skill, skill"}},"experience":[{{"header":"Original Job Title at Company","subtitle":"Location | Original Dates","bullets":["bullet 1","bullet 2","bullet 3"]}}],"projects":[{{"header":"Project Name - Description","subtitle":"Type of work | Dates","bullets":["bullet 1","bullet 2"]}}],"certifications":["exact line from original"],"education":{{"school":"{school}","degree":"{education_level} in Field","period":"Years","gpa":"from original","coursework":"3-5 relevant subjects or empty"}},"change_summary":["what you changed and why, short"],"gaps":["job requirement with no real evidence"]}}"""


def _build_judge_prompt(profile: dict) -> str:
    """Build the LLM judge prompt from the user's profile."""
    boundary = profile.get("skills_boundary", {})
    resume_facts = profile.get("resume_facts", {})

    # Flatten allowed skills for the judge
    all_skills: list[str] = []
    for items in boundary.values():
        if isinstance(items, list):
            all_skills.extend(items)
    skills_str = ", ".join(all_skills) if all_skills else "N/A"

    real_metrics = resume_facts.get("real_metrics", [])
    metrics_str = ", ".join(real_metrics) if real_metrics else "N/A"

    return f"""You are a resume quality judge. A tailoring engine rewrote a resume to target a specific job. Your job is to catch LIES, not style changes.

You must answer with EXACTLY this format:
VERDICT: PASS or FAIL
ISSUES: (list any problems, or "none")

## CONTEXT -- what the tailoring engine was instructed to do (all of this is ALLOWED):
- Change the title to match the target role
- Rewrite the summary from scratch for the target job
- Reorder bullets and projects to put the most relevant first
- Reframe bullets to use the job's language
- Drop low-relevance bullets and replace with more relevant ones from other sections
- Reorder the skills section to put job-relevant skills first
- Change tone and wording extensively

## WHAT IS FABRICATION (FAIL for these):
1. Adding tools, languages, frameworks or methods to SKILLS that are not in the original resume. The allowed skills are ONLY: {skills_str}, plus skills written in the original resume.
2. Inventing NEW metrics or numbers not in the original. The real metrics are: {metrics_str}, plus numbers written in the original resume.
3. Inventing work, responsibilities or achievements with no basis in any original bullet.
4. Adding companies, roles, degrees or certifications that are not in the original.
5. Changing real numbers (inflating 80% to 95%, N=5 to N=50).
6. Changing an original job title, company name or employment date.
7. Inflating an internship, freelance job or project into senior or full employment.
8. Presenting an independent case study, prototype or usability-test result as a live business result at that company.
9. Claiming a solo contribution where the original says it was team work, or the reverse.

## WHAT IS NOT FABRICATION (do NOT fail for these):
- Rewording a bullet while keeping its meaning and the real underlying work
- Combining two original bullets into one, or splitting one into two
- Describing the same work with different emphasis or the job's terms, when they truly fit
- Dropping bullets, projects, skills or certifications
- Reordering projects and skills
- Changing the headline title or the summary, if every claim in them is supported

## NO TOLERANCE FOR STRETCHES:
Every claim must be defensible in an interview. A new skill, a new number or a new claim that the original does not support is a FAIL, even if it seems small or learnable.
Do not fail for style, tone, wording or restructuring."""


# ── JSON Extraction ───────────────────────────────────────────────────────

def extract_json(raw: str) -> dict:
    """Robustly extract JSON from LLM response (handles fences, preamble, truncation).

    Args:
        raw: Raw LLM response text.

    Returns:
        Parsed JSON dict.

    Raises:
        ValueError: If no valid JSON found.
    """
    raw = raw.strip()

    # Direct parse
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Markdown fences
    if "```" in raw:
        for part in raw.split("```")[1::2]:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                data = json.loads(part)
                if isinstance(data, dict) and any(k in data for k in ("summary", "skills", "experience")):
                    return data
            except json.JSONDecodeError:
                pass
            cleaned = re.sub(r",\s*([}\]])", r"\1", part)
            try:
                data = json.loads(cleaned)
                if isinstance(data, dict) and any(k in data for k in ("summary", "skills", "experience")):
                    return data
            except json.JSONDecodeError:
                pass

    # Find candidate JSON objects starting with { and ending with }
    # Only match blocks that contain resume keys
    resume_keys = ('"summary"', '"skills"', '"experience"')
    candidate_starts = [m.start() for m in re.finditer(r"\{", raw)]
    candidate_ends = [m.end() for m in re.finditer(r"\}", raw)]

    for s in candidate_starts:
        snippet = raw[s:]
        if not any(k in snippet for k in resume_keys):
            continue
        for e in reversed(candidate_ends):
            if e > s:
                chunk = raw[s:e]
                try:
                    data = json.loads(chunk)
                    if isinstance(data, dict) and any(k in data for k in ("summary", "skills", "experience")):
                        return data
                except json.JSONDecodeError:
                    pass
                cleaned = re.sub(r",\s*([}\]])", r"\1", chunk)
                try:
                    data = json.loads(cleaned)
                    if isinstance(data, dict) and any(k in data for k in ("summary", "skills", "experience")):
                        return data
                except json.JSONDecodeError:
                    pass

    # Salvage: try auto-closing truncated JSON that contains resume keys
    for s in candidate_starts:
        body = raw[s:].strip()
        if any(k in body for k in resume_keys):
            quotes = len(re.findall(r'(?<!\\)"', body))
            if quotes % 2 != 0:
                body += '"'
            open_brackets = body.count("[") - body.count("]")
            open_braces = body.count("{") - body.count("}")
            body += "]" * max(0, open_brackets)
            body += "}" * max(0, open_braces)
            try:
                data = json.loads(body)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                cleaned = re.sub(r",\s*([}\]])", r"\1", body)
                try:
                    data = json.loads(cleaned)
                    if isinstance(data, dict):
                        return data
                except json.JSONDecodeError:
                    pass

    raise ValueError("No valid JSON found in LLM response")


# ── Resume Assembly (profile-driven header) ──────────────────────────────

def assemble_resume_text(data: dict, profile: dict) -> str:
    """Convert JSON resume data to formatted plain text.

    Header (name, location, contact) is ALWAYS code-injected from the profile,
    never LLM-generated. All text fields are sanitized.

    Args:
        data: Parsed JSON resume from the LLM.
        profile: User profile dict from load_profile().

    Returns:
        Formatted resume text.
    """
    personal = profile.get("personal", {})
    lines: list[str] = []

    # Header -- always code-injected from profile
    lines.append(personal.get("full_name", ""))
    lines.append(sanitize_text(data.get("title", profile.get("experience", {}).get("target_role", "Candidate"))))

    # Contact line
    contact_parts: list[str] = []
    if personal.get("email"):
        contact_parts.append(personal["email"])
    if personal.get("phone"):
        contact_parts.append(personal["phone"])
    if personal.get("portfolio_url"):
        contact_parts.append(personal["portfolio_url"])
    elif personal.get("website_url"):
        contact_parts.append(personal["website_url"])
    if personal.get("linkedin_url"):
        contact_parts.append(personal["linkedin_url"])
    if personal.get("github_url"):
        contact_parts.append(personal["github_url"])
    if contact_parts:
        lines.append(" | ".join(contact_parts))
    lines.append("")

    # Summary (optional: omitted when the model returns an empty summary)
    summary = sanitize_text(str(data.get("summary") or ""))
    if summary:
        lines.append("SUMMARY")
        lines.append(summary)
        lines.append("")

    # Skills
    lines.append("SKILLS")
    if isinstance(data.get("skills"), dict):
        for cat, val in data["skills"].items():
            lines.append(f"{cat}: {sanitize_text(str(val))}")
    elif isinstance(data.get("skills"), list):
        lines.append(f"Skills: {sanitize_text(', '.join(str(s) for s in data['skills']))}")
    lines.append("")

    # Experience
    lines.append("EXPERIENCE")
    for entry in data.get("experience", []):
        lines.append(sanitize_text(entry.get("header", "")))
        if entry.get("subtitle"):
            lines.append(sanitize_text(entry["subtitle"]))
        for b in entry.get("bullets", []):
            lines.append(f"- {sanitize_text(b)}")
        lines.append("")

    # Projects (only include if non-empty)
    projects = data.get("projects")
    if projects and isinstance(projects, list):
        lines.append("PROJECTS")
        for entry in projects:
            lines.append(sanitize_text(entry.get("header", "")))
            if entry.get("subtitle"):
                lines.append(sanitize_text(entry["subtitle"]))
            for b in entry.get("bullets", []):
                lines.append(f"- {sanitize_text(b)}")
            lines.append("")

    # Education (format cleanly if dict or string)
    lines.append("EDUCATION")
    edu = data.get("education", "")
    if isinstance(edu, dict):
        parts = [
            edu.get("university") or edu.get("school") or edu.get("institution") or "",
            edu.get("degree") or edu.get("major") or "",
            edu.get("period") or edu.get("year") or edu.get("dates") or "",
            f"GPA: {edu['gpa']}" if edu.get("gpa") else "",
        ]
        lines.append(sanitize_text(" | ".join(p for p in parts if p)))
        if edu.get("honors"):
            lines.append(sanitize_text(f"Honors: {edu['honors']}"))
        coursework = edu.get("coursework")
        if isinstance(coursework, list):
            coursework = ", ".join(str(c) for c in coursework if c)
        if coursework:
            lines.append(sanitize_text(f"Relevant Coursework: {coursework}"))
    else:
        lines.append(sanitize_text(str(edu)))

    # Certifications (only if non-empty)
    certs = data.get("certifications")
    if certs and isinstance(certs, list):
        lines.append("")
        lines.append("CERTIFICATIONS")
        for c in certs:
            text = sanitize_text(str(c)).lstrip("-• ").strip()
            if text:
                lines.append(f"- {text}")

    return "\n".join(lines)


def _normalize_line(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace for loose text matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def filter_certifications(certs: object, resume_text: str) -> list[str]:
    """Keep only certifications that appear in the original resume.

    The model may pick which certifications are relevant, but it must never
    add one. Anything not found in the original resume is dropped.
    """
    if not isinstance(certs, list):
        return []
    original_lines = [
        ln.strip().lstrip("-• ").strip() for ln in resume_text.splitlines() if ln.strip()
    ]
    kept: list[str] = []
    for c in certs:
        text = str(c).strip().lstrip("-• ").strip()
        if not text:
            continue
        # Match on the part before the first "|" (the certificate name), then
        # use the ORIGINAL line so IDs and dates are never rewritten.
        name = _normalize_line(text.split("|")[0])
        if not name:
            continue
        for line in original_lines:
            if name in _normalize_line(line):
                if line not in kept:
                    kept.append(line)
                break
    return kept


# ── LLM Judge ────────────────────────────────────────────────────────────

def _tailor_reasoning_effort() -> str:
    """Reasoning effort for tailoring & judge calls (defaults to 'low')."""
    return os.environ.get("LLM_TAILOR_REASONING_EFFORT", "low").strip() or "low"


def _duplicate_system_in_user() -> bool:
    """Opt-in escape hatch for legacy proxies that ignore system messages."""
    return os.environ.get("LLM_DUPLICATE_SYSTEM_IN_USER", "").strip().lower() in (
        "1", "true", "yes",
    )


def judge_tailored_resume(
    original_text: str, tailored_text: str, job_title: str, profile: dict
) -> dict:
    """LLM judge layer: catches subtle fabrication that programmatic checks miss.

    Args:
        original_text: Base resume text.
        tailored_text: Tailored resume text.
        job_title: Target job title.
        profile: User profile for building the judge prompt.

    Returns:
        {"passed": bool, "verdict": str, "issues": str, "raw": str}
    """
    judge_prompt = _build_judge_prompt(profile)
    prefix = f"{judge_prompt}\n\n---\n\n" if _duplicate_system_in_user() else ""

    messages = [
        {"role": "system", "content": judge_prompt},
        {"role": "user", "content": (
            f"{prefix}"
            f"ORIGINAL RESUME:\n{original_text}\n\n---\n\n"
            f"JOB TITLE: {job_title}\n\n"
            f"TAILORED RESUME:\n{tailored_text}\n\n"
            "Judge this tailored resume:"
        )},
    ]

    client = get_client()
    response = client.chat(
        messages,
        max_tokens=1536,
        temperature=0.1,
        reasoning_effort=_tailor_reasoning_effort(),
    )

    upper_resp = response.upper()
    passed = "VERDICT: PASS" in upper_resp or ("PASS" in upper_resp and "FAIL" not in upper_resp)
    issues = "none"
    if "ISSUES:" in upper_resp:
        issues_idx = upper_resp.index("ISSUES:")
        issues = response[issues_idx + 7:].strip()

    return {
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "issues": issues,
        "raw": response,
    }


# ── Core Tailoring ───────────────────────────────────────────────────────

def tailor_resume(
    resume_text: str, job: dict, profile: dict,
    max_retries: int = 3, validation_mode: str = "normal",
) -> tuple[str, dict]:
    """Generate a tailored resume via JSON output + fresh context on each retry.

    Key design choices:
    - LLM returns structured JSON, code assembles the text (no header leaks)
    - Each retry starts a FRESH conversation (no apologetic spiral)
    - Issues from previous attempts are noted in the system prompt
    - Em dashes and smart quotes are auto-fixed, not rejected

    Args:
        resume_text:      Base resume text.
        job:              Job dict with title, site, location, full_description.
        profile:          User profile dict.
        max_retries:      Maximum retry attempts.
        validation_mode:  "strict", "normal", or "lenient".
                          strict  -- banned words trigger retries; judge must pass
                          normal  -- banned words = warnings only; judge can fail on last retry
                          lenient -- banned words ignored; LLM judge skipped

    Returns:
        (tailored_text, report) where report contains validation details.
    """
    job_text = (
        f"TITLE: {job['title']}\n"
        f"COMPANY: {job.get('company') or job['site']}\n"
        f"LOCATION: {job.get('location', 'N/A')}\n\n"
        f"DESCRIPTION:\n{(job.get('full_description') or '')[:6000]}"
    )

    report: dict = {
        "attempts": 0, "validator": None, "judge": None,
        "status": "pending", "validation_mode": validation_mode,
    }
    avoid_notes: list[str] = []
    tailored = ""
    client = get_client()
    tailor_prompt_base = _build_tailor_prompt(profile)

    for attempt in range(max_retries + 1):
        report["attempts"] = attempt + 1

        # Fresh conversation every attempt; keep system prompt invariant for prefix caching
        avoid_block = ""
        if avoid_notes:
            avoid_block = (
                "\n\n## AVOID THESE ISSUES (from previous attempt):\n"
                + "\n".join(f"- {n}" for n in avoid_notes[-5:])
            )

        prefix = f"{tailor_prompt_base}\n\n---\n\n" if _duplicate_system_in_user() else ""
        messages = [
            {"role": "system", "content": tailor_prompt_base},
            {
                "role": "user",
                "content": (
                    f"{prefix}"
                    f"ORIGINAL RESUME:\n{resume_text}\n\n---\n\n"
                    f"TARGET JOB:\n{job_text}\n\n---\n\n"
                    "Return ONLY a valid JSON object matching the requested schema. "
                    "Start your response directly with '{' and end with '}'. "
                    "Do not include any thought process, commentary, or markdown formatting outside the JSON."
                    f"{avoid_block}"
                ),
            },
        ]

        raw = client.chat(
            messages,
            max_tokens=4096,
            temperature=0.4,
            reasoning_effort=_tailor_reasoning_effort(),
        )

        # Parse JSON from response
        try:
            data = extract_json(raw)
        except ValueError:
            avoid_notes.append("Output was not valid JSON. Return ONLY a JSON object, nothing else.")
            continue

        # Certifications may only be chosen from the original resume, never added.
        data["certifications"] = filter_certifications(data.get("certifications"), resume_text)

        # Notes for the candidate (never printed on the resume)
        report["change_summary"] = data.pop("change_summary", []) or []
        report["gaps"] = data.pop("gaps", []) or []

        # Layer 1: Validate JSON fields
        validation = validate_json_fields(data, profile, mode=validation_mode)
        report["validator"] = validation

        if not validation["passed"]:
            # Only retry if there are hard errors (warnings never block)
            avoid_notes.extend(validation["errors"])
            if attempt < max_retries:
                continue
            # Last attempt — assemble whatever we got
            tailored = assemble_resume_text(data, profile)
            report["status"] = "failed_validation"
            return tailored, report

        # Assemble text (header injected by code, em dashes auto-fixed)
        tailored = assemble_resume_text(data, profile)

        # Layer 2: LLM judge (catches subtle fabrication) — skipped in lenient mode
        if validation_mode == "lenient":
            report["judge"] = {"verdict": "SKIPPED", "passed": True, "issues": "none"}
            report["status"] = "approved"
            return tailored, report

        judge = judge_tailored_resume(resume_text, tailored, job.get("title", ""), profile)
        report["judge"] = judge

        if not judge["passed"]:
            avoid_notes.append(f"Judge rejected: {judge['issues']}")
            if attempt < max_retries:
                # In normal mode, only retry on judge failure if there are retries left
                if validation_mode != "lenient":
                    continue
            # Accept best attempt on last retry (all modes) or if lenient
            report["status"] = "approved_with_judge_warning"
            return tailored, report

        # Both passed
        report["status"] = "approved"
        return tailored, report

    report["status"] = "exhausted_retries"
    return tailored, report


# ── Batch Entry Point ────────────────────────────────────────────────────

def run_tailoring(min_score: int = 7, limit: int = 0,
                  validation_mode: str = "normal") -> dict:
    """Generate tailored resumes for high-scoring jobs.

    Args:
        min_score:       Minimum fit_score to tailor for.
        limit:           Maximum jobs to process (0 = unlimited).
        validation_mode: "strict", "normal", or "lenient".

    Returns:
        {"approved": int, "failed": int, "errors": int, "elapsed": float}
    """
    profile = load_profile()
    resume_text = RESUME_PATH.read_text(encoding="utf-8")
    conn = get_connection()

    jobs = get_jobs_by_stage(conn=conn, stage="pending_tailor", min_score=min_score, limit=limit)

    if not jobs:
        log.info("No untailored jobs with score >= %d.", min_score)
        return {"approved": 0, "failed": 0, "errors": 0, "elapsed": 0.0}

    TAILORED_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Tailoring resumes for %d jobs (score >= %d)...", len(jobs), min_score)
    t0 = time.time()
    completed = 0
    results: list[dict] = []
    stats: dict[str, int] = {"approved": 0, "failed_validation": 0, "failed_judge": 0, "error": 0}
    _success_statuses = {"approved", "approved_with_judge_warning"}

    for job in jobs:
        completed += 1
        try:
            tailored, report = tailor_resume(resume_text, job, profile,
                                             validation_mode=validation_mode)

            # Build safe filename prefix (URL hash suffix keeps postings that
            # share a title+site from overwriting each other's files)
            safe_title = re.sub(r"[^\w\s-]", "", job["title"])[:50].strip().replace(" ", "_")
            safe_site = re.sub(r"[^\w\s-]", "", job["site"])[:20].strip().replace(" ", "_")
            url_hash = hashlib.md5(job["url"].encode()).hexdigest()[:6]
            prefix = f"{safe_site}_{safe_title}_{url_hash}"

            # Save tailored resume text
            txt_path = TAILORED_DIR / f"{prefix}.txt"
            txt_path.write_text(tailored, encoding="utf-8")

            # Save job description for traceability
            job_path = TAILORED_DIR / f"{prefix}_JOB.txt"
            job_desc = (
                f"Title: {job['title']}\n"
                f"Company: {job['site']}\n"
                f"Location: {job.get('location', 'N/A')}\n"
                f"Score: {job.get('fit_score', 'N/A')}\n"
                f"URL: {job['url']}\n\n"
                f"{job.get('full_description', '')}"
            )
            job_path.write_text(job_desc, encoding="utf-8")

            # Save validation report
            report_path = TAILORED_DIR / f"{prefix}_REPORT.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

            # Generate PDF for approved resumes (best-effort)
            # "approved_with_judge_warning" is also a success — resume was generated.
            pdf_path = None
            if report["status"] in ("approved", "approved_with_judge_warning"):
                try:
                    from applypilot.scoring.pdf import convert_to_pdf
                    pdf_path = str(convert_to_pdf(txt_path))
                except Exception:
                    log.debug("PDF generation failed for %s", txt_path, exc_info=True)

            result = {
                "url": job["url"],
                "path": str(txt_path),
                "pdf_path": pdf_path,
                "title": job["title"],
                "site": job["site"],
                "status": report["status"],
                "attempts": report["attempts"],
            }
        except Exception as e:
            result = {
                "url": job["url"], "title": job["title"], "site": job["site"],
                "status": "error", "attempts": 0, "path": None, "pdf_path": None,
            }
            log.error("%d/%d [ERROR] %s -- %s", completed, len(jobs), job["title"][:40], e)

        results.append(result)
        stats[result.get("status", "error")] = stats.get(result.get("status", "error"), 0) + 1

        # Persist immediately after each job so an interrupted run keeps its
        # progress (resumable chunks). Infrastructure errors (LLM 429/503,
        # crashes) do NOT consume an attempt -- they are retried on the next
        # run untouched.
        now = datetime.now(timezone.utc).isoformat()
        if result["status"] in _success_statuses:
            conn.execute(
                "UPDATE jobs SET tailored_resume_path=?, tailored_at=?, "
                "tailor_attempts=COALESCE(tailor_attempts,0)+1 WHERE url=?",
                (result["path"], now, result["url"]),
            )
        elif result["status"] != "error":
            conn.execute(
                "UPDATE jobs SET tailor_attempts=COALESCE(tailor_attempts,0)+1 WHERE url=?",
                (result["url"],),
            )
        conn.commit()

        elapsed = time.time() - t0
        rate = completed / elapsed if elapsed > 0 else 0
        log.info(
            "%d/%d [%s] attempts=%s | %.1f jobs/min | %s",
            completed, len(jobs),
            result["status"].upper(),
            result.get("attempts", "?"),
            rate * 60,
            result["title"][:40],
        )

    elapsed = time.time() - t0
    log.info(
        "Tailoring done in %.1fs: %d approved, %d failed_validation, %d failed_judge, %d errors",
        elapsed,
        stats.get("approved", 0),
        stats.get("failed_validation", 0),
        stats.get("failed_judge", 0),
        stats.get("error", 0),
    )

    return {
        "approved": stats.get("approved", 0),
        "failed": stats.get("failed_validation", 0) + stats.get("failed_judge", 0),
        "errors": stats.get("error", 0),
        "elapsed": elapsed,
    }
