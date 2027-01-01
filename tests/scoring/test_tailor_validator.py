"""Tests for resume tailoring validation and JSON extraction resilience."""

import json
from applypilot.scoring.pdf import build_html, parse_resume
from applypilot.scoring.tailor import (
    _build_judge_prompt,
    _build_tailor_prompt,
    assemble_resume_text,
    extract_json,
    filter_certifications,
)
from applypilot.scoring.validator import validate_json_fields


MOCK_PROFILE = {
    "personal": {
        "full_name": "Test Candidate",
        "email": "test@example.com",
    },
    "experience": {
        "target_role": "Junior Product Designer",
    },
    "skills_boundary": {
        "tools": ["Figma", "Git"],
    },
    "resume_facts": {
        "preserved_companies": ["Acme Corp"],
        "preserved_school": "University of Technology",
    },
}


def test_validate_json_fields_allows_empty_projects():
    data = {
        "title": "Brand Communication Intern",
        "summary": "Enthusiastic communicator with visual design skills.",
        "skills": {"Marketing": "Social Media, Content"},
        "experience": [
            {
                "header": "Marketing Intern at Acme Corp",
                "bullets": ["Managed social media campaigns."],
            }
        ],
        "projects": [],  # Empty projects list must be accepted!
        "education": "University of Technology | Bachelor Degree",
    }
    result = validate_json_fields(data, MOCK_PROFILE)
    assert result["passed"] is True
    assert result["errors"] == []


def test_validate_json_fields_maps_title_alias():
    data = {
        "job_title": "Content Creator Intern",
        "summary": "Skilled content creator with video editing background.",
        "skills": {"Tools": "Premiere, Figma"},
        "experience": [
            {
                "header": "Creator at Acme Corp",
                "bullets": ["Created video reels."],
            }
        ],
        "projects": [],
        "education": "University of Technology | Bachelor Degree",
    }
    result = validate_json_fields(data, MOCK_PROFILE)
    assert result["passed"] is True
    assert data["title"] == "Content Creator Intern"


def test_validate_json_fields_normalizes_skills_list():
    data = {
        "title": "Product Designer",
        "summary": "Passionate designer.",
        "skills": ["Figma", "UI/UX", "User Research"],  # List instead of dict
        "experience": [
            {
                "header": "Designer at Acme Corp",
                "bullets": ["Designed wireframes."],
            }
        ],
        "projects": [],
        "education": "University of Technology | Bachelor Degree",
    }
    result = validate_json_fields(data, MOCK_PROFILE)
    assert result["passed"] is True
    assert isinstance(data["skills"], dict)


def test_extract_json_tolerates_preamble_and_fences():
    text = (
        "Here is the tailored resume you requested:\n```json\n"
        '{"title": "Designer", "summary": "Great match"}\n```\nHope this helps!'
    )
    result = extract_json(text)
    assert result["title"] == "Designer"
    assert result["summary"] == "Great match"


def test_extract_json_salvages_trailing_comma():
    text = '{"title": "Designer", "summary": "Great match",}'
    result = extract_json(text)
    assert result["title"] == "Designer"


def test_extract_json_auto_closes_truncated_json():
    # Model cut off before closing braces
    text = 'Thinking process...\n{"title": "Designer", "summary": "Great match", "projects": ["Project 1"'
    result = extract_json(text)
    assert result["title"] == "Designer"
    assert result["summary"] == "Great match"


def test_assemble_resume_text_formats_dict_education():
    data = {
        "title": "Brand Intern",
        "summary": "Summary here.",
        "skills": {"Marketing": "Social Media"},
        "experience": [],
        "projects": [],
        "education": {
            "university": "University of Technology",
            "degree": "Bachelor of Design",
            "period": "2022 - 2026",
            "gpa": "3.8",
        },
    }
    text = assemble_resume_text(data, MOCK_PROFILE)
    assert "University of Technology | Bachelor of Design | 2022 - 2026 | GPA: 3.8" in text
    assert "PROJECTS" not in text  # Empty projects section is omitted


ORIGINAL_RESUME = """Test Candidate
SUMMARY
Designer.

CERTIFICATIONS
- Google UX Design | Google
- Introduction to Business Analysis | IBM (Credential ID: ABC123)
"""


def test_filter_certifications_keeps_original_lines_only():
    certs = [
        "Introduction to Business Analysis | IBM (Credential ID: FAKE999)",
        "PMP | Project Management Institute",  # not in the original resume
        "- Google UX Design",
    ]
    kept = filter_certifications(certs, ORIGINAL_RESUME)
    assert kept == [
        "Introduction to Business Analysis | IBM (Credential ID: ABC123)",
        "Google UX Design | Google",
    ]


def test_filter_certifications_handles_bad_input():
    assert filter_certifications(None, ORIGINAL_RESUME) == []
    assert filter_certifications("Google UX Design", ORIGINAL_RESUME) == []


def test_assemble_resume_text_cv_rules_sections():
    data = {
        "title": "Associate Product Manager",
        "summary": "",  # optional summary is omitted
        "skills": {"Product": "PRD Authoring, Usability Testing"},
        "experience": [],
        "projects": [],
        "certifications": ["Google UX Design | Google"],
        "education": {
            "school": "University of Technology",
            "degree": "Bachelor of Digital Business",
            "period": "2022 - 2026",
            "gpa": "3.77",
            "coursework": ["Digital Product Management", "Business Analytics"],
        },
    }
    text = assemble_resume_text(data, MOCK_PROFILE)
    assert "SUMMARY" not in text
    assert "\nSKILLS\n" in text
    assert "TECHNICAL SKILLS" not in text
    assert "Relevant Coursework: Digital Product Management, Business Analytics" in text
    assert "CERTIFICATIONS\n- Google UX Design | Google" in text


def test_pdf_html_renders_skills_and_certifications_without_summary():
    data = {
        "title": "Associate Product Manager",
        "summary": "",
        "skills": {"Product": "PRD Authoring"},
        "experience": [{"header": "Intern at Acme Corp", "subtitle": "2025", "bullets": ["Wrote PRDs."]}],
        "projects": [],
        "certifications": ["Google UX Design | Google"],
        "education": "University of Technology | Bachelor Degree",
    }
    profile = dict(MOCK_PROFILE, personal={"full_name": "Test Candidate", "email": "t@example.com"})
    parsed = parse_resume(assemble_resume_text(data, profile))
    assert parsed["name"] == "Test Candidate"
    assert parsed["title"] == "Associate Product Manager"
    html = build_html(parsed)
    assert ">Skills<" in html
    assert "<li>Google UX Design | Google</li>" in html
    assert "Intern at Acme Corp" in html


def test_validate_json_fields_allows_empty_summary():
    data = {
        "title": "Product Designer",
        "summary": "",
        "skills": {"Design": "Figma"},
        "experience": [{"header": "Designer at Acme Corp", "bullets": ["Designed wireframes."]}],
        "projects": [],
        "education": "University of Technology | Bachelor Degree",
    }
    result = validate_json_fields(data, MOCK_PROFILE)
    assert result["passed"] is True


def test_prompts_follow_cv_rules():
    tailor = _build_tailor_prompt(MOCK_PROFILE)
    judge = _build_judge_prompt(MOCK_PROFILE)
    assert "MAY add 2-3 closely related tools" not in tailor
    assert "reverse chronological" in tailor
    assert "6-12" in tailor and "1-3 projects" in tailor
    assert '"gaps"' in tailor and '"certifications"' in tailor
    assert "TOLERANCE RULE" not in judge
    assert "NO TOLERANCE FOR STRETCHES" in judge


def test_tailor_and_judge_deduplicate_system_prompt_and_use_low_reasoning(monkeypatch):
    from applypilot.scoring import tailor as tailor_mod

    recorded = []
    valid_json = json.dumps({
        "title": "Junior Product Designer",
        "summary": "",
        "skills": {"Tools": "Figma, Git"},
        "experience": [{
            "header": "Designer at Acme Corp",
            "subtitle": "2025",
            "bullets": ["Designed wireframes in Figma."],
        }],
        "projects": [],
        "education": "University of Technology | Bachelor Degree",
    })
    responses = [valid_json, "VERDICT: PASS\nISSUES: none"]

    class RecordingClient:
        def chat(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            return responses.pop(0)

    monkeypatch.setattr(tailor_mod, "get_client", lambda: RecordingClient())
    job = {"title": "Product Designer", "company": "Beta", "site": "linkedin", "full_description": "Design UI in Figma."}

    _, report = tailor_mod.tailor_resume(ORIGINAL_RESUME, job, MOCK_PROFILE, validation_mode="normal")
    assert report["status"] == "approved"
    assert len(recorded) == 2

    # 1. Tailor call: no duplicate system prompt in user, low reasoning
    tailor_msgs, tailor_kwargs = recorded[0]
    assert tailor_msgs[0]["content"] not in tailor_msgs[1]["content"]
    assert tailor_msgs[1]["content"].startswith("ORIGINAL RESUME:")
    assert tailor_kwargs.get("reasoning_effort") == "low"

    # 2. Judge call: no duplicate system prompt in user, low reasoning
    judge_msgs, judge_kwargs = recorded[1]
    assert judge_msgs[0]["content"] not in judge_msgs[1]["content"]
    assert judge_kwargs.get("reasoning_effort") == "low"


def test_tailor_retry_keeps_system_prompt_stable_for_caching(monkeypatch):
    from applypilot.scoring import tailor as tailor_mod

    recorded = []
    valid_json = json.dumps({
        "title": "Junior Product Designer",
        "summary": "",
        "skills": {"Tools": "Figma"},
        "experience": [{
            "header": "Designer at Acme Corp",
            "subtitle": "2025",
            "bullets": ["Designed wireframes in Figma."],
        }],
        "projects": [],
        "education": "University of Technology | Bachelor Degree",
    })
    responses = ["not valid json at all", valid_json]

    class RecordingClient:
        def chat(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            return responses.pop(0)

    monkeypatch.setattr(tailor_mod, "get_client", lambda: RecordingClient())
    job = {"title": "Product Designer", "company": "Beta", "site": "linkedin", "full_description": "Design UI in Figma."}

    _, report = tailor_mod.tailor_resume(ORIGINAL_RESUME, job, MOCK_PROFILE, validation_mode="lenient")
    assert report["status"] == "approved"
    assert len(recorded) == 2

    # System prompt stays byte-identical across retries for prefix cache hits
    assert recorded[0][0][0]["content"] == recorded[1][0][0]["content"]
    assert "AVOID THESE ISSUES" in recorded[1][0][1]["content"]


def test_cover_letter_deduplicates_system_prompt_and_inherits_env_reasoning(monkeypatch):
    from applypilot.scoring import cover_letter as cl_mod

    recorded = []
    valid_letter = (
        "Dear Hiring Manager,\n\n"
        "At Acme Corp I built Figma flows for 100+ users.\n\n"
        "I used Git to ship weekly iterations for Beta.\n\n"
        "Happy to walk through any of this in more detail.\n\n"
        "Test Candidate"
    )

    class RecordingClient:
        def chat(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            return valid_letter

    monkeypatch.setattr(cl_mod, "get_client", lambda: RecordingClient())
    job = {"title": "Product Designer", "company": "Beta", "site": "linkedin", "full_description": "Design UI in Figma."}

    cl_mod.generate_cover_letter(ORIGINAL_RESUME, job, MOCK_PROFILE, validation_mode="lenient")
    assert len(recorded) == 1
    cl_msgs, cl_kwargs = recorded[0]
    assert cl_msgs[0]["content"] not in cl_msgs[1]["content"]
    assert cl_msgs[1]["content"].startswith("RESUME:")
    assert cl_kwargs.get("reasoning_effort") is None


def test_duplicate_system_in_user_opt_in_flag(monkeypatch):
    from applypilot.scoring import tailor as tailor_mod

    recorded = []

    class RecordingClient:
        def chat(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            return "VERDICT: PASS\nISSUES: none"

    monkeypatch.setenv("LLM_DUPLICATE_SYSTEM_IN_USER", "1")
    monkeypatch.setattr(tailor_mod, "get_client", lambda: RecordingClient())

    tailor_mod.judge_tailored_resume(ORIGINAL_RESUME, ORIGINAL_RESUME, "Designer", MOCK_PROFILE)
    judge_msgs, _ = recorded[0]
    assert judge_msgs[0]["content"] in judge_msgs[1]["content"]


def test_judge_uses_generous_max_tokens_and_cache_friendly_prefix(monkeypatch):
    from applypilot.scoring import tailor as tailor_mod

    recorded = []

    class RecordingClient:
        def chat(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            return "VERDICT: PASS\nISSUES: none"

    monkeypatch.delenv("LLM_DUPLICATE_SYSTEM_IN_USER", raising=False)
    monkeypatch.setattr(tailor_mod, "get_client", lambda: RecordingClient())

    tailor_mod.judge_tailored_resume(ORIGINAL_RESUME, ORIGINAL_RESUME, "Product Designer", MOCK_PROFILE)
    judge_msgs, judge_kwargs = recorded[0]
    assert judge_kwargs.get("max_tokens", 0) >= 1536
    user_text = judge_msgs[1]["content"]
    assert user_text.index("ORIGINAL RESUME:") < user_text.index("JOB TITLE:")

