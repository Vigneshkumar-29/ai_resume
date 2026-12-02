"""AI Resume Improvement Assistant powered by local Ollama Llama 3.1 (Phase 4)."""

from typing import Any

from utils.resume_analyzer import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MAX_RESUME_CHARS,
    ResumeAnalysisError,
    call_ollama_json,
)
from utils.skill_extractor import MIN_JOB_DESCRIPTION_CHARS

IMPROVER_SYSTEM_PROMPT = (
    "You are a careful, ethical career coach and resume editor. "
    "Help improve clarity, structure, and impact of a candidate's resume WITHOUT "
    "ever inventing experience, skills, tools, job titles, degrees, or numeric metrics. "
    "Preserve complete factual accuracy based strictly on the provided resume text. "
    "Always return valid JSON matching the requested schema."
)


class ResumeImprovementError(Exception):
    """Raised when resume improvement generation fails or receives invalid input."""


def build_improvement_prompt(
    resume_text: str,
    job_description: str | None = None,
    custom_bullets: str | None = None,
    missing_keywords: list[str] | None = None,
) -> str:
    """Build a structured prompt for bullet rewrites, summaries, and keyword advice."""
    trimmed_resume = resume_text.strip()[:MAX_RESUME_CHARS]
    cleaned_jd = (job_description or "").strip()[:MAX_RESUME_CHARS]
    cleaned_bullets = (custom_bullets or "").strip()[:4000]

    jd_section = (
        f'\nTarget Job Description:\n"""\n{cleaned_jd}\n"""\n'
        if cleaned_jd
        else "\nTarget Job Description: None provided (focus on general clarity and technical impact).\n"
    )
    bullets_section = (
        f'\nSpecific bullets/lines the user wants rewritten:\n"""\n{cleaned_bullets}\n"""\n'
        if cleaned_bullets
        else "\nIdentify 2 to 3 weak or vague bullet points/project lines directly from the resume to rewrite.\n"
    )
    keywords_hint = (
        f"\nMissing keywords previously noticed for the target role: {missing_keywords[:10]}\n"
        if missing_keywords
        else ""
    )

    return f"""Improve the candidate's resume below concisely and return JSON with this exact schema:

{{
  "bullet_rewrites": [
    {{
      "original": "Exact original bullet or statement from the resume",
      "improved": "Clearer, action-oriented rewrite using ONLY facts from the resume",
      "reason": "One concise sentence explaining what improved"
    }}
  ],
  "professional_summaries": [
    {{
      "style": "Concise General Summary",
      "summary": "2 sentence professional summary grounded strictly in the resume"
    }},
    {{
      "style": "Skills & Project Focused Summary",
      "summary": "2 sentence summary highlighting actual skills and projects from the resume"
    }}
  ],
  "suggested_keywords": [
    {{
      "keyword": "Relevant technical keyword",
      "where_to_add": "Suggested section (e.g., Skills, Projects, Summary)",
      "note": "One concise sentence: state whether it reflects existing resume work or should be learned first"
    }}
  ],
  "actionable_recommendations": [
    "3 concise, practical recommendations to strengthen the resume without fabricating experience"
  ]
}}

Strict accuracy rules:
- NEVER invent numbers, percentages, employers, degrees, certifications, or tools not in the resume.
- If a bullet has no metric in the resume, improve the verb and technical clarity without fabricating numbers.
- For suggested_keywords, never tell the candidate to claim a skill they do not have; clearly note if they should build a small project or learn it first.
{bullets_section}{keywords_hint}{jd_section}
Resume text:
\"\"\"
{trimmed_resume}
\"\"\""""


def _normalize_rewrites(value: Any) -> list[dict[str, str]]:
    """Normalize bullet rewrite entries into consistent dictionaries."""
    if not isinstance(value, list):
        return []
    rewrites: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original", "")).strip()
        improved = str(item.get("improved", "")).strip()
        reason = str(item.get("reason", "")).strip()
        if original and improved:
            rewrites.append(
                {
                    "original": original,
                    "improved": improved,
                    "reason": reason or "Improved clarity and action-oriented phrasing.",
                }
            )
    return rewrites


def _normalize_summaries(value: Any) -> list[dict[str, str]]:
    """Normalize generated professional summary options."""
    if not isinstance(value, list):
        return []
    summaries: list[dict[str, str]] = []
    for idx, item in enumerate(value, start=1):
        if isinstance(item, dict):
            style = str(item.get("style", "")).strip() or f"Option {idx}"
            summary = str(item.get("summary", "")).strip()
            if summary:
                summaries.append({"style": style, "summary": summary})
        elif isinstance(item, str) and item.strip():
            summaries.append({"style": f"Option {idx}", "summary": item.strip()})
    return summaries


def _normalize_keywords(value: Any) -> list[dict[str, str]]:
    """Normalize keyword suggestion items."""
    if not isinstance(value, list):
        return []
    keywords: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            keyword = str(item.get("keyword", "")).strip()
            where_to_add = str(item.get("where_to_add", "")).strip() or "Skills / Projects"
            note = str(item.get("note", "")).strip()
            if keyword:
                keywords.append(
                    {
                        "keyword": keyword,
                        "where_to_add": where_to_add,
                        "note": note or "Include only if accurately reflected in your work.",
                    }
                )
        elif isinstance(item, str) and item.strip():
            keywords.append(
                {
                    "keyword": item.strip(),
                    "where_to_add": "Skills / Projects",
                    "note": "Include only if accurately reflected in your work.",
                }
            )
    return keywords


def generate_resume_improvements(
    resume_text: str,
    job_description: str | None = None,
    custom_bullets: str | None = None,
    missing_keywords: list[str] | None = None,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> dict[str, Any]:
    """Generate truthful bullet rewrites, summaries, and keyword suggestions via Ollama."""
    if not resume_text or not resume_text.strip():
        raise ResumeImprovementError("Resume text is empty and cannot be improved.")

    cleaned_jd = (job_description or "").strip()
    if cleaned_jd and len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
        raise ResumeImprovementError(
            f"Job description is too short (minimum {MIN_JOB_DESCRIPTION_CHARS} characters), "
            "or leave it blank for general resume improvements."
        )

    prompt = build_improvement_prompt(
        resume_text=resume_text,
        job_description=cleaned_jd or None,
        custom_bullets=custom_bullets,
        missing_keywords=missing_keywords,
    )

    try:
        parsed = call_ollama_json(
            system_prompt=IMPROVER_SYSTEM_PROMPT,
            user_prompt=prompt,
            base_url=base_url,
            model=model,
            timeout=timeout,
            temperature=0.25,
            num_predict=1000,
        )
    except ResumeAnalysisError as exc:
        raise ResumeImprovementError(str(exc)) from exc

    raw_recs = parsed.get("actionable_recommendations")
    recommendations = (
        [str(item).strip() for item in raw_recs if str(item).strip()]
        if isinstance(raw_recs, list)
        else []
    )

    return {
        "bullet_rewrites": _normalize_rewrites(parsed.get("bullet_rewrites")),
        "professional_summaries": _normalize_summaries(
            parsed.get("professional_summaries")
        ),
        "suggested_keywords": _normalize_keywords(parsed.get("suggested_keywords")),
        "actionable_recommendations": recommendations,
    }
