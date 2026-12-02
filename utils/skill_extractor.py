"""Skill extraction helpers for resumes and job descriptions (Phase 2)."""

from typing import Any

from utils.resume_analyzer import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MAX_RESUME_CHARS,
    ResumeAnalysisError,
    call_ollama_json,
)

MIN_JOB_DESCRIPTION_CHARS = 20

SKILL_EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise skill extraction assistant. "
    "Extract only skills explicitly mentioned in the provided text. "
    "Never invent or infer unstated skills. "
    "Keep each skill concise (1 to 4 words, e.g., 'Python', 'REST APIs', 'SQL'). "
    "Always return valid JSON."
)


class SkillExtractionError(Exception):
    """Raised when skill extraction fails or receives invalid input."""


def deduplicate_skills(skills: Any) -> list[str]:
    """Return unique non-empty skills preserving first-seen casing and order."""
    if skills is None:
        return []
    if isinstance(skills, str):
        items: list[Any] = [part.strip() for part in skills.split(",")]
    elif isinstance(skills, list):
        items = skills
    else:
        return []

    seen: set[str] = set()
    unique_skills: list[str] = []
    for raw in items:
        if isinstance(raw, dict):
            skill = str(raw.get("name") or raw.get("skill") or "").strip()
        else:
            skill = str(raw).strip() if raw is not None else ""
        if not skill:
            continue
        key = skill.casefold()
        if key not in seen:
            seen.add(key)
            unique_skills.append(skill)
    return unique_skills


def extract_resume_skills(
    resume_text: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> dict[str, list[str]]:
    """Extract technical and soft skills explicitly present in a resume."""
    if not resume_text or not resume_text.strip():
        raise SkillExtractionError("Resume text is empty.")

    trimmed_text = resume_text.strip()[:MAX_RESUME_CHARS]
    prompt = f"""Extract the candidate's skills explicitly mentioned in the resume text below.

Return JSON with this exact schema:
{{
  "technical_skills": ["Programming languages, frameworks, libraries, databases, cloud/DevOps tools, methodologies"],
  "soft_skills": ["Communication, teamwork, leadership, problem-solving, etc. if explicitly present"]
}}

Rules:
- Only include skills explicitly mentioned in the resume text.
- Separate compound lists into individual skills (e.g., "Python, SQL" -> ["Python", "SQL"]).
- Return [] if none are found.

Resume text:
\"\"\"
{trimmed_text}
\"\"\""""

    try:
        parsed = call_ollama_json(
            system_prompt=SKILL_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=prompt,
            base_url=base_url,
            model=model,
            timeout=timeout,
            temperature=0.1,
            num_predict=500,
        )
    except ResumeAnalysisError as exc:
        raise SkillExtractionError(str(exc)) from exc

    return {
        "technical_skills": deduplicate_skills(parsed.get("technical_skills", [])),
        "soft_skills": deduplicate_skills(parsed.get("soft_skills", [])),
    }


def extract_job_skills(
    job_description: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> dict[str, list[str]]:
    """Extract required and preferred skills from a job description."""
    cleaned_jd = (job_description or "").strip()
    if len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
        raise SkillExtractionError(
            "Please enter a meaningful job description (at least 20 characters)."
        )

    trimmed_jd = cleaned_jd[:MAX_RESUME_CHARS]
    prompt = f"""Extract the skills requested in the job description below.

Return JSON with this exact schema:
{{
  "required_technical_skills": ["Must-have technical skills, languages, frameworks, tools"],
  "required_soft_skills": ["Must-have interpersonal or workplace skills"],
  "preferred_skills": ["Nice-to-have or bonus skills if separately mentioned"]
}}

Rules:
- Only extract skills explicitly written in the job description.
- Split comma-separated skills into separate items.
- Keep skill names concise (e.g., "Python", "FastAPI", "Docker", "Git").
- Return [] for any empty category.

Job description:
\"\"\"
{trimmed_jd}
\"\"\""""

    try:
        parsed = call_ollama_json(
            system_prompt=SKILL_EXTRACTION_SYSTEM_PROMPT,
            user_prompt=prompt,
            base_url=base_url,
            model=model,
            timeout=timeout,
            temperature=0.1,
            num_predict=500,
        )
    except ResumeAnalysisError as exc:
        raise SkillExtractionError(str(exc)) from exc

    return {
        "required_technical_skills": deduplicate_skills(
            parsed.get("required_technical_skills", [])
        ),
        "required_soft_skills": deduplicate_skills(
            parsed.get("required_soft_skills", [])
        ),
        "preferred_skills": deduplicate_skills(parsed.get("preferred_skills", [])),
    }
