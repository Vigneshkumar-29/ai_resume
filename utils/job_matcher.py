"""Job description matching and semantic similarity module (Phase 2)."""

from functools import lru_cache
import re
from typing import Any, Callable

import numpy as np
from sentence_transformers import SentenceTransformer

from utils.resume_analyzer import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    MAX_RESUME_CHARS,
    ResumeAnalysisError,
    call_ollama_json,
)
from utils.skill_extractor import (
    MIN_JOB_DESCRIPTION_CHARS,
    SkillExtractionError,
    deduplicate_skills,
    extract_job_skills,
    extract_resume_skills,
)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-V2"
DEFAULT_SKILL_SIMILARITY_THRESHOLD = 0.78

RELEVANCE_SYSTEM_PROMPT = (
    "You are an objective technical career advisor. "
    "Evaluate how a candidate's actual resume experience aligns with a job description. "
    "Never invent projects, roles, skills, or achievements that are not in the resume. "
    "Always return valid JSON."
)


class JobMatchError(Exception):
    """Raised when job description matching or semantic similarity fails."""


@lru_cache(maxsize=1)
def get_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> SentenceTransformer:
    """Load and cache the local Sentence Transformer model."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        try:
            return SentenceTransformer(model_name)
        except Exception as exc:
            raise JobMatchError(
                f"Could not load Sentence Transformer model '{model_name}'."
            ) from exc


def _chunk_text(text: str, words_per_chunk: int = 160) -> list[str]:
    """Split long text into word chunks so long documents are not truncated."""
    words = text.split()
    if not words:
        return []
    return [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), words_per_chunk)
    ]


def _encode_document(model: SentenceTransformer, text: str) -> np.ndarray:
    """Encode a document by mean-pooling normalized chunk embeddings."""
    chunks = _chunk_text(text)
    if not chunks:
        raise JobMatchError("Cannot compute semantic similarity for empty text.")

    embeddings = model.encode(chunks, normalize_embeddings=True)
    mean_vec = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm == 0:
        return mean_vec
    return mean_vec / norm


def compute_semantic_similarity(
    resume_text: str,
    job_description: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> float:
    """Compute cosine semantic similarity (0.0 to 100.0%) between resume and JD."""
    if not resume_text or not resume_text.strip():
        raise JobMatchError("Resume text is empty.")
    if not job_description or len(job_description.strip()) < MIN_JOB_DESCRIPTION_CHARS:
        raise JobMatchError(
            "Please provide a valid job description (at least 20 characters)."
        )

    model = get_embedding_model(model_name)
    resume_vec = _encode_document(model, resume_text)
    jd_vec = _encode_document(model, job_description)
    cosine_score = float(np.dot(resume_vec, jd_vec))
    clamped = max(0.0, min(1.0, cosine_score))
    return round(clamped * 100.0, 1)


def _normalize_skill_key(skill: str) -> str:
    """Normalize a skill name for reliable case- and punctuation-insensitive matching."""
    cleaned = re.sub(r"[^a-z0-9+#.\s]", " ", skill.casefold())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned.endswith("apis"):
        cleaned = cleaned[:-1]
    return cleaned


def _compare_skill_group(
    resume_skills: list[str],
    target_skills: list[str],
    model: SentenceTransformer | None,
    similarity_threshold: float,
) -> dict[str, Any]:
    """Compare target skills against resume skills using exact + semantic matching."""
    normalized_resume = {_normalize_skill_key(s): s for s in resume_skills if s.strip()}

    exact_matches: list[str] = []
    unmatched_targets: list[str] = []
    for target in deduplicate_skills(target_skills):
        key = _normalize_skill_key(target)
        if key in normalized_resume:
            exact_matches.append(target)
        else:
            unmatched_targets.append(target)

    semantic_matches: list[dict[str, Any]] = []
    missing_skills: list[str] = []

    if unmatched_targets and resume_skills and model is not None:
        try:
            resume_embs = np.atleast_2d(
                model.encode(resume_skills, normalize_embeddings=True)
            )
            target_embs = np.atleast_2d(
                model.encode(unmatched_targets, normalize_embeddings=True)
            )
            sim_matrix = np.matmul(target_embs, resume_embs.T)
        except Exception as exc:
            raise JobMatchError(
                f"Failed while comparing skill embeddings: {exc}"
            ) from exc

        for idx, target in enumerate(unmatched_targets):
            best_idx = int(np.argmax(sim_matrix[idx]))
            best_score = float(sim_matrix[idx][best_idx])
            if best_score >= similarity_threshold:
                semantic_matches.append(
                    {
                        "required_skill": target,
                        "matched_resume_skill": resume_skills[best_idx],
                        "similarity": round(best_score * 100.0, 1),
                    }
                )
            else:
                missing_skills.append(target)
    else:
        missing_skills = unmatched_targets

    matching_skills = exact_matches + [
        item["required_skill"] for item in semantic_matches
    ]
    return {
        "matching_skills": matching_skills,
        "exact_matches": exact_matches,
        "semantic_matches": semantic_matches,
        "missing_skills": missing_skills,
    }


def compare_skills(
    resume_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str] | None = None,
    similarity_threshold: float = DEFAULT_SKILL_SIMILARITY_THRESHOLD,
    use_semantic_skill_matching: bool = True,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Compare candidate skills with required and preferred job skills."""
    clean_resume = deduplicate_skills(resume_skills)
    clean_required = deduplicate_skills(required_skills)
    clean_preferred = deduplicate_skills(preferred_skills or [])

    model = (
        get_embedding_model(model_name)
        if use_semantic_skill_matching and clean_resume and (clean_required or clean_preferred)
        else None
    )

    required_result = _compare_skill_group(
        clean_resume, clean_required, model, similarity_threshold
    )
    preferred_result = _compare_skill_group(
        clean_resume, clean_preferred, model, similarity_threshold
    )

    total_required = len(clean_required)
    matched_count = len(required_result["matching_skills"])
    coverage_pct = (
        round((matched_count / total_required) * 100.0, 1) if total_required > 0 else 0.0
    )

    return {
        "matching_skills": required_result["matching_skills"],
        "exact_matches": required_result["exact_matches"],
        "semantic_matches": required_result["semantic_matches"],
        "missing_skills": required_result["missing_skills"],
        "matched_preferred_skills": preferred_result["matching_skills"],
        "missing_preferred_skills": preferred_result["missing_skills"],
        "required_skill_count": total_required,
        "matched_skill_count": matched_count,
        "skill_match_percentage": coverage_pct,
    }


def explain_experience_relevance(
    resume_text: str,
    job_description: str,
    matching_skills: list[str],
    missing_skills: list[str],
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> dict[str, Any]:
    """Use local Llama 3.1 to explain how the candidate's experience aligns with the JD."""
    trimmed_resume = resume_text.strip()[:MAX_RESUME_CHARS]
    trimmed_jd = job_description.strip()[:MAX_RESUME_CHARS]

    prompt = f"""Compare the candidate's resume against the job description and explain the relevance of their experience.

Matching skills detected: {matching_skills}
Missing skills detected: {missing_skills}

Return JSON with this exact schema:
{{
  "experience_relevance": "3 to 5 clear sentences explaining how the candidate's actual projects, education, and work experience align with the job requirements, and noting key gaps.",
  "relevant_highlights": ["2 to 4 factual highlights from the resume relevant to this role"],
  "recommendations": ["2 to 4 honest, practical recommendations to bridge gaps without inventing experience"]
}}

Strict rules:
- Cite ONLY experience, projects, education, and skills actually present in the resume.
- Do NOT invent qualifications or fabricate achievements.

Resume text:
\"\"\"
{trimmed_resume}
\"\"\"

Job description:
\"\"\"
{trimmed_jd}
\"\"\""""

    try:
        parsed = call_ollama_json(
            system_prompt=RELEVANCE_SYSTEM_PROMPT,
            user_prompt=prompt,
            base_url=base_url,
            model=model,
            timeout=timeout,
            temperature=0.2,
            num_predict=550,
        )
    except ResumeAnalysisError as exc:
        raise JobMatchError(str(exc)) from exc

    relevance = (
        str(parsed.get("experience_relevance") or "").strip()
        or "Experience relevance could not be summarized."
    )
    raw_highlights = parsed.get("relevant_highlights")
    highlights = (
        [str(item).strip() for item in raw_highlights if str(item).strip()]
        if isinstance(raw_highlights, list)
        else []
    )
    raw_recs = parsed.get("recommendations")
    recommendations = (
        [str(item).strip() for item in raw_recs if str(item).strip()]
        if isinstance(raw_recs, list)
        else []
    )

    return {
        "experience_relevance": relevance,
        "relevant_highlights": highlights,
        "recommendations": recommendations,
    }


def match_resume_to_job(
    resume_text: str,
    job_description: str,
    cached_resume_skills: list[str] | None = None,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    progress_callback: Callable[[int, str], None] | None = None,
    cached_jd_skills: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Run full Phase 2 resume-to-job matching and semantic similarity analysis."""
    if not resume_text or not resume_text.strip():
        raise JobMatchError("Resume text is empty.")

    cleaned_jd = (job_description or "").strip()
    if len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
        raise JobMatchError(
            "Please paste a valid job description (at least 20 characters)."
        )

    def _notify(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, msg)

    try:
        if cached_resume_skills is not None:
            resume_skills = deduplicate_skills(cached_resume_skills)
        else:
            _notify(15, "Extracting skills from your resume with Llama 3.1...")
            extracted_resume = extract_resume_skills(
                resume_text, base_url=base_url, model=model
            )
            resume_skills = deduplicate_skills(
                extracted_resume["technical_skills"] + extracted_resume["soft_skills"]
            )

        if cached_jd_skills is not None:
            jd_skills = {
                "required_technical_skills": deduplicate_skills(
                    cached_jd_skills.get("required_technical_skills", [])
                ),
                "required_soft_skills": deduplicate_skills(
                    cached_jd_skills.get("required_soft_skills", [])
                ),
                "preferred_skills": deduplicate_skills(
                    cached_jd_skills.get("preferred_skills", [])
                ),
            }
        else:
            _notify(40, "Extracting required skills from job description...")
            jd_skills = extract_job_skills(cleaned_jd, base_url=base_url, model=model)
    except SkillExtractionError as exc:
        raise JobMatchError(str(exc)) from exc

    required_skills = deduplicate_skills(
        jd_skills["required_technical_skills"] + jd_skills["required_soft_skills"]
    )
    preferred_skills = jd_skills["preferred_skills"]

    _notify(65, "Computing Sentence Transformers semantic similarity...")
    semantic_similarity = compute_semantic_similarity(
        resume_text, cleaned_jd, model_name=embedding_model_name
    )
    skill_comparison = compare_skills(
        resume_skills=resume_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        model_name=embedding_model_name,
    )
    _notify(80, "Evaluating experience relevance with Llama 3.1...")
    relevance = explain_experience_relevance(
        resume_text=resume_text,
        job_description=cleaned_jd,
        matching_skills=skill_comparison["matching_skills"],
        missing_skills=skill_comparison["missing_skills"],
        base_url=base_url,
        model=model,
    )

    return {
        "semantic_similarity": semantic_similarity,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "skill_comparison": skill_comparison,
        "experience_relevance": relevance["experience_relevance"],
        "relevant_highlights": relevance["relevant_highlights"],
        "recommendations": relevance["recommendations"],
    }
