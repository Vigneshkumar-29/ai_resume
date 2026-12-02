"""Transparent ATS-style resume structure, formatting, and keyword analyzer (Phase 3)."""

import re
from typing import Any

from utils.job_matcher import compare_skills, compute_semantic_similarity
from utils.skill_extractor import (
    MIN_JOB_DESCRIPTION_CHARS,
    SkillExtractionError,
    deduplicate_skills,
    extract_job_skills,
    extract_resume_skills,
)

ATS_DISCLAIMER = (
    "This score is a transparent, rule-based estimate calculated from the criteria "
    "below. It is NOT an actual score from any commercial ATS platform."
)

# Common English stopwords excluded when extracting general JD keywords
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "we", "our", "they", "their", "this", "these",
    "those", "can", "could", "should", "would", "may", "might", "must", "shall",
    "about", "above", "after", "all", "also", "any", "because", "been", "before",
    "being", "between", "both", "but", "each", "few", "more", "most", "other",
    "over", "same", "some", "such", "than", "then", "there", "through", "under",
    "until", "up", "very", "what", "when", "where", "which", "while", "who",
    "work", "working", "role", "team", "years", "year", "experience", "strong",
    "good", "ability", "using", "build", "building", "knowledge", "understanding",
    "looking", "candidate", "requirements", "responsibilities", "qualifications",
    "preferred", "plus", "bonus", "skills", "skill", "required", "nice", "have",
}

_SECTION_PATTERNS: dict[str, list[str]] = {
    "Contact Information": [
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        r"(?:\+?\d[\d\s\-()]{7,}\d)",
        r"\blinkedin\.com\b",
        r"\bgithub\.com\b",
    ],
    "Summary / Profile": [
        r"^\s*(?:professional\s+summary|summary|profile|objective|career\s+objective|about\s+me)\b",
    ],
    "Education": [
        r"^\s*(?:education|academic\s+background|academics|qualifications)\b",
        r"\b(?:b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|bachelor|master|university|college)\b",
    ],
    "Skills": [
        r"^\s*(?:skills|technical\s+skills|core\s+competencies|technologies|tech\s+stack)\b",
    ],
    "Experience / Projects": [
        r"^\s*(?:experience|work\s+experience|employment|internships?|projects?|personal\s+projects|academic\s+projects)\b",
    ],
}

_ACTION_VERBS = {
    "achieved", "analyzed", "architected", "automated", "built", "collaborated",
    "configured", "created", "debugged", "delivered", "deployed", "designed",
    "developed", "engineered", "enhanced", "evaluated", "executed", "implemented",
    "improved", "integrated", "launched", "led", "managed", "migrated",
    "optimized", "organized", "parsed", "reduced", "refactored", "researched",
    "resolved", "streamlined", "tested", "trained",
}


class ATSAnalysisError(Exception):
    """Raised when ATS analysis receives invalid input or fails."""


def check_resume_sections(resume_text: str) -> dict[str, Any]:
    """Check whether key ATS-standard resume sections are present."""
    present: list[str] = []
    missing: list[str] = []

    for section_name, patterns in _SECTION_PATTERNS.items():
        if section_name == "Contact Information":
            has_email = bool(re.search(patterns[0], resume_text, re.IGNORECASE))
            has_other = any(
                bool(re.search(pat, resume_text, re.IGNORECASE))
                for pat in patterns[1:]
            )
            matched = has_email or has_other
        else:
            matched = any(
                bool(re.search(pat, resume_text, re.IGNORECASE | re.MULTILINE))
                for pat in patterns
            )

        if matched:
            present.append(section_name)
        else:
            missing.append(section_name)

    return {
        "present_sections": present,
        "missing_sections": missing,
        "present_count": len(present),
        "total_sections": len(_SECTION_PATTERNS),
    }


def analyze_formatting_and_structure(
    resume_text: str,
    page_count: int = 1,
) -> dict[str, Any]:
    """Inspect extracted resume text for potential ATS formatting and structure issues."""
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    words = resume_text.split()
    word_count = len(words)

    issues: list[dict[str, str]] = []
    strengths: list[str] = []
    score = 25.0

    # 1. Word count / content density check (up to 7 pts)
    if word_count < 120:
        score -= 5.0
        issues.append(
            {
                "severity": "warning",
                "issue": f"Very low word count ({word_count} words).",
                "suggestion": "Add clearer details about your education, projects, and technical skills.",
            }
        )
    elif word_count > 1200:
        score -= 2.5
        issues.append(
            {
                "severity": "info",
                "issue": f"Resume is quite long ({word_count} words).",
                "suggestion": "Consider tightening bullet points so key skills stand out quickly.",
            }
        )
    else:
        strengths.append(f"Balanced word count ({word_count} words).")

    # 2. Page count check (up to 6 pts)
    if page_count > 2:
        score -= 3.5
        issues.append(
            {
                "severity": "warning",
                "issue": f"Resume spans {page_count} pages.",
                "suggestion": "For fresher/early-career roles, aim for 1 to 2 concise pages.",
            }
        )
    else:
        strengths.append(f"Clean page count ({page_count} page{'s' if page_count != 1 else ''}).")

    # 3. Bullet points & structured readability (up to 6 pts)
    bullet_lines = [
        line for line in lines if re.match(r"^(?:[-*•▪◦]|\d+\.)\s+", line)
    ]
    if len(bullet_lines) >= 3:
        strengths.append(f"Uses structured bullet points ({len(bullet_lines)} detected).")
    else:
        score -= 3.5
        issues.append(
            {
                "severity": "warning",
                "issue": "Few or no standard bullet points detected.",
                "suggestion": "Use simple '-' or '•' bullets to describe projects and experience clearly.",
            }
        )

    # 4. PDF extraction artifacts / fragmented multi-column text (up to 6 pts)
    cid_artifacts = len(re.findall(r"\(cid:\d+\)|\ufffd", resume_text))
    if cid_artifacts > 0:
        score -= 4.0
        issues.append(
            {
                "severity": "warning",
                "issue": f"Detected {cid_artifacts} unreadable character/glyph artifacts.",
                "suggestion": "Export your resume with standard system fonts and avoid custom icon fonts.",
            }
        )
    else:
        strengths.append("No unreadable PDF font or glyph artifacts detected.")

    if len(lines) >= 12:
        short_lines = sum(1 for line in lines if len(line.split()) <= 2)
        short_ratio = short_lines / len(lines)
        if short_ratio > 0.55:
            score -= 3.0
            issues.append(
                {
                    "severity": "warning",
                    "issue": "High proportion of very short fragmented lines.",
                    "suggestion": "Avoid multi-column tables or text boxes; a single-column layout parses best in ATS.",
                }
            )
        else:
            strengths.append("Text flows cleanly without heavy column fragmentation.")

    # 5. Contact & quantifiable impact checks (informational bonuses/tips)
    has_email = bool(
        re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", resume_text)
    )
    if not has_email:
        score -= 2.0
        issues.append(
            {
                "severity": "warning",
                "issue": "No email address detected in extracted text.",
                "suggestion": "Place your email as plain text in the main body (not inside a header image).",
            }
        )

    lower_words = {re.sub(r"[^a-z]", "", w.casefold()) for w in words}
    found_verbs = sorted(lower_words & _ACTION_VERBS)
    has_metrics = bool(re.search(r"\b\d+(?:\.\d+)?%|\b\d+\+", resume_text))
    if not has_metrics:
        issues.append(
            {
                "severity": "info",
                "issue": "No quantifiable metrics (percentages or counts) detected.",
                "suggestion": "Where accurate, include measurable outcomes (e.g., 'reduced load time by 20%').",
            }
        )
    else:
        strengths.append("Includes measurable metrics or numerical outcomes.")

    bounded_score = round(max(0.0, min(25.0, score)), 1)
    return {
        "structure_score": bounded_score,
        "structure_max": 25.0,
        "word_count": word_count,
        "page_count": page_count,
        "bullet_count": len(bullet_lines),
        "action_verbs_found": found_verbs[:12],
        "has_metrics": has_metrics,
        "formatting_issues": issues,
        "structure_strengths": strengths,
    }


def _extract_jd_keywords(job_description: str, max_keywords: int = 20) -> list[str]:
    """Extract notable single-word technical/domain terms from a job description."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-/]{1,}", job_description)
    counts: dict[str, int] = {}
    display_form: dict[str, str] = {}

    for token in tokens:
        cleaned = token.strip(".,;:/()-")
        if len(cleaned) < 2:
            continue
        key = cleaned.casefold()
        if key in _STOPWORDS:
            continue
        counts[key] = counts.get(key, 0) + 1
        if key not in display_form:
            display_form[key] = cleaned

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [display_form[key] for key, _ in ranked[:max_keywords]]


def _term_in_text(term: str, text_lower: str) -> bool:
    """Check whether a skill or keyword appears in lowercased text safely."""
    escaped = re.escape(term.casefold().strip())
    if not escaped:
        return False
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return bool(re.search(pattern, text_lower))


def analyze_ats_keywords(
    resume_text: str,
    job_description: str | None = None,
    resume_skills: list[str] | None = None,
    jd_skills: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Analyze keyword coverage against a job description or general resume signals."""
    resume_lower = resume_text.casefold()

    if job_description and len(job_description.strip()) >= MIN_JOB_DESCRIPTION_CHARS:
        if jd_skills is None:
            jd_skills = extract_job_skills(job_description)

        target_terms = deduplicate_skills(
            jd_skills.get("required_technical_skills", [])
            + jd_skills.get("preferred_skills", [])
            + _extract_jd_keywords(job_description, max_keywords=15)
        )

        # Combine literal text matching with skill comparison when resume_skills exist
        matched_keywords: list[str] = []
        missing_keywords: list[str] = []

        skill_matches_set: set[str] = set()
        if resume_skills:
            skill_comp = compare_skills(
                resume_skills=resume_skills,
                required_skills=target_terms,
                use_semantic_skill_matching=True,
            )
            skill_matches_set = {m.casefold() for m in skill_comp["matching_skills"]}

        for term in target_terms:
            if _term_in_text(term, resume_lower) or term.casefold() in skill_matches_set:
                matched_keywords.append(term)
            else:
                missing_keywords.append(term)

        total = len(target_terms)
        match_pct = round((len(matched_keywords) / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "mode": "job_targeted",
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "total_keywords": total,
            "keyword_match_percentage": match_pct,
        }

    # General ATS readiness mode (no JD provided)
    words = {re.sub(r"[^a-z]", "", w.casefold()) for w in resume_text.split()}
    action_verbs = sorted(words & _ACTION_VERBS)
    detected_terms = deduplicate_skills(resume_skills or [])
    return {
        "mode": "general",
        "matched_keywords": detected_terms,
        "missing_keywords": [],
        "total_keywords": len(detected_terms),
        "keyword_match_percentage": None,
        "action_verbs": action_verbs,
    }


def run_ats_analysis(
    resume_text: str,
    page_count: int = 1,
    job_description: str | None = None,
    cached_resume_skills: list[str] | None = None,
    cached_jd_skills: dict[str, list[str]] | None = None,
    cached_semantic_similarity: float | None = None,
) -> dict[str, Any]:
    """Run transparent ATS analysis and return a scored breakdown."""
    if not resume_text or not resume_text.strip():
        raise ATSAnalysisError("Resume text is empty and cannot be analyzed.")

    cleaned_jd = (job_description or "").strip()
    has_jd = bool(cleaned_jd)
    if has_jd and len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
        raise ATSAnalysisError(
            f"Job description is too short (minimum {MIN_JOB_DESCRIPTION_CHARS} characters), "
            "or leave it blank for a general ATS check."
        )

    sections = check_resume_sections(resume_text)
    structure = analyze_formatting_and_structure(resume_text, page_count=page_count)

    resume_skills = cached_resume_skills
    if resume_skills is None and has_jd:
        try:
            extracted = extract_resume_skills(resume_text)
            resume_skills = deduplicate_skills(
                extracted["technical_skills"] + extracted["soft_skills"]
            )
        except SkillExtractionError as exc:
            raise ATSAnalysisError(str(exc)) from exc

    try:
        keywords = analyze_ats_keywords(
            resume_text=resume_text,
            job_description=cleaned_jd if has_jd else None,
            resume_skills=resume_skills,
            jd_skills=cached_jd_skills,
        )
    except SkillExtractionError as exc:
        raise ATSAnalysisError(str(exc)) from exc

    breakdown: list[dict[str, Any]] = []

    if has_jd:
        # 1. Sections (25 pts)
        section_pts = round(
            (sections["present_count"] / sections["total_sections"]) * 25.0, 1
        )
        breakdown.append(
            {
                "criterion": "Essential Resume Sections",
                "earned": section_pts,
                "max": 25.0,
                "explanation": (
                    f"{sections['present_count']} of {sections['total_sections']} "
                    "standard sections detected."
                ),
            }
        )

        # 2. Structure & Formatting (25 pts)
        structure_pts = float(structure["structure_score"])
        breakdown.append(
            {
                "criterion": "Formatting & Parseability",
                "earned": structure_pts,
                "max": 25.0,
                "explanation": (
                    f"Evaluated length ({structure['word_count']} words), "
                    f"bullets ({structure['bullet_count']}), and PDF text cleanliness."
                ),
            }
        )

        # 3. JD Keyword Coverage (35 pts)
        kw_pct = float(keywords["keyword_match_percentage"] or 0.0)
        keyword_pts = round((kw_pct / 100.0) * 35.0, 1)
        breakdown.append(
            {
                "criterion": "Job Description Keyword Match",
                "earned": keyword_pts,
                "max": 35.0,
                "explanation": (
                    f"Matched {len(keywords['matched_keywords'])} of "
                    f"{keywords['total_keywords']} extracted JD keywords ({kw_pct:.1f}%)."
                ),
            }
        )

        # 4. Contextual Semantic Similarity (15 pts)
        sem_sim = (
            float(cached_semantic_similarity)
            if cached_semantic_similarity is not None
            else compute_semantic_similarity(resume_text, cleaned_jd)
        )
        semantic_pts = round((sem_sim / 100.0) * 15.0, 1)
        breakdown.append(
            {
                "criterion": "Semantic Context Alignment",
                "earned": semantic_pts,
                "max": 15.0,
                "explanation": (
                    f"Sentence Transformers cosine similarity of {sem_sim:.1f}% "
                    "between resume and job description."
                ),
            }
        )
        total_score = round(section_pts + structure_pts + keyword_pts + semantic_pts, 1)
    else:
        # General ATS Readiness (100 pts total)
        section_pts = round(
            (sections["present_count"] / sections["total_sections"]) * 40.0, 1
        )
        breakdown.append(
            {
                "criterion": "Essential Resume Sections",
                "earned": section_pts,
                "max": 40.0,
                "explanation": (
                    f"{sections['present_count']} of {sections['total_sections']} "
                    "standard sections detected."
                ),
            }
        )

        structure_pts = round((float(structure["structure_score"]) / 25.0) * 40.0, 1)
        breakdown.append(
            {
                "criterion": "Formatting & Parseability",
                "earned": structure_pts,
                "max": 40.0,
                "explanation": (
                    f"Evaluated length ({structure['word_count']} words), "
                    f"bullets ({structure['bullet_count']}), and PDF text cleanliness."
                ),
            }
        )

        action_count = len(structure["action_verbs_found"])
        impact_pts = min(14.0, action_count * 2.5) + (6.0 if structure["has_metrics"] else 0.0)
        impact_pts = round(min(20.0, impact_pts), 1)
        breakdown.append(
            {
                "criterion": "Action Verbs & Measurable Impact",
                "earned": impact_pts,
                "max": 20.0,
                "explanation": (
                    f"{action_count} strong action verbs detected; "
                    + ("quantifiable metrics present." if structure["has_metrics"] else "no numeric metrics detected.")
                ),
            }
        )
        total_score = round(section_pts + structure_pts + impact_pts, 1)

    return {
        "overall_score": min(100.0, total_score),
        "mode": "job_targeted" if has_jd else "general",
        "disclaimer": ATS_DISCLAIMER,
        "score_breakdown": breakdown,
        "sections": sections,
        "structure": structure,
        "keywords": keywords,
    }
