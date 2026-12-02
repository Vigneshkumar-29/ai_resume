"""In-memory downloadable report generator for AI Resume Analyzer (Phase 5)."""

from datetime import datetime
import json
from typing import Any


def build_json_report(
    filename: str,
    word_count: int,
    page_count: int,
    analysis_result: dict[str, Any] | None = None,
    job_match_result: dict[str, Any] | None = None,
    ats_result: dict[str, Any] | None = None,
    improvement_result: dict[str, Any] | None = None,
) -> str:
    """Serialize all completed phase results into a formatted JSON string."""
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "document": {
            "filename": filename,
            "page_count": page_count,
            "word_count": word_count,
        },
        "resume_analysis": analysis_result,
        "job_match": job_match_result,
        "ats_analysis": ats_result,
        "resume_improvements": improvement_result,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _md_bullets(items: list[str], fallback: str = "_None detected._") -> list[str]:
    """Format a list of strings as Markdown bullet lines."""
    if not items:
        return [fallback]
    return [f"- {item}" for item in items]


def build_markdown_report(
    filename: str,
    word_count: int,
    page_count: int,
    analysis_result: dict[str, Any] | None = None,
    job_match_result: dict[str, Any] | None = None,
    ats_result: dict[str, Any] | None = None,
    improvement_result: dict[str, Any] | None = None,
) -> str:
    """Build a clean, structured Markdown report for all completed analysis phases."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# AI Resume Analyzer Report",
        "",
        f"- **File:** {filename}",
        f"- **Pages:** {page_count}",
        f"- **Extracted Words:** {word_count}",
        f"- **Generated At:** {generated_at}",
        "",
    ]

    if not any([analysis_result, job_match_result, ats_result, improvement_result]):
        lines.append("_No analysis phases have been run yet._")
        return "\n".join(lines)

    if analysis_result:
        info = analysis_result.get("candidate_info", {})
        lines.extend(
            [
                "---",
                "## 1. Resume Analysis",
                "",
                "### Candidate Summary",
                analysis_result.get("candidate_summary", "_No summary available._"),
                "",
                f"**Candidate Name:** {info.get('name', 'Not found')}",
                "",
                "### Education",
                *_md_bullets(info.get("education", [])),
                "",
                "### Work Experience",
                *_md_bullets(info.get("work_experience", [])),
                "",
                "### Projects",
                *_md_bullets(info.get("projects", [])),
                "",
                "### Certifications",
                *_md_bullets(info.get("certifications", [])),
                "",
                "### Technical Skills",
                ", ".join(analysis_result.get("technical_skills", [])) or "_None detected._",
                "",
                "### Soft Skills",
                ", ".join(analysis_result.get("soft_skills", [])) or "_None detected._",
                "",
                "### Resume Strengths",
                *_md_bullets(analysis_result.get("strengths", [])),
                "",
                "### Improvement Suggestions",
                *_md_bullets(analysis_result.get("improvement_suggestions", [])),
                "",
            ]
        )

    if job_match_result:
        comp = job_match_result.get("skill_comparison", {})
        lines.extend(
            [
                "---",
                "## 2. Job Description Match",
                "",
                f"- **Semantic Similarity (Sentence Transformers):** {job_match_result.get('semantic_similarity', 0.0):.1f}%",
                f"- **Required Skill Match:** {comp.get('skill_match_percentage', 0.0):.1f}% ({comp.get('matched_skill_count', 0)} / {comp.get('required_skill_count', 0)})",
                "",
                "### Matching Required Skills",
                ", ".join(comp.get("matching_skills", [])) or "_None matched._",
                "",
                "### Missing Required Skills",
                ", ".join(comp.get("missing_skills", [])) or "_None missing._",
                "",
                "### Experience Relevance",
                job_match_result.get("experience_relevance", "_Not available._"),
                "",
                "### Relevant Highlights",
                *_md_bullets(job_match_result.get("relevant_highlights", [])),
                "",
                "### Recommendations",
                *_md_bullets(job_match_result.get("recommendations", [])),
                "",
            ]
        )

    if ats_result:
        sections = ats_result.get("sections", {})
        structure = ats_result.get("structure", {})
        keywords = ats_result.get("keywords", {})
        lines.extend(
            [
                "---",
                "## 3. Transparent ATS Analysis",
                "",
                f"> **Note:** {ats_result.get('disclaimer', '')}",
                "",
                f"**Transparent ATS Score:** {ats_result.get('overall_score', 0.0):.1f} / 100",
                "",
                "| Criterion | Earned | Max | Details |",
                "|---|---:|---:|---|",
            ]
        )
        for item in ats_result.get("score_breakdown", []):
            lines.append(
                f"| {item.get('criterion', '')} | {item.get('earned', 0):.1f} | "
                f"{item.get('max', 0):.0f} | {item.get('explanation', '')} |"
            )

        formatting_issues = structure.get("formatting_issues", [])
        formatting_lines = (
            [
                f"- **{issue.get('severity', 'info').title()}:** {issue.get('issue', '')} — {issue.get('suggestion', '')}"
                for issue in formatting_issues
            ]
            if formatting_issues
            else ["- No formatting warnings detected."]
        )

        lines.extend(
            [
                "",
                "### Detected Sections",
                ", ".join(sections.get("present_sections", [])) or "_None._",
                "",
                "### Missing Sections",
                ", ".join(sections.get("missing_sections", [])) or "_None._",
                "",
                "### Formatting Issues & Tips",
                *formatting_lines,
                "",
            ]
        )
        if keywords.get("mode") == "job_targeted":
            lines.extend(
                [
                    "### Matched JD Keywords",
                    ", ".join(keywords.get("matched_keywords", [])) or "_None._",
                    "",
                    "### Missing JD Keywords",
                    ", ".join(keywords.get("missing_keywords", [])) or "_None._",
                    "",
                ]
            )

    if improvement_result:
        lines.extend(
            [
                "---",
                "## 4. Resume Improvement Assistant",
                "",
                "### Improved Professional Summaries",
            ]
        )
        for item in improvement_result.get("professional_summaries", []):
            lines.append(f"- **{item.get('style', 'Option')}:** {item.get('summary', '')}")

        lines.extend(["", "### Bullet Point Rewrites"])
        for idx, item in enumerate(improvement_result.get("bullet_rewrites", []), start=1):
            lines.extend(
                [
                    f"{idx}. **Original:** {item.get('original', '')}",
                    f"   - **Improved:** {item.get('improved', '')}",
                    f"   - **Why:** {item.get('reason', '')}",
                ]
            )

        lines.extend(["", "### Suggested Technical Keywords"])
        for item in improvement_result.get("suggested_keywords", []):
            lines.append(
                f"- **{item.get('keyword', '')}** ({item.get('where_to_add', '')}): {item.get('note', '')}"
            )

        lines.extend(
            [
                "",
                "### Actionable Recommendations",
                *_md_bullets(improvement_result.get("actionable_recommendations", [])),
                "",
            ]
        )

    return "\n".join(lines)
