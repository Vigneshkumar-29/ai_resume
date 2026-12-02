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


def _append_candidate_markdown_sections(
    lines: list[str],
    analysis_result: dict[str, Any] | None = None,
    job_match_result: dict[str, Any] | None = None,
    ats_result: dict[str, Any] | None = None,
    improvement_result: dict[str, Any] | None = None,
    heading_prefix: str = "##",
) -> None:
    """Append formatted Markdown sections for completed phases of one candidate."""
    sub_prefix = f"{heading_prefix}#"

    if analysis_result:
        info = analysis_result.get("candidate_info", {})
        lines.extend(
            [
                f"{heading_prefix} 1. Resume Analysis",
                "",
                f"{sub_prefix} Candidate Summary",
                analysis_result.get("candidate_summary", "_No summary available._"),
                "",
                f"**Candidate Name:** {info.get('name', 'Not found')}",
                "",
                f"{sub_prefix} Education",
                *_md_bullets(info.get("education", [])),
                "",
                f"{sub_prefix} Work Experience",
                *_md_bullets(info.get("work_experience", [])),
                "",
                f"{sub_prefix} Projects",
                *_md_bullets(info.get("projects", [])),
                "",
                f"{sub_prefix} Certifications",
                *_md_bullets(info.get("certifications", [])),
                "",
                f"{sub_prefix} Technical Skills",
                ", ".join(analysis_result.get("technical_skills", [])) or "_None detected._",
                "",
                f"{sub_prefix} Soft Skills",
                ", ".join(analysis_result.get("soft_skills", [])) or "_None detected._",
                "",
                f"{sub_prefix} Resume Strengths",
                *_md_bullets(analysis_result.get("strengths", [])),
                "",
                f"{sub_prefix} Improvement Suggestions",
                *_md_bullets(analysis_result.get("improvement_suggestions", [])),
                "",
            ]
        )

    if job_match_result:
        comp = job_match_result.get("skill_comparison", {})
        lines.extend(
            [
                f"{heading_prefix} 2. Job Description Match",
                "",
                f"- **Semantic Similarity (Sentence Transformers):** {job_match_result.get('semantic_similarity', 0.0):.1f}%",
                f"- **Required Skill Match:** {comp.get('skill_match_percentage', 0.0):.1f}% ({comp.get('matched_skill_count', 0)} / {comp.get('required_skill_count', 0)})",
                "",
                f"{sub_prefix} Matching Required Skills",
                ", ".join(comp.get("matching_skills", [])) or "_None matched._",
                "",
                f"{sub_prefix} Missing Required Skills",
                ", ".join(comp.get("missing_skills", [])) or "_None missing._",
                "",
                f"{sub_prefix} Experience Relevance",
                job_match_result.get("experience_relevance", "_Not available._"),
                "",
                f"{sub_prefix} Relevant Highlights",
                *_md_bullets(job_match_result.get("relevant_highlights", [])),
                "",
                f"{sub_prefix} Recommendations",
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
                f"{heading_prefix} 3. Transparent ATS Analysis",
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
                f"{sub_prefix} Detected Sections",
                ", ".join(sections.get("present_sections", [])) or "_None._",
                "",
                f"{sub_prefix} Missing Sections",
                ", ".join(sections.get("missing_sections", [])) or "_None._",
                "",
                f"{sub_prefix} Formatting Issues & Tips",
                *formatting_lines,
                "",
            ]
        )
        if keywords.get("mode") == "job_targeted":
            lines.extend(
                [
                    f"{sub_prefix} Matched JD Keywords",
                    ", ".join(keywords.get("matched_keywords", [])) or "_None._",
                    "",
                    f"{sub_prefix} Missing JD Keywords",
                    ", ".join(keywords.get("missing_keywords", [])) or "_None._",
                    "",
                ]
            )

    if improvement_result:
        lines.extend(
            [
                f"{heading_prefix} 4. Resume Improvement Assistant",
                "",
                f"{sub_prefix} Improved Professional Summaries",
            ]
        )
        for item in improvement_result.get("professional_summaries", []):
            lines.append(f"- **{item.get('style', 'Option')}:** {item.get('summary', '')}")

        lines.extend(["", f"{sub_prefix} Bullet Point Rewrites"])
        for idx, item in enumerate(improvement_result.get("bullet_rewrites", []), start=1):
            lines.extend(
                [
                    f"{idx}. **Original:** {item.get('original', '')}",
                    f"   - **Improved:** {item.get('improved', '')}",
                    f"   - **Why:** {item.get('reason', '')}",
                ]
            )

        lines.extend(["", f"{sub_prefix} Suggested Technical Keywords"])
        for item in improvement_result.get("suggested_keywords", []):
            lines.append(
                f"- **{item.get('keyword', '')}** ({item.get('where_to_add', '')}): {item.get('note', '')}"
            )

        lines.extend(
            [
                "",
                f"{sub_prefix} Actionable Recommendations",
                *_md_bullets(improvement_result.get("actionable_recommendations", [])),
                "",
            ]
        )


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

    lines.append("---")
    _append_candidate_markdown_sections(
        lines,
        analysis_result=analysis_result,
        job_match_result=job_match_result,
        ats_result=ats_result,
        improvement_result=improvement_result,
        heading_prefix="##",
    )
    return "\n".join(lines)


def _sort_batch_candidates(
    candidates: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Sort candidates by Job Match and ATS scores and return (summary_row, candidate) pairs."""
    scored: list[
        tuple[tuple[float, float, float, int, str], dict[str, Any], dict[str, Any]]
    ] = []
    for idx, candidate in enumerate(candidates):
        analysis_res = candidate.get("analysis_result")
        job_match_res = candidate.get("job_match_result")
        ats_res = candidate.get("ats_result")
        improvement_res = candidate.get("improvement_result")

        comp = (job_match_res or {}).get("skill_comparison", {})
        skill_pct = (
            round(float(comp.get("skill_match_percentage", 0.0)), 1)
            if job_match_res is not None
            else None
        )
        sem_sim = (
            round(float(job_match_res.get("semantic_similarity", 0.0)), 1)
            if job_match_res is not None
            else None
        )
        ats_score = (
            round(float(ats_res.get("overall_score", 0.0)), 1)
            if ats_res is not None
            else None
        )

        completed_phases: list[str] = []
        if analysis_res is not None:
            completed_phases.append("Resume Analysis")
        if job_match_res is not None:
            completed_phases.append("Job Match")
        if ats_res is not None:
            completed_phases.append("ATS Check")
        if improvement_res is not None:
            completed_phases.append("Improvements")

        candidate_name = (
            (analysis_res or {}).get("candidate_info", {}).get("name") or "Not extracted"
        )
        filename = str(candidate.get("filename", "resume.pdf"))
        sort_key = (
            -(skill_pct if skill_pct is not None else -1.0),
            -(sem_sim if sem_sim is not None else -1.0),
            -(ats_score if ats_score is not None else -1.0),
            idx,
            filename.casefold(),
        )
        row_data = {
            "filename": filename,
            "candidate_name": candidate_name,
            "page_count": int(candidate.get("page_count", 0)),
            "word_count": int(candidate.get("word_count", 0)),
            "required_skill_match_pct": skill_pct,
            "semantic_similarity_pct": sem_sim,
            "ats_score": ats_score,
            "completed_phases": completed_phases,
        }
        scored.append((sort_key, row_data, candidate))

    scored.sort(key=lambda item: item[0])
    return [
        ({"rank": rank, **row_data}, candidate)
        for rank, (_, row_data, candidate) in enumerate(scored, start=1)
    ]


def build_batch_comparison_summary(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a ranked comparison summary across multiple analyzed candidates."""
    return [row for row, _ in _sort_batch_candidates(candidates)]


def build_batch_json_report(
    candidates: list[dict[str, Any]],
    target_job_description: str | None = None,
) -> str:
    """Serialize a multi-resume comparison summary and per-candidate results to JSON."""
    cleaned_jd = (target_job_description or "").strip() or None
    ranked_pairs = _sort_batch_candidates(candidates)
    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "candidate_count": len(candidates),
        "target_job_description": cleaned_jd,
        "comparison_summary": [row for row, _ in ranked_pairs],
        "candidates": [
            {
                "document": {
                    "filename": c.get("filename", "resume.pdf"),
                    "page_count": int(c.get("page_count", 0)),
                    "word_count": int(c.get("word_count", 0)),
                },
                "resume_analysis": c.get("analysis_result"),
                "job_match": c.get("job_match_result"),
                "ats_analysis": c.get("ats_result"),
                "resume_improvements": c.get("improvement_result"),
            }
            for _, c in ranked_pairs
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_batch_markdown_report(
    candidates: list[dict[str, Any]],
    target_job_description: str | None = None,
) -> str:
    """Build a combined Markdown comparison report for 2 to 5 uploaded resumes."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# AI Resume Analyzer — Multi-Resume Comparison Report",
        "",
        f"- **Resumes Compared:** {len(candidates)}",
        f"- **Generated At:** {generated_at}",
        "",
    ]

    cleaned_jd = (target_job_description or "").strip()
    if cleaned_jd:
        preview_jd = cleaned_jd if len(cleaned_jd) <= 500 else cleaned_jd[:500] + "..."
        lines.extend(
            [
                "## Target Job Description",
                "",
                f"> {preview_jd.replace(chr(10), ' ')}",
                "",
            ]
        )

    if not candidates:
        lines.append("_No resumes available to report._")
        return "\n".join(lines)

    ranked_pairs = _sort_batch_candidates(candidates)
    lines.extend(
        [
            "## Candidate Comparison Summary",
            "",
            "| Rank | Resume | Candidate Name | Skill Match | Semantic Similarity | ATS Score | Completed Phases |",
            "|---:|---|---|---:|---:|---:|---|",
        ]
    )

    for row, _ in ranked_pairs:
        skill_str = (
            f"{row['required_skill_match_pct']:.1f}%"
            if row["required_skill_match_pct"] is not None
            else "N/A"
        )
        sim_str = (
            f"{row['semantic_similarity_pct']:.1f}%"
            if row["semantic_similarity_pct"] is not None
            else "N/A"
        )
        ats_str = (
            f"{row['ats_score']:.1f} / 100" if row["ats_score"] is not None else "N/A"
        )
        phases_str = ", ".join(row["completed_phases"]) or "None"
        lines.append(
            f"| {row['rank']} | {row['filename']} | {row['candidate_name']} | "
            f"{skill_str} | {sim_str} | {ats_str} | {phases_str} |"
        )

    lines.append("")

    for idx, (_, candidate) in enumerate(ranked_pairs, start=1):
        lines.extend(
            [
                "---",
                f"## Candidate {idx}: {candidate.get('filename', 'resume.pdf')}",
                "",
                f"- **Pages:** {int(candidate.get('page_count', 0))}",
                f"- **Extracted Words:** {int(candidate.get('word_count', 0))}",
                "",
            ]
        )
        if not any(
            [
                candidate.get("analysis_result"),
                candidate.get("job_match_result"),
                candidate.get("ats_result"),
                candidate.get("improvement_result"),
            ]
        ):
            lines.extend(["_No analysis phases have been run for this resume yet._", ""])
            continue

        _append_candidate_markdown_sections(
            lines,
            analysis_result=candidate.get("analysis_result"),
            job_match_result=candidate.get("job_match_result"),
            ats_result=candidate.get("ats_result"),
            improvement_result=candidate.get("improvement_result"),
            heading_prefix="###",
        )

    return "\n".join(lines)
