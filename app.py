"""Main Streamlit application for AI Resume Analyzer (Phases 1–5)."""

from datetime import datetime
import html
import re
from typing import Any

import streamlit as st

from utils.ats_analyzer import ATS_DISCLAIMER, ATSAnalysisError, run_ats_analysis
from utils.job_matcher import JobMatchError, match_resume_to_job
from utils.pdf_reader import (
    DEFAULT_MAX_FILE_SIZE_MB,
    PDFExtractionResult,
    PDFProcessingError,
    extract_text_from_pdf,
)
from utils.report_generator import (
    build_batch_json_report,
    build_batch_markdown_report,
    build_json_report,
    build_markdown_report,
)
from utils.resume_analyzer import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    ResumeAnalysisError,
    analyze_resume,
    check_ollama_status,
)
from utils.resume_improver import (
    ResumeImprovementError,
    generate_resume_improvements,
)
from utils.skill_extractor import (
    MIN_JOB_DESCRIPTION_CHARS,
    SkillExtractionError,
    extract_job_skills,
)

MAX_HISTORY_ENTRIES = 10
MAX_UPLOADED_RESUMES = 5

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_styles() -> None:
    """Apply a clean, high-contrast light dashboard theme with blue accents."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background-color: #F8FAFC;
            border-bottom: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            color: #1E293B;
        }
        .hero-banner {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border: 1px solid #BFDBFE;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            color: #0F172A;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #475569;
            font-size: 0.98rem;
            margin: 0 0 0.75rem 0;
        }
        .hero-pill {
            display: inline-block;
            background-color: #FFFFFF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.18rem 0.65rem;
            margin-right: 0.4rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
            color: #0F172A;
        }
        .card-title {
            color: #1E3A8A;
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.75rem 1rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF;
            border: 2px dashed #93C5FD;
            border-radius: 10px;
            color: #0F172A;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #1E293B;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button {
            background-color: #FFFFFF;
            color: #1E293B;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            font-weight: 500;
        }
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:hover {
            background-color: #EFF6FF;
            color: #1D4ED8;
            border-color: #2563EB;
        }
        .stButton > button[kind="primary"] {
            background-color: #2563EB;
            border-color: #2563EB;
            color: #FFFFFF;
            border-radius: 6px;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }
        [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid #E2E8F0;
        }
        [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            padding: 0.5rem 0.9rem;
            color: #475569;
            font-weight: 500;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #EFF6FF;
            color: #1D4ED8;
            border-color: #BFDBFE;
        }
        .skill-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .match-badge {
            display: inline-block;
            background-color: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .missing-badge {
            display: inline-block;
            background-color: #FEF2F2;
            color: #B91C1C;
            border: 1px solid #FECACA;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .soft-badge {
            display: inline-block;
            background-color: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_file_key(filename: str, file_size: int) -> str:
    """Create a stable session key for an uploaded PDF file."""
    return f"{filename}:{file_size}"


def _deduplicate_uploaded_files(
    uploaded_files: list[Any],
) -> tuple[list[Any], list[str]]:
    """Deduplicate uploaded files by (name, size) while preserving upload order."""
    seen: set[str] = set()
    unique_files: list[Any] = []
    duplicate_names: list[str] = []

    for uploaded_file in uploaded_files:
        key = _build_file_key(uploaded_file.name, uploaded_file.size)
        if key in seen:
            duplicate_names.append(uploaded_file.name)
            continue
        seen.add(key)
        unique_files.append(uploaded_file)

    return unique_files, duplicate_names


def _extract_single_resume(
    uploaded_file: Any,
) -> tuple[PDFExtractionResult | None, str | None]:
    """Validate and extract text from one PDF without failing other uploaded files."""
    try:
        extraction = extract_text_from_pdf(
            uploaded_file,
            filename=uploaded_file.name,
            max_size_mb=DEFAULT_MAX_FILE_SIZE_MB,
        )
        return extraction, None
    except PDFProcessingError as exc:
        return None, str(exc)
    except Exception:
        return None, "An unexpected error occurred while reading the uploaded PDF."


def _sync_uploaded_resumes(uploaded_files: list[Any]) -> list[str]:
    """Sync session state with the current list of uploaded PDF files (1 to 5)."""
    resumes: dict[str, dict[str, Any]] = st.session_state.setdefault("resumes", {})
    active_keys: list[str] = []

    for uploaded_file in uploaded_files:
        file_key = _build_file_key(uploaded_file.name, uploaded_file.size)
        active_keys.append(file_key)
        if file_key not in resumes:
            extraction, error_msg = _extract_single_resume(uploaded_file)
            resumes[file_key] = {
                "file_key": file_key,
                "filename": uploaded_file.name,
                "size": uploaded_file.size,
                "extraction": extraction,
                "extraction_error": error_msg,
                "analysis_result": None,
                "job_match_result": None,
                "job_match_jd": None,
                "ats_result": None,
                "ats_jd": None,
                "improvement_result": None,
                "improvement_jd": None,
            }

    for stale_key in [key for key in list(resumes) if key not in active_keys]:
        resumes.pop(stale_key, None)

    st.session_state["uploaded_file_keys"] = active_keys
    return active_keys


def _get_resume_record(file_key: str) -> dict[str, Any]:
    """Return the session-state record for a given uploaded resume key."""
    return st.session_state.get("resumes", {}).get(file_key, {})


def _get_valid_resume_keys(file_keys: list[str]) -> list[str]:
    """Return keys for uploaded resumes whose PDF text was extracted successfully."""
    return [
        key
        for key in file_keys
        if _get_resume_record(key).get("extraction") is not None
    ]


def _format_resume_label(file_key: str, all_keys: list[str]) -> str:
    """Format a readable label, disambiguating identical filenames with file size."""
    record = _get_resume_record(file_key)
    filename = record.get("filename", file_key)
    same_name_count = sum(
        1
        for key in all_keys
        if _get_resume_record(key).get("filename") == filename
    )
    if same_name_count > 1:
        size_kb = max(1, round(int(record.get("size", 0)) / 1024))
        return f"{filename} ({size_kb} KB)"
    return filename


def _record_session_history(file_key: str) -> None:
    """Save or update a resume's completed phases in session history."""
    record = _get_resume_record(file_key)
    extraction: PDFExtractionResult | None = record.get("extraction")
    if extraction is None:
        return

    history: list[dict[str, Any]] = st.session_state.setdefault("analysis_history", [])
    completed_phases: list[str] = []
    if record.get("analysis_result") is not None:
        completed_phases.append("Resume Analysis")
    if record.get("job_match_result") is not None:
        completed_phases.append("Job Match")
    if record.get("ats_result") is not None:
        completed_phases.append("ATS Check")
    if record.get("improvement_result") is not None:
        completed_phases.append("Improvements")

    if not completed_phases:
        return

    entry = {
        "file_key": file_key,
        "filename": record.get("filename", "resume.pdf"),
        "page_count": extraction.page_count,
        "word_count": extraction.word_count,
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "completed_phases": completed_phases,
        "analysis_result": record.get("analysis_result"),
        "job_match_result": record.get("job_match_result"),
        "job_match_jd": record.get("job_match_jd"),
        "ats_result": record.get("ats_result"),
        "ats_jd": record.get("ats_jd"),
        "improvement_result": record.get("improvement_result"),
        "improvement_jd": record.get("improvement_jd"),
    }

    filtered = [item for item in history if item.get("file_key") != file_key]
    filtered.insert(0, entry)
    st.session_state["analysis_history"] = filtered[:MAX_HISTORY_ENTRIES]


def _render_sidebar() -> bool:
    """Render local Ollama status, roadmap summary, and privacy note in the sidebar."""
    with st.sidebar:
        st.header("System Status")
        is_ready, status_message = check_ollama_status(
            base_url=DEFAULT_OLLAMA_URL,
            model=DEFAULT_OLLAMA_MODEL,
        )
        if is_ready:
            st.success(status_message)
        else:
            st.error(status_message)
            st.caption(
                "Start Ollama locally and ensure `llama3.1:latest` is pulled "
                "before running AI steps."
            )

        if st.button("Refresh Ollama Status", use_container_width=True):
            st.rerun()

        st.divider()
        st.subheader("Workflow Modules")
        st.markdown(
            "1. **Resume Analysis** — Extract info & strengths\n"
            "2. **Job Match** — Skill gaps & semantic similarity\n"
            "3. **ATS Check** — Sections, format & transparent score\n"
            "4. **Improvements** — Honest rewrites & summaries\n"
            "5. **Report & History** — Export `.md` / `.json`"
        )

        history_count = len(st.session_state.get("analysis_history", []))
        st.divider()
        st.caption(f"Session history entries: {history_count}")
        st.caption(
            f"Privacy: All processing stays local (`{DEFAULT_OLLAMA_URL}` + local "
            "Sentence Transformers). No paid APIs or resume logging."
        )
        st.caption(
            "Note: On CPU-only systems, local Llama 3.1 analysis typically takes 30–120 seconds."
        )

    return is_ready


def _render_skill_badges(skills: list[str], badge_class: str, empty_msg: str) -> None:
    """Render a list of skills as clean pill badges."""
    if not skills:
        st.info(empty_msg)
        return

    badges_html = "".join(
        f'<span class="{badge_class}">{html.escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(badges_html, unsafe_allow_html=True)


def _render_bullet_list(items: list[str], empty_msg: str) -> None:
    """Render a bulleted list or a clean placeholder message when empty."""
    if not items:
        st.caption(empty_msg)
        return
    for item in items:
        st.markdown(f"- {item}")


def _render_analysis_results(analysis: dict[str, Any]) -> None:
    """Display the structured Phase 1 resume analysis results."""
    st.subheader("AI Resume Analysis Results")

    summary_text = html.escape(analysis.get("candidate_summary", ""))
    st.markdown(
        f"""
        <div class="section-card">
            <div class="card-title">Candidate Summary</div>
            <div>{summary_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    info = analysis.get("candidate_info", {})
    st.markdown("### Extracted Candidate Information")

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.markdown(f"**Candidate Name:** {info.get('name', 'Not found')}")
        st.markdown("**Education**")
        _render_bullet_list(info.get("education", []), "No education details detected.")
        st.markdown("**Certifications**")
        _render_bullet_list(
            info.get("certifications", []), "No certifications detected."
        )

    with info_col2:
        st.markdown("**Work Experience**")
        _render_bullet_list(
            info.get("work_experience", []), "No work experience detected."
        )
        st.markdown("**Projects**")
        _render_bullet_list(info.get("projects", []), "No projects detected.")

    st.divider()
    st.markdown("### Identified Skills")
    skill_col1, skill_col2 = st.columns(2)
    with skill_col1:
        st.markdown("**Technical Skills**")
        _render_skill_badges(
            analysis.get("technical_skills", []),
            badge_class="skill-badge",
            empty_msg="No technical skills were explicitly detected.",
        )
    with skill_col2:
        st.markdown("**Soft Skills**")
        _render_skill_badges(
            analysis.get("soft_skills", []),
            badge_class="soft-badge",
            empty_msg="No soft skills were explicitly detected.",
        )

    st.divider()
    st.markdown("### Project Evaluations")
    evaluations = analysis.get("project_evaluations", [])
    if not evaluations:
        st.caption("No project descriptions were available to evaluate.")
    else:
        for item in evaluations:
            with st.container(border=True):
                st.markdown(f"**{item.get('project', 'Project')}**")
                st.write(item.get("evaluation", ""))

    st.divider()
    st.markdown("### Strengths & Improvement Suggestions")
    feedback_col1, feedback_col2 = st.columns(2)
    with feedback_col1:
        with st.container(border=True):
            st.markdown("**Resume Strengths**")
            _render_bullet_list(
                analysis.get("strengths", []), "No specific strengths listed."
            )
    with feedback_col2:
        with st.container(border=True):
            st.markdown("**Improvement Suggestions**")
            _render_bullet_list(
                analysis.get("improvement_suggestions", []),
                "No improvement suggestions generated.",
            )


def _render_job_match_results(match_result: dict[str, Any]) -> None:
    """Display Phase 2 skill matching, semantic similarity, and experience relevance."""
    st.subheader("Job Description Match Results")

    comparison = match_result.get("skill_comparison", {})
    semantic_sim = float(match_result.get("semantic_similarity", 0.0))
    skill_pct = float(comparison.get("skill_match_percentage", 0.0))
    matched_count = int(comparison.get("matched_skill_count", 0))
    required_count = int(comparison.get("required_skill_count", 0))
    missing_count = len(comparison.get("missing_skills", []))

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric(
        "Semantic Similarity",
        f"{semantic_sim:.1f}%",
        help="Cosine similarity between resume and job description via Sentence Transformers.",
    )
    kpi2.metric(
        "Required Skill Match",
        f"{skill_pct:.1f}%",
        help="Percentage of required job description skills matched on the resume.",
    )
    kpi3.metric("Skills Matched", f"{matched_count} / {required_count}")

    st.divider()
    st.markdown("### Skill Matching Visualization")
    vis_col1, vis_col2 = st.columns(2)
    with vis_col1:
        st.markdown(f"**Semantic Similarity ({semantic_sim:.1f}%)**")
        st.progress(min(max(int(round(semantic_sim)), 0), 100))
        st.markdown(f"**Required Skill Coverage ({skill_pct:.1f}%)**")
        st.progress(min(max(int(round(skill_pct)), 0), 100))
        st.caption(
            "Semantic similarity measures overall contextual alignment; "
            "Required Skill Coverage reflects explicit skill overlap."
        )

    with vis_col2:
        st.markdown("**Required Skills Breakdown**")
        st.bar_chart(
            [
                {"Category": "Matching Skills", "Skill Count": matched_count},
                {"Category": "Missing Skills", "Skill Count": missing_count},
            ],
            x="Category",
            y="Skill Count",
            color="#2563EB",
            height=200,
        )

    st.divider()
    st.markdown("### Skill Comparison")
    skills_col1, skills_col2 = st.columns(2)
    with skills_col1:
        st.markdown("**Matching Required Skills**")
        _render_skill_badges(
            comparison.get("matching_skills", []),
            badge_class="match-badge",
            empty_msg="No required skills from the job description were matched.",
        )
        semantic_matches = comparison.get("semantic_matches", [])
        if semantic_matches:
            st.caption(
                "Close semantic matches: "
                + ", ".join(
                    f"{m['required_skill']} ≈ {m['matched_resume_skill']} ({m['similarity']}%)"
                    for m in semantic_matches
                )
            )

    with skills_col2:
        st.markdown("**Missing Required Skills**")
        _render_skill_badges(
            comparison.get("missing_skills", []),
            badge_class="missing-badge",
            empty_msg="Great! All extracted required skills were found on the resume.",
        )

    preferred_matched = comparison.get("matched_preferred_skills", [])
    preferred_missing = comparison.get("missing_preferred_skills", [])
    if preferred_matched or preferred_missing:
        st.markdown("**Preferred / Nice-to-Have Skills**")
        pref_col1, pref_col2 = st.columns(2)
        with pref_col1:
            st.caption("Matched Preferred Skills")
            _render_skill_badges(
                preferred_matched,
                badge_class="skill-badge",
                empty_msg="None matched.",
            )
        with pref_col2:
            st.caption("Missing Preferred Skills")
            _render_skill_badges(
                preferred_missing,
                badge_class="soft-badge",
                empty_msg="All preferred skills matched.",
            )

    st.divider()
    st.markdown("### Experience Relevance & Recommendations")
    relevance_text = html.escape(match_result.get("experience_relevance", ""))
    st.markdown(
        f"""
        <div class="section-card">
            <div class="card-title">How Your Experience Aligns</div>
            <div>{relevance_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rec_col1, rec_col2 = st.columns(2)
    with rec_col1:
        with st.container(border=True):
            st.markdown("**Relevant Resume Highlights**")
            _render_bullet_list(
                match_result.get("relevant_highlights", []),
                "No specific highlights extracted.",
            )
    with rec_col2:
        with st.container(border=True):
            st.markdown("**Actionable Recommendations**")
            _render_bullet_list(
                match_result.get("recommendations", []),
                "No recommendations generated.",
            )


def _render_ats_results(ats_result: dict[str, Any]) -> None:
    """Display transparent Phase 3 ATS analysis results and score breakdown."""
    st.subheader("ATS Readiness & Structure Analysis")
    st.info(ats_result.get("disclaimer", ""))

    overall = float(ats_result.get("overall_score", 0.0))
    sections = ats_result.get("sections", {})
    structure = ats_result.get("structure", {})
    keywords = ats_result.get("keywords", {})

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Transparent ATS Score", f"{overall:.1f} / 100")
    kpi2.metric(
        "Sections Found",
        f"{sections.get('present_count', 0)} / {sections.get('total_sections', 0)}",
    )
    kpi3.metric(
        "Formatting Health",
        f"{structure.get('structure_score', 0.0):.1f} / {structure.get('structure_max', 25.0):.0f}",
    )
    if keywords.get("mode") == "job_targeted":
        kpi4.metric(
            "JD Keyword Match",
            f"{keywords.get('keyword_match_percentage', 0.0):.1f}%",
        )
    else:
        kpi4.metric(
            "Action Verbs Found",
            str(len(structure.get("action_verbs_found", []))),
        )

    st.divider()
    st.markdown("### How This Score Is Calculated")
    for item in ats_result.get("score_breakdown", []):
        earned = float(item.get("earned", 0.0))
        max_pts = float(item.get("max", 1.0))
        pct = min(max(int(round((earned / max_pts) * 100)) if max_pts > 0 else 0, 0), 100)
        with st.container(border=True):
            col_label, col_pts = st.columns([4, 1])
            col_label.markdown(f"**{item.get('criterion', '')}**")
            col_pts.markdown(f"**{earned:.1f} / {max_pts:.0f} pts**")
            st.progress(pct)
            st.caption(item.get("explanation", ""))

    st.divider()
    st.markdown("### Resume Sections Check")
    sec_col1, sec_col2 = st.columns(2)
    with sec_col1:
        st.markdown("**Detected Sections**")
        _render_skill_badges(
            sections.get("present_sections", []),
            badge_class="match-badge",
            empty_msg="No standard sections detected.",
        )
    with sec_col2:
        st.markdown("**Missing Sections**")
        _render_skill_badges(
            sections.get("missing_sections", []),
            badge_class="missing-badge",
            empty_msg="All essential resume sections were detected!",
        )

    st.divider()
    st.markdown("### Structure & Formatting Diagnostics")
    fmt_col1, fmt_col2 = st.columns(2)
    with fmt_col1:
        with st.container(border=True):
            st.markdown("**Structure Strengths**")
            _render_bullet_list(
                structure.get("structure_strengths", []),
                "No specific structure strengths recorded.",
            )
    with fmt_col2:
        with st.container(border=True):
            st.markdown("**Potential Formatting Issues**")
            issues = structure.get("formatting_issues", [])
            if not issues:
                st.success("No formatting or parseability warnings detected.")
            else:
                for issue in issues:
                    prefix = "Warning" if issue.get("severity") == "warning" else "Tip"
                    st.markdown(
                        f"- **{prefix}:** {issue.get('issue', '')} — "
                        f"{issue.get('suggestion', '')}"
                    )

    st.divider()
    st.markdown("### Keyword Analysis")
    if keywords.get("mode") == "job_targeted":
        kw_col1, kw_col2 = st.columns(2)
        with kw_col1:
            st.markdown("**Matched Job Description Keywords**")
            _render_skill_badges(
                keywords.get("matched_keywords", []),
                badge_class="match-badge",
                empty_msg="No job description keywords matched.",
            )
        with kw_col2:
            st.markdown("**Missing Job Description Keywords**")
            _render_skill_badges(
                keywords.get("missing_keywords", []),
                badge_class="missing-badge",
                empty_msg="All extracted job description keywords were found!",
            )
    else:
        st.caption(
            "No job description was provided, so keyword analysis reflects detected "
            "action verbs. Add a job description above for role-specific keyword matching."
        )
        st.markdown("**Detected Action Verbs**")
        _render_skill_badges(
            structure.get("action_verbs_found", []),
            badge_class="skill-badge",
            empty_msg="No common action verbs detected.",
        )


def _render_improvement_results(improvements: dict[str, Any]) -> None:
    """Display Phase 4 resume improvement suggestions cleanly."""
    st.subheader("Resume Improvement Suggestions")
    st.info(
        "Accuracy Guardrail: These drafts and recommendations are based strictly on "
        "your uploaded resume. Review and confirm all details before updating your CV."
    )

    st.markdown("### Improved Professional Summaries")
    summaries = improvements.get("professional_summaries", [])
    if not summaries:
        st.caption("No summary drafts generated.")
    else:
        for item in summaries:
            with st.container(border=True):
                st.markdown(f"**{item.get('style', 'Summary Option')}**")
                st.write(item.get("summary", ""))

    st.divider()
    st.markdown("### Bullet Point Rewrites (Before → After)")
    rewrites = improvements.get("bullet_rewrites", [])
    if not rewrites:
        st.caption("No bullet rewrites were generated.")
    else:
        for idx, item in enumerate(rewrites, start=1):
            with st.container(border=True):
                st.markdown(f"**Rewrite {idx}**")
                col_orig, col_imp = st.columns(2)
                with col_orig:
                    st.caption("Original")
                    st.write(item.get("original", ""))
                with col_imp:
                    st.caption("Improved")
                    st.success(item.get("improved", ""))
                st.caption(f"Why this helps: {item.get('reason', '')}")

    st.divider()
    st.markdown("### Suggested Technical Keywords")
    keywords = improvements.get("suggested_keywords", [])
    if not keywords:
        st.caption("No additional technical keywords suggested.")
    else:
        for item in keywords:
            with st.container(border=True):
                kw_col, loc_col = st.columns([2, 1])
                kw_col.markdown(f"**{item.get('keyword', '')}**")
                loc_col.caption(f"Section: {item.get('where_to_add', 'Skills')}")
                st.caption(item.get("note", ""))

    st.divider()
    st.markdown("### Actionable Improvement Recommendations")
    with st.container(border=True):
        _render_bullet_list(
            improvements.get("actionable_recommendations", []),
            "No additional recommendations generated.",
        )


def _build_analysis_comparison_rows(analyzed_keys: list[str]) -> list[dict[str, Any]]:
    """Build concise comparison rows for multiple analyzed resumes."""
    rows: list[dict[str, Any]] = []
    for key in analyzed_keys:
        record = _get_resume_record(key)
        analysis = record.get("analysis_result") or {}
        info = analysis.get("candidate_info", {})
        rows.append(
            {
                "Resume File": _format_resume_label(key, analyzed_keys),
                "Candidate Name": info.get("name", "Not found"),
                "Technical Skills": len(analysis.get("technical_skills", [])),
                "Soft Skills": len(analysis.get("soft_skills", [])),
                "Education": len(info.get("education", [])),
                "Work Experience": len(info.get("work_experience", [])),
                "Projects": len(info.get("projects", [])),
            }
        )
    return rows


def _run_batch_resume_analysis(
    target_keys: list[str],
) -> tuple[int, list[tuple[str, str]]]:
    """Sequentially analyze one or more resumes, saving each result as it finishes."""
    total = len(target_keys)
    progress_bar = st.progress(0, text="Preparing resume text for local AI...")
    success_count = 0
    errors: list[tuple[str, str]] = []

    with st.spinner("Analyzing resume(s) locally with Ollama (Llama 3.1)..."):
        for idx, key in enumerate(target_keys, start=1):
            record = _get_resume_record(key)
            filename = record.get("filename", key)
            extraction: PDFExtractionResult | None = record.get("extraction")
            if extraction is None:
                continue

            start_pct = int(((idx - 1) / total) * 100)
            progress_bar.progress(
                max(5, start_pct),
                text=f"Analyzing resume {idx} of {total}: {filename}...",
            )
            try:
                result = analyze_resume(extraction.text)
                record["analysis_result"] = result
                _record_session_history(key)
                success_count += 1
            except ResumeAnalysisError as exc:
                errors.append((filename, str(exc)))
            except Exception as exc:
                errors.append((filename, f"{type(exc).__name__}: {exc}"))

            done_pct = int((idx / total) * 100)
            progress_bar.progress(
                done_pct,
                text=f"Completed {idx} of {total}: {filename}",
            )

    if success_count == 0 and errors:
        progress_bar.empty()
    else:
        progress_bar.progress(100, text="Resume analysis complete.")
    return success_count, errors


def _render_resume_analysis_tab(
    valid_keys: list[str], active_key: str, ollama_ready: bool
) -> None:
    """Render Phase 1 resume analysis tab for single or multiple (1–5) resumes."""
    is_multi = len(valid_keys) > 1
    pending_keys = [
        key
        for key in valid_keys
        if _get_resume_record(key).get("analysis_result") is None
    ]
    analyzed_keys = [
        key
        for key in valid_keys
        if _get_resume_record(key).get("analysis_result") is not None
    ]

    target_keys: list[str] = []
    if not is_multi:
        analyze_clicked = st.button(
            "Analyze Resume",
            type="primary",
            disabled=not ollama_ready,
            key="btn_analyze_resume",
        )
        if analyze_clicked:
            target_keys = valid_keys
    else:
        st.caption(
            f"{len(valid_keys)} valid resumes loaded "
            f"({len(analyzed_keys)} analyzed, {len(pending_keys)} pending)."
        )
        btn_col1, btn_col2 = st.columns([2, 2])
        if pending_keys:
            if btn_col1.button(
                f"Analyze Pending Resumes ({len(pending_keys)})",
                type="primary",
                disabled=not ollama_ready,
                key="btn_analyze_pending_resumes",
                use_container_width=True,
            ):
                target_keys = pending_keys
            if analyzed_keys and btn_col2.button(
                f"Re-analyze All Resumes ({len(valid_keys)})",
                disabled=not ollama_ready,
                key="btn_reanalyze_all_resumes",
                use_container_width=True,
            ):
                target_keys = valid_keys
        else:
            if btn_col1.button(
                f"Re-analyze All Resumes ({len(valid_keys)})",
                type="primary",
                disabled=not ollama_ready,
                key="btn_reanalyze_all_resumes",
                use_container_width=True,
            ):
                target_keys = valid_keys

    if not ollama_ready:
        st.warning(
            "Local Ollama service or `llama3.1:latest` is unavailable. "
            "Check the sidebar status and refresh once Ollama is running."
        )

    if target_keys:
        success_count, errors = _run_batch_resume_analysis(target_keys)
        st.session_state["_analysis_batch_feedback"] = {
            "is_multi": is_multi,
            "total": len(target_keys),
            "success_count": success_count,
            "errors": errors,
        }
        st.rerun()

    feedback = st.session_state.pop("_analysis_batch_feedback", None)
    if isinstance(feedback, dict):
        if feedback.get("success_count", 0) > 0 and feedback.get("is_multi"):
            st.success(
                f"Completed AI analysis for {feedback['success_count']} "
                f"of {feedback['total']} resume(s)."
            )
        for failed_name, err_msg in feedback.get("errors", []):
            st.error(f"{failed_name}: {err_msg}")

    if not analyzed_keys:
        return

    st.divider()
    if is_multi and len(analyzed_keys) > 1:
        st.markdown("### Candidate Comparison Overview")
        st.dataframe(
            _build_analysis_comparison_rows(analyzed_keys),
            hide_index=True,
            use_container_width=True,
        )
        st.divider()

    if is_multi:
        default_inspect = active_key if active_key in analyzed_keys else analyzed_keys[0]
        if st.session_state.get("analysis_inspect_key") not in analyzed_keys:
            st.session_state["analysis_inspect_key"] = default_inspect
        inspect_key = st.selectbox(
            "Select Candidate to Inspect Detailed Analysis",
            options=analyzed_keys,
            format_func=lambda key: _format_resume_label(key, analyzed_keys),
            key="analysis_inspect_key",
        )
    else:
        inspect_key = analyzed_keys[0]

    selected_analysis = _get_resume_record(inspect_key).get("analysis_result")
    if selected_analysis is not None:
        _render_analysis_results(selected_analysis)


def _render_active_resume_banner(
    valid_keys: list[str], active_key: str, phase_note: str
) -> None:
    """Show which resume is active when multiple resumes are loaded."""
    if len(valid_keys) <= 1:
        return
    active_label = _format_resume_label(active_key, valid_keys)
    st.info(
        f"Active resume: **{active_label}** (switch above under *Uploaded Resumes*). "
        f"{phase_note}"
    )


def _get_or_extract_jd_skills(cleaned_jd: str) -> dict[str, list[str]]:
    """Return cached job-description skills or extract them once via Ollama."""
    cache: dict[str, dict[str, list[str]]] = st.session_state.setdefault(
        "jd_skills_cache", {}
    )
    if cleaned_jd in cache:
        return cache[cleaned_jd]

    extracted = extract_job_skills(cleaned_jd)
    if len(cache) >= 5:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key, None)
    cache[cleaned_jd] = extracted
    return extracted


def _is_job_match_current(record: dict[str, Any], cleaned_jd: str) -> bool:
    """Check whether a resume already has job-match results for the current JD."""
    if record.get("job_match_result") is None:
        return False
    if not cleaned_jd:
        return True
    recorded_jd = record.get("job_match_jd")
    if recorded_jd is None:
        return cleaned_jd == st.session_state.get("shared_job_description", "").strip()
    return recorded_jd == cleaned_jd


def _get_cached_resume_skills(record: dict[str, Any]) -> list[str] | None:
    """Reuse previously extracted resume skills from Phase 1 or prior Phase 2 runs."""
    existing_analysis = record.get("analysis_result")
    if existing_analysis is not None:
        combined = (existing_analysis.get("technical_skills") or []) + (
            existing_analysis.get("soft_skills") or []
        )
        if combined:
            return combined

    existing_match = record.get("job_match_result")
    if existing_match is not None and existing_match.get("resume_skills"):
        return list(existing_match["resume_skills"])

    return None


def _run_batch_job_matching(
    target_keys: list[str], job_description: str
) -> tuple[int, list[tuple[str, str]]]:
    """Match 1 to 5 resumes against one JD sequentially, caching JD skills once."""
    cleaned_jd = job_description.strip()
    total = len(target_keys)
    progress_bar = st.progress(0, text="Extracting required skills from job description...")

    try:
        with st.spinner("Extracting job description skills once with Llama 3.1..."):
            jd_skills = _get_or_extract_jd_skills(cleaned_jd)
    except SkillExtractionError as exc:
        progress_bar.empty()
        return 0, [("Job Description", str(exc))]
    except Exception as exc:
        progress_bar.empty()
        return 0, [("Job Description", f"{type(exc).__name__}: {exc}")]

    success_count = 0
    errors: list[tuple[str, str]] = []

    with st.spinner(
        "Matching resume(s) against job description (Llama 3.1 + Sentence Transformers)..."
    ):
        for idx, key in enumerate(target_keys, start=1):
            record = _get_resume_record(key)
            filename = record.get("filename", key)
            extraction: PDFExtractionResult | None = record.get("extraction")
            if extraction is None:
                continue

            cached_skills = _get_cached_resume_skills(record)

            def _update_progress(
                pct: int,
                msg: str,
                resume_idx: int = idx,
                resume_name: str = filename,
            ) -> None:
                overall = int((((resume_idx - 1) + (pct / 100.0)) / total) * 100)
                prefix = f"[{resume_idx}/{total}] {resume_name}: " if total > 1 else ""
                progress_bar.progress(
                    min(99, max(5, overall)),
                    text=f"{prefix}{msg}",
                )

            _update_progress(10, "Starting job match...")
            try:
                match_result = match_resume_to_job(
                    resume_text=extraction.text,
                    job_description=cleaned_jd,
                    cached_resume_skills=cached_skills,
                    cached_jd_skills=jd_skills,
                    progress_callback=_update_progress,
                )
                record["job_match_result"] = match_result
                record["job_match_jd"] = cleaned_jd
                _record_session_history(key)
                success_count += 1
            except JobMatchError as exc:
                errors.append((filename, str(exc)))
            except Exception as exc:
                errors.append((filename, f"{type(exc).__name__}: {exc}"))

            done_pct = int((idx / total) * 100)
            progress_bar.progress(
                done_pct,
                text=f"Completed {idx} of {total}: {filename}",
            )

    if success_count == 0 and errors:
        progress_bar.empty()
    else:
        progress_bar.progress(100, text="Job matching complete.")
    return success_count, errors


def _build_job_match_ranking_rows(
    matched_keys: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Rank matched candidates by required skill coverage and semantic similarity."""
    scored: list[tuple[tuple[float, float, int, str], str]] = []
    for key in matched_keys:
        record = _get_resume_record(key)
        match_res = record.get("job_match_result") or {}
        comp = match_res.get("skill_comparison", {})
        skill_pct = float(comp.get("skill_match_percentage", 0.0))
        sim_pct = float(match_res.get("semantic_similarity", 0.0))
        matched_cnt = int(comp.get("matched_skill_count", 0))
        label = _format_resume_label(key, matched_keys)
        scored.append(((-skill_pct, -sim_pct, -matched_cnt, label.casefold()), key))

    scored.sort(key=lambda item: item[0])
    ranked_keys = [key for _, key in scored]

    rows: list[dict[str, Any]] = []
    for rank, key in enumerate(ranked_keys, start=1):
        record = _get_resume_record(key)
        match_res = record.get("job_match_result") or {}
        comp = match_res.get("skill_comparison", {})
        analysis = record.get("analysis_result") or {}
        candidate_name = (
            analysis.get("candidate_info", {}).get("name") or "—"
            if analysis
            else "—"
        )
        missing_skills = comp.get("missing_skills", [])
        top_missing = ", ".join(missing_skills[:3]) if missing_skills else "None"
        if len(missing_skills) > 3:
            top_missing += f" (+{len(missing_skills) - 3} more)"

        rows.append(
            {
                "Rank": rank,
                "Resume File": _format_resume_label(key, ranked_keys),
                "Candidate Name": candidate_name,
                "Required Skill Match (%)": float(
                    comp.get("skill_match_percentage", 0.0)
                ),
                "Semantic Similarity (%)": float(
                    match_res.get("semantic_similarity", 0.0)
                ),
                "Skills Matched": (
                    f"{comp.get('matched_skill_count', 0)} / "
                    f"{comp.get('required_skill_count', 0)}"
                ),
                "Missing Count": len(missing_skills),
                "Top Missing Skills": top_missing,
            }
        )
    return ranked_keys, rows


def _render_job_matching_tab(
    valid_keys: list[str], active_key: str, ollama_ready: bool
) -> None:
    """Render Phase 2 job description matching tab for 1 to 5 resumes."""
    is_multi = len(valid_keys) > 1
    job_description = st.text_area(
        "Paste Target Job Description",
        value=st.session_state.get("shared_job_description", ""),
        height=190,
        placeholder=(
            "Paste the job responsibilities, required skills, and qualifications here..."
        ),
        help=f"Provide at least {MIN_JOB_DESCRIPTION_CHARS} characters for accurate matching.",
        key="job_match_jd_input",
    )
    cleaned_jd = job_description.strip()

    pending_keys = [
        key
        for key in valid_keys
        if not _is_job_match_current(_get_resume_record(key), cleaned_jd)
    ]
    matched_keys = [
        key
        for key in valid_keys
        if _is_job_match_current(_get_resume_record(key), cleaned_jd)
    ]

    target_keys: list[str] = []
    if not is_multi:
        match_clicked = st.button(
            "Match Resume to Job",
            type="primary",
            disabled=not ollama_ready,
            key="btn_match_job",
        )
        if match_clicked:
            target_keys = valid_keys
    else:
        st.caption(
            f"{len(valid_keys)} valid resumes loaded "
            f"({len(matched_keys)} matched for current JD, {len(pending_keys)} pending)."
        )
        btn_col1, btn_col2 = st.columns([2, 2])
        if pending_keys:
            if btn_col1.button(
                f"Match Pending Resumes ({len(pending_keys)})",
                type="primary",
                disabled=not ollama_ready,
                key="btn_match_pending_jobs",
                use_container_width=True,
            ):
                target_keys = pending_keys
            if matched_keys and btn_col2.button(
                f"Re-match All Resumes ({len(valid_keys)})",
                disabled=not ollama_ready,
                key="btn_rematch_all_jobs",
                use_container_width=True,
            ):
                target_keys = valid_keys
        else:
            if btn_col1.button(
                f"Re-match All Resumes ({len(valid_keys)})",
                type="primary",
                disabled=not ollama_ready,
                key="btn_rematch_all_jobs",
                use_container_width=True,
            ):
                target_keys = valid_keys

    if not ollama_ready:
        st.warning(
            "Local Ollama service or `llama3.1:latest` is unavailable. "
            "Check the sidebar status and refresh once Ollama is running."
        )

    if target_keys:
        if len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
            st.error(
                f"Please enter a job description with at least "
                f"{MIN_JOB_DESCRIPTION_CHARS} characters."
            )
            return

        st.session_state["shared_job_description"] = job_description
        success_count, errors = _run_batch_job_matching(target_keys, job_description)
        st.session_state["_job_match_batch_feedback"] = {
            "is_multi": is_multi,
            "total": len(target_keys),
            "success_count": success_count,
            "errors": errors,
        }
        st.rerun()

    feedback = st.session_state.pop("_job_match_batch_feedback", None)
    if isinstance(feedback, dict):
        if feedback.get("success_count", 0) > 0 and feedback.get("is_multi"):
            st.success(
                f"Completed job matching for {feedback['success_count']} "
                f"of {feedback['total']} resume(s)."
            )
        for failed_name, err_msg in feedback.get("errors", []):
            st.error(f"{failed_name}: {err_msg}")

    if not matched_keys:
        any_matched = [
            key
            for key in valid_keys
            if _get_resume_record(key).get("job_match_result") is not None
        ]
        if not any_matched:
            return
        if cleaned_jd:
            st.info(
                "Showing previous job match results. Click above to run matching "
                "for the updated job description."
            )
        matched_keys = any_matched

    st.divider()
    if is_multi and len(matched_keys) > 1:
        st.markdown("### Candidate Ranking Leaderboard")
        ranked_keys, ranking_rows = _build_job_match_ranking_rows(matched_keys)
        top_row = ranking_rows[0]
        st.success(
            f"Top Ranked Match: **{top_row['Resume File']}** — "
            f"{top_row['Required Skill Match (%)']:.1f}% required skill coverage | "
            f"{top_row['Semantic Similarity (%)']:.1f}% semantic similarity"
        )
        st.dataframe(ranking_rows, hide_index=True, use_container_width=True)

        chart_rows = [
            {
                "Candidate": row["Resume File"],
                "Required Skill Match (%)": row["Required Skill Match (%)"],
                "Semantic Similarity (%)": row["Semantic Similarity (%)"],
            }
            for row in ranking_rows
        ]
        st.markdown("**Candidate Score Comparison**")
        st.bar_chart(
            chart_rows,
            x="Candidate",
            y=["Required Skill Match (%)", "Semantic Similarity (%)"],
            height=260,
        )
        st.divider()
    else:
        ranked_keys = matched_keys

    if is_multi:
        default_inspect = active_key if active_key in ranked_keys else ranked_keys[0]
        if st.session_state.get("job_match_inspect_key") not in ranked_keys:
            st.session_state["job_match_inspect_key"] = default_inspect
        inspect_key = st.selectbox(
            "Select Candidate to Inspect Detailed Job Match",
            options=ranked_keys,
            format_func=lambda key: _format_resume_label(key, ranked_keys),
            key="job_match_inspect_key",
        )
    else:
        inspect_key = ranked_keys[0]

    selected_match = _get_resume_record(inspect_key).get("job_match_result")
    if selected_match is not None:
        _render_job_match_results(selected_match)


def _is_ats_current(record: dict[str, Any], cleaned_jd: str) -> bool:
    """Check whether a resume has ATS results matching the current JD/general mode."""
    ats_res = record.get("ats_result")
    if ats_res is None:
        return False
    recorded_jd = record.get("ats_jd")
    if recorded_jd is None:
        if not cleaned_jd:
            return ats_res.get("mode") == "general"
        return (
            ats_res.get("mode") == "job_targeted"
            and cleaned_jd == st.session_state.get("shared_job_description", "").strip()
        )
    return recorded_jd == cleaned_jd


def _run_batch_ats_analysis(
    target_keys: list[str], ats_jd: str
) -> tuple[int, list[tuple[str, str]]]:
    """Run transparent ATS checks sequentially for 1 to 5 resumes with shared caching."""
    cleaned_jd = ats_jd.strip()
    has_jd = bool(cleaned_jd)
    total = len(target_keys)
    progress_bar = st.progress(0, text="Checking resume sections and structure...")

    cached_jd_skills: dict[str, list[str]] | None = None
    if has_jd:
        # Reuse existing JD skills from session cache or prior Job Match runs before calling Ollama
        cache = st.session_state.setdefault("jd_skills_cache", {})
        if cleaned_jd in cache:
            cached_jd_skills = cache[cleaned_jd]
        else:
            for key in st.session_state.get("uploaded_file_keys", []):
                rec = _get_resume_record(key)
                jm = rec.get("job_match_result")
                if _is_job_match_current(rec, cleaned_jd) and jm and jm.get("jd_skills"):
                    cached_jd_skills = jm["jd_skills"]
                    cache[cleaned_jd] = cached_jd_skills
                    break

        if cached_jd_skills is None:
            try:
                with st.spinner("Extracting job description keywords once with Llama 3.1..."):
                    cached_jd_skills = _get_or_extract_jd_skills(cleaned_jd)
            except SkillExtractionError as exc:
                progress_bar.empty()
                return 0, [("Job Description", str(exc))]
            except Exception as exc:
                progress_bar.empty()
                return 0, [("Job Description", f"{type(exc).__name__}: {exc}")]

    success_count = 0
    errors: list[tuple[str, str]] = []

    with st.spinner("Running transparent ATS analysis..."):
        for idx, key in enumerate(target_keys, start=1):
            record = _get_resume_record(key)
            filename = record.get("filename", key)
            extraction: PDFExtractionResult | None = record.get("extraction")
            if extraction is None:
                continue

            start_pct = int(((idx - 1) / total) * 100)
            progress_bar.progress(
                max(10, start_pct),
                text=f"Running ATS check {idx} of {total}: {filename}...",
            )

            cached_skills = _get_cached_resume_skills(record)
            jm = record.get("job_match_result")
            cached_sim: float | None = None
            if has_jd and _is_job_match_current(record, cleaned_jd) and jm is not None:
                cached_sim = jm.get("semantic_similarity")

            try:
                ats_result = run_ats_analysis(
                    resume_text=extraction.text,
                    page_count=extraction.page_count,
                    job_description=cleaned_jd if has_jd else None,
                    cached_resume_skills=cached_skills or None,
                    cached_jd_skills=cached_jd_skills,
                    cached_semantic_similarity=cached_sim,
                )
                record["ats_result"] = ats_result
                record["ats_jd"] = cleaned_jd
                _record_session_history(key)
                success_count += 1
            except ATSAnalysisError as exc:
                errors.append((filename, str(exc)))
            except Exception as exc:
                errors.append((filename, f"{type(exc).__name__}: {exc}"))

            done_pct = int((idx / total) * 100)
            progress_bar.progress(
                done_pct,
                text=f"Completed ATS check {idx} of {total}: {filename}",
            )

    if success_count == 0 and errors:
        progress_bar.empty()
    else:
        progress_bar.progress(100, text="ATS analysis complete.")
    return success_count, errors


def _build_ats_comparison_rows(
    checked_keys: list[str],
) -> tuple[list[str], list[dict[str, Any]], bool]:
    """Rank resumes by transparent ATS score and build comparison rows."""
    scored: list[tuple[tuple[float, float, int, str], str]] = []
    for key in checked_keys:
        record = _get_resume_record(key)
        ats_res = record.get("ats_result") or {}
        overall = float(ats_res.get("overall_score", 0.0))
        struct_score = float(ats_res.get("structure", {}).get("structure_score", 0.0))
        present_cnt = int(ats_res.get("sections", {}).get("present_count", 0))
        label = _format_resume_label(key, checked_keys)
        scored.append(((-overall, -struct_score, -present_cnt, label.casefold()), key))

    scored.sort(key=lambda item: item[0])
    ranked_keys = [key for _, key in scored]

    rows: list[dict[str, Any]] = []
    all_job_targeted = True
    for rank, key in enumerate(ranked_keys, start=1):
        record = _get_resume_record(key)
        ats_res = record.get("ats_result") or {}
        sections = ats_res.get("sections", {})
        structure = ats_res.get("structure", {})
        keywords = ats_res.get("keywords", {})
        mode = ats_res.get("mode", "general")
        if mode != "job_targeted":
            all_job_targeted = False

        kw_pct = keywords.get("keyword_match_percentage")
        warnings_count = sum(
            1
            for issue in structure.get("formatting_issues", [])
            if issue.get("severity") == "warning"
        )
        missing_sections = sections.get("missing_sections", [])
        rows.append(
            {
                "Rank": rank,
                "Resume File": _format_resume_label(key, ranked_keys),
                "Mode": "Job-Targeted" if mode == "job_targeted" else "General",
                "ATS Score (/100)": float(ats_res.get("overall_score", 0.0)),
                "Sections Found": (
                    f"{sections.get('present_count', 0)} / "
                    f"{sections.get('total_sections', 0)}"
                ),
                "Formatting (/25)": float(structure.get("structure_score", 0.0)),
                "JD Keyword Match (%)": (
                    round(float(kw_pct), 1) if kw_pct is not None else None
                ),
                "Warnings": warnings_count,
                "Missing Sections": (
                    ", ".join(missing_sections) if missing_sections else "None"
                ),
            }
        )
    return ranked_keys, rows, all_job_targeted


def _render_ats_analysis_tab(
    valid_keys: list[str], active_key: str, ollama_ready: bool
) -> None:
    """Render Phase 3 transparent ATS analysis tab for 1 to 5 resumes."""
    is_multi = len(valid_keys) > 1
    default_jd = st.session_state.get("shared_job_description", "")
    ats_jd = st.text_area(
        "Target Job Description (Optional for Role-Specific Keyword Scoring)",
        value=default_jd,
        height=160,
        placeholder=(
            "Paste a job description to include JD keyword matching and semantic alignment "
            "in the ATS score, or leave blank for a general ATS structure check..."
        ),
        key="ats_job_description_input",
    )

    cleaned_jd = ats_jd.strip()
    has_jd = bool(cleaned_jd)

    pending_keys = [
        key
        for key in valid_keys
        if not _is_ats_current(_get_resume_record(key), cleaned_jd)
    ]
    checked_keys = [
        key
        for key in valid_keys
        if _is_ats_current(_get_resume_record(key), cleaned_jd)
    ]

    # Determine whether running pending/all resumes actually requires Ollama
    jd_skills_cached = cleaned_jd in st.session_state.get("jd_skills_cache", {}) or any(
        _is_job_match_current(_get_resume_record(k), cleaned_jd)
        and bool((_get_resume_record(k).get("job_match_result") or {}).get("jd_skills"))
        for k in valid_keys
    )
    keys_for_need_check = pending_keys if (is_multi and pending_keys) else valid_keys
    all_resume_skills_cached = all(
        _get_cached_resume_skills(_get_resume_record(k)) is not None
        for k in keys_for_need_check
    )
    needs_ollama = has_jd and not (jd_skills_cached and all_resume_skills_cached)

    target_keys: list[str] = []
    if not is_multi:
        run_clicked = st.button(
            "Run ATS Analysis",
            type="primary",
            disabled=needs_ollama and not ollama_ready,
            key="btn_run_ats",
        )
        if run_clicked:
            target_keys = valid_keys
    else:
        mode_label = "job-targeted" if has_jd else "general"
        st.caption(
            f"{len(valid_keys)} valid resumes loaded "
            f"({len(checked_keys)} checked for {mode_label} ATS, "
            f"{len(pending_keys)} pending)."
        )
        btn_col1, btn_col2 = st.columns([2, 2])
        if pending_keys:
            if btn_col1.button(
                f"Run ATS on Pending ({len(pending_keys)})",
                type="primary",
                disabled=needs_ollama and not ollama_ready,
                key="btn_run_pending_ats",
                use_container_width=True,
            ):
                target_keys = pending_keys
            if checked_keys and btn_col2.button(
                f"Re-run ATS on All ({len(valid_keys)})",
                disabled=needs_ollama and not ollama_ready,
                key="btn_rerun_all_ats",
                use_container_width=True,
            ):
                target_keys = valid_keys
        else:
            if btn_col1.button(
                f"Re-run ATS on All ({len(valid_keys)})",
                type="primary",
                disabled=needs_ollama and not ollama_ready,
                key="btn_rerun_all_ats",
                use_container_width=True,
            ):
                target_keys = valid_keys

    if needs_ollama and not ollama_ready:
        st.warning(
            "Local Ollama is unavailable for extracting job description keywords. "
            "Clear the job description box for a general ATS check, or start Ollama."
        )

    if target_keys:
        if has_jd and len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
            st.error(
                f"Job description is too short (minimum {MIN_JOB_DESCRIPTION_CHARS} characters), "
                "or leave it blank for a general ATS check."
            )
            return

        if has_jd:
            st.session_state["shared_job_description"] = ats_jd
        success_count, errors = _run_batch_ats_analysis(target_keys, ats_jd)
        st.session_state["_ats_batch_feedback"] = {
            "is_multi": is_multi,
            "total": len(target_keys),
            "success_count": success_count,
            "errors": errors,
        }
        st.rerun()

    feedback = st.session_state.pop("_ats_batch_feedback", None)
    if isinstance(feedback, dict):
        if feedback.get("success_count", 0) > 0 and feedback.get("is_multi"):
            st.success(
                f"Completed ATS check for {feedback['success_count']} "
                f"of {feedback['total']} resume(s)."
            )
        for failed_name, err_msg in feedback.get("errors", []):
            st.error(f"{failed_name}: {err_msg}")

    if not checked_keys:
        any_checked = [
            key
            for key in valid_keys
            if _get_resume_record(key).get("ats_result") is not None
        ]
        if not any_checked:
            return
        st.info(
            "Showing previous ATS check results. Click above to run ATS analysis "
            "for the current settings."
        )
        checked_keys = any_checked

    st.divider()
    if is_multi and len(checked_keys) > 1:
        st.markdown("### Multi-Resume ATS Comparison")
        st.info(ATS_DISCLAIMER)
        ranked_keys, ats_rows, all_job_targeted = _build_ats_comparison_rows(
            checked_keys
        )
        top_row = ats_rows[0]
        st.success(
            f"Highest Transparent ATS Score: **{top_row['Resume File']}** — "
            f"{top_row['ATS Score (/100)']:.1f} / 100 "
            f"({top_row['Sections Found']} sections, "
            f"{top_row['Formatting (/25)']:.1f}/25 formatting)"
        )

        display_rows = []
        for row in ats_rows:
            display_row = dict(row)
            if not all_job_targeted:
                val = display_row["JD Keyword Match (%)"]
                display_row["JD Keyword Match (%)"] = (
                    f"{val:.1f}%" if val is not None else "N/A"
                )
            display_rows.append(display_row)

        st.dataframe(display_rows, hide_index=True, use_container_width=True)

        if all_job_targeted:
            chart_rows = [
                {
                    "Candidate": row["Resume File"],
                    "ATS Score (/100)": row["ATS Score (/100)"],
                    "JD Keyword Match (%)": row["JD Keyword Match (%)"] or 0.0,
                }
                for row in ats_rows
            ]
            chart_y: str | list[str] = ["ATS Score (/100)", "JD Keyword Match (%)"]
        else:
            chart_rows = [
                {
                    "Candidate": row["Resume File"],
                    "ATS Score (/100)": row["ATS Score (/100)"],
                }
                for row in ats_rows
            ]
            chart_y = "ATS Score (/100)"

        st.markdown("**ATS Score Comparison**")
        st.bar_chart(chart_rows, x="Candidate", y=chart_y, height=250)
        st.divider()
    else:
        ranked_keys = checked_keys

    if is_multi:
        default_inspect = active_key if active_key in ranked_keys else ranked_keys[0]
        if st.session_state.get("ats_inspect_key") not in ranked_keys:
            st.session_state["ats_inspect_key"] = default_inspect
        inspect_key = st.selectbox(
            "Select Candidate to Inspect Detailed ATS Breakdown",
            options=ranked_keys,
            format_func=lambda key: _format_resume_label(key, ranked_keys),
            key="ats_inspect_key",
        )
    else:
        inspect_key = ranked_keys[0]

    selected_ats = _get_resume_record(inspect_key).get("ats_result")
    if selected_ats is not None:
        _render_ats_results(selected_ats)


def _is_improvement_current(record: dict[str, Any], cleaned_jd: str) -> bool:
    """Check whether resume improvements match the current optional JD."""
    if record.get("improvement_result") is None:
        return False
    recorded_jd = record.get("improvement_jd")
    if recorded_jd is None:
        if not cleaned_jd:
            return True
        return cleaned_jd == st.session_state.get("shared_job_description", "").strip()
    return recorded_jd == cleaned_jd


def _get_missing_keywords_for_improvement(
    record: dict[str, Any], cleaned_jd: str
) -> list[str] | None:
    """Collect candidate-specific missing keywords from ATS or Job Match results."""
    ats_res = record.get("ats_result")
    if ats_res is not None and (not cleaned_jd or _is_ats_current(record, cleaned_jd)):
        ats_missing = ats_res.get("keywords", {}).get("missing_keywords") or []
        if ats_missing:
            return list(ats_missing)

    jm_res = record.get("job_match_result")
    if jm_res is not None and (
        not cleaned_jd or _is_job_match_current(record, cleaned_jd)
    ):
        jm_missing = (
            jm_res.get("skill_comparison", {}).get("missing_skills") or []
        )
        if jm_missing:
            return list(jm_missing)

    return None


def _run_batch_improvements(
    target_keys: list[str],
    improve_jd: str,
    custom_bullets_by_key: dict[str, str] | None = None,
) -> tuple[int, list[tuple[str, str]]]:
    """Generate truthful resume improvements sequentially for 1 to 5 resumes."""
    cleaned_jd = improve_jd.strip()
    total = len(target_keys)
    progress_bar = st.progress(0, text="Reviewing resume content...")
    success_count = 0
    errors: list[tuple[str, str]] = []

    with st.spinner("Generating truthful resume improvements locally with Llama 3.1..."):
        for idx, key in enumerate(target_keys, start=1):
            record = _get_resume_record(key)
            filename = record.get("filename", key)
            extraction: PDFExtractionResult | None = record.get("extraction")
            if extraction is None:
                continue

            start_pct = int(((idx - 1) / total) * 100)
            progress_bar.progress(
                max(10, start_pct),
                text=f"Drafting improvements {idx} of {total}: {filename}...",
            )

            missing_kw = _get_missing_keywords_for_improvement(record, cleaned_jd)
            bullets_raw = (custom_bullets_by_key or {}).get(key, "").strip()

            try:
                improvements = generate_resume_improvements(
                    resume_text=extraction.text,
                    job_description=cleaned_jd or None,
                    custom_bullets=bullets_raw or None,
                    missing_keywords=missing_kw,
                )
                record["improvement_result"] = improvements
                record["improvement_jd"] = cleaned_jd
                _record_session_history(key)
                success_count += 1
            except ResumeImprovementError as exc:
                errors.append((filename, str(exc)))
            except Exception as exc:
                errors.append((filename, f"{type(exc).__name__}: {exc}"))

            done_pct = int((idx / total) * 100)
            progress_bar.progress(
                done_pct,
                text=f"Completed improvements {idx} of {total}: {filename}",
            )

    if success_count == 0 and errors:
        progress_bar.empty()
    else:
        progress_bar.progress(100, text="Improvements ready.")
    return success_count, errors


def _build_improvement_overview_rows(
    improved_keys: list[str],
) -> list[dict[str, Any]]:
    """Build concise comparison rows for resumes with generated improvements."""
    rows: list[dict[str, Any]] = []
    for key in improved_keys:
        record = _get_resume_record(key)
        imp = record.get("improvement_result") or {}
        rows.append(
            {
                "Resume File": _format_resume_label(key, improved_keys),
                "Summary Drafts": len(imp.get("professional_summaries", [])),
                "Bullet Rewrites": len(imp.get("bullet_rewrites", [])),
                "Suggested Keywords": len(imp.get("suggested_keywords", [])),
                "Recommendations": len(imp.get("actionable_recommendations", [])),
            }
        )
    return rows


def _render_improvement_tab(
    valid_keys: list[str], active_key: str, ollama_ready: bool
) -> None:
    """Render Phase 4 Resume Improvement Assistant tab for 1 to 5 resumes."""
    is_multi = len(valid_keys) > 1
    if is_multi:
        if st.session_state.get("improve_target_key") not in valid_keys:
            st.session_state["improve_target_key"] = active_key
        selected_key = st.selectbox(
            "Select Candidate Resume to Improve",
            options=valid_keys,
            format_func=lambda key: _format_resume_label(key, valid_keys),
            key="improve_target_key",
        )
    else:
        selected_key = valid_keys[0]

    default_jd = st.session_state.get("shared_job_description", "")
    improve_jd = st.text_area(
        "Target Job Description (Optional)",
        value=default_jd,
        height=140,
        placeholder=(
            "Optional: paste a job description to tailor summary drafts and keyword "
            "suggestions, or leave blank for general resume improvements..."
        ),
        key="improve_job_description_input",
    )
    cleaned_jd = improve_jd.strip()

    custom_bullets = st.text_area(
        "Specific Bullet Points to Rewrite (Optional — applies to selected resume)",
        height=110,
        placeholder=(
            "Optional: paste specific resume bullets you want rewritten (one per line), "
            "or leave blank to automatically pick weak bullets from the resume..."
        ),
        key=f"improve_custom_bullets_input_{selected_key}",
    )

    pending_keys = [
        key
        for key in valid_keys
        if not _is_improvement_current(_get_resume_record(key), cleaned_jd)
    ]
    improved_keys = [
        key
        for key in valid_keys
        if _is_improvement_current(_get_resume_record(key), cleaned_jd)
    ]

    target_keys: list[str] = []
    bullets_map: dict[str, str] = {}

    if not is_multi:
        improve_clicked = st.button(
            "Generate Resume Improvements",
            type="primary",
            disabled=not ollama_ready,
            key="btn_generate_improvements",
        )
        if improve_clicked:
            target_keys = [selected_key]
            bullets_map = {selected_key: custom_bullets}
    else:
        st.caption(
            f"{len(valid_keys)} valid resumes loaded "
            f"({len(improved_keys)} improved, {len(pending_keys)} pending). "
            "Batch generation automatically picks weak bullets per candidate."
        )
        btn_col1, btn_col2 = st.columns([2, 2])
        if btn_col1.button(
            f"Improve Selected ({_format_resume_label(selected_key, valid_keys)})",
            type="primary",
            disabled=not ollama_ready,
            key="btn_improve_selected",
            use_container_width=True,
        ):
            target_keys = [selected_key]
            bullets_map = {selected_key: custom_bullets}

        batch_label = (
            f"Improve Pending Resumes ({len(pending_keys)})"
            if pending_keys
            else f"Re-generate All ({len(valid_keys)})"
        )
        batch_candidates = pending_keys if pending_keys else valid_keys
        if btn_col2.button(
            batch_label,
            disabled=not ollama_ready,
            key="btn_improve_batch",
            use_container_width=True,
        ):
            target_keys = batch_candidates

    if not ollama_ready:
        st.warning(
            "Local Ollama service or `llama3.1:latest` is unavailable. "
            "Check the sidebar status and refresh once Ollama is running."
        )

    if target_keys:
        if cleaned_jd and len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
            st.error(
                f"Job description is too short (minimum {MIN_JOB_DESCRIPTION_CHARS} characters), "
                "or leave it blank for general resume improvements."
            )
            return

        if cleaned_jd:
            st.session_state["shared_job_description"] = improve_jd
        success_count, errors = _run_batch_improvements(
            target_keys,
            improve_jd,
            custom_bullets_by_key=bullets_map,
        )
        st.session_state["_improvement_batch_feedback"] = {
            "is_multi": is_multi,
            "total": len(target_keys),
            "success_count": success_count,
            "errors": errors,
        }
        st.rerun()

    feedback = st.session_state.pop("_improvement_batch_feedback", None)
    if isinstance(feedback, dict):
        if feedback.get("success_count", 0) > 0 and (
            feedback.get("is_multi") or feedback.get("total", 0) > 1
        ):
            st.success(
                f"Generated improvements for {feedback['success_count']} "
                f"of {feedback['total']} resume(s)."
            )
        for failed_name, err_msg in feedback.get("errors", []):
            st.error(f"{failed_name}: {err_msg}")

    if not improved_keys:
        any_improved = [
            key
            for key in valid_keys
            if _get_resume_record(key).get("improvement_result") is not None
        ]
        if not any_improved:
            return
        if cleaned_jd:
            st.info(
                "Showing previously generated improvements. Click above to tailor "
                "improvements for the updated job description."
            )
        improved_keys = any_improved

    st.divider()
    if is_multi and len(improved_keys) > 1:
        st.markdown("### Improvement Generation Overview")
        st.dataframe(
            _build_improvement_overview_rows(improved_keys),
            hide_index=True,
            use_container_width=True,
        )
        st.divider()

    display_key = (
        selected_key if selected_key in improved_keys else improved_keys[0]
    )
    if is_multi and display_key != selected_key:
        st.caption(
            f"Showing improvements for **{_format_resume_label(display_key, valid_keys)}** "
            "(the selected candidate does not have generated improvements yet)."
        )

    selected_improvements = _get_resume_record(display_key).get("improvement_result")
    if selected_improvements is not None:
        _render_improvement_results(selected_improvements)


def _safe_report_slug(filename: str) -> str:
    """Create a clean filename stem for downloadable reports."""
    stem = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "resume"


def _build_batch_report_candidates(valid_keys: list[str]) -> list[dict[str, Any]]:
    """Build candidate payload dicts from all valid uploaded resume records."""
    candidates: list[dict[str, Any]] = []
    for key in valid_keys:
        record = _get_resume_record(key)
        extraction: PDFExtractionResult | None = record.get("extraction")
        if extraction is None:
            continue
        candidates.append(
            {
                "filename": _format_resume_label(key, valid_keys),
                "page_count": extraction.page_count,
                "word_count": extraction.word_count,
                "analysis_result": record.get("analysis_result"),
                "job_match_result": record.get("job_match_result"),
                "ats_result": record.get("ats_result"),
                "improvement_result": record.get("improvement_result"),
            }
        )
    return candidates


def _render_report_and_history_tab(
    valid_keys: list[str], active_key: str
) -> None:
    """Render Phase 5 downloadable single/batch reports and session history."""
    is_multi = len(valid_keys) > 1

    if is_multi:
        st.subheader("Combined Multi-Resume Comparison Report")
        batch_candidates = _build_batch_report_candidates(valid_keys)
        completion_rows = [
            {
                "Resume File": c["filename"],
                "Resume Analysis": "✓" if c["analysis_result"] is not None else "—",
                "Job Match": "✓" if c["job_match_result"] is not None else "—",
                "ATS Check": "✓" if c["ats_result"] is not None else "—",
                "Improvements": "✓" if c["improvement_result"] is not None else "—",
            }
            for c in batch_candidates
        ]
        st.dataframe(completion_rows, hide_index=True, use_container_width=True)

        has_any_batch = any(
            any(
                [
                    c["analysis_result"],
                    c["job_match_result"],
                    c["ats_result"],
                    c["improvement_result"],
                ]
            )
            for c in batch_candidates
        )
        if not has_any_batch:
            st.info(
                "Run at least one analysis tab on your uploaded resumes to generate "
                "a combined multi-resume comparison report."
            )
        else:
            shared_jd = st.session_state.get("shared_job_description", "")
            batch_md = build_batch_markdown_report(
                batch_candidates,
                target_job_description=shared_jd or None,
            )
            batch_json = build_batch_json_report(
                batch_candidates,
                target_job_description=shared_jd or None,
            )

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                st.download_button(
                    label="Download Combined Comparison Report (.md)",
                    data=batch_md,
                    file_name="multi_resume_comparison_report.md",
                    mime="text/markdown",
                    type="primary",
                    use_container_width=True,
                )
            with bcol2:
                st.download_button(
                    label="Download Combined Comparison Report (.json)",
                    data=batch_json,
                    file_name="multi_resume_comparison_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with st.expander("Preview Combined Markdown Report", expanded=False):
                st.markdown(batch_md)

        st.divider()
        st.subheader("Individual Candidate Report")
        if st.session_state.get("report_candidate_key") not in valid_keys:
            st.session_state["report_candidate_key"] = active_key
        report_key = st.selectbox(
            "Select Candidate for Individual Report Export",
            options=valid_keys,
            format_func=lambda key: _format_resume_label(key, valid_keys),
            key="report_candidate_key",
        )
    else:
        st.subheader("Download Analysis Report")
        report_key = valid_keys[0]

    record = _get_resume_record(report_key)
    uploaded_name = record.get("filename", "resume.pdf")
    extraction: PDFExtractionResult = record["extraction"]

    analysis_res = record.get("analysis_result")
    job_match_res = record.get("job_match_result")
    ats_res = record.get("ats_result")
    improvement_res = record.get("improvement_result")

    phase_status = {
        "Phase 1: Resume Analysis": analysis_res is not None,
        "Phase 2: Job Match": job_match_res is not None,
        "Phase 3: ATS Check": ats_res is not None,
        "Phase 4: Improvements": improvement_res is not None,
    }

    status_cols = st.columns(4)
    for col, (label, done) in zip(status_cols, phase_status.items()):
        with col:
            if done:
                st.success(f"{label} ✓")
            else:
                st.caption(f"{label} (not run)")

    has_any = any(phase_status.values())
    if not has_any:
        st.info(
            "Run at least one analysis tab (Resume Analysis, Job Match, ATS Check, "
            "or Improvement Assistant) to generate a downloadable report."
        )
    else:
        slug = _safe_report_slug(uploaded_name)
        md_report = build_markdown_report(
            filename=uploaded_name,
            word_count=extraction.word_count,
            page_count=extraction.page_count,
            analysis_result=analysis_res,
            job_match_result=job_match_res,
            ats_result=ats_res,
            improvement_result=improvement_res,
        )
        json_report = build_json_report(
            filename=uploaded_name,
            word_count=extraction.word_count,
            page_count=extraction.page_count,
            analysis_result=analysis_res,
            job_match_result=job_match_res,
            ats_result=ats_res,
            improvement_result=improvement_res,
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download Markdown Report (.md)",
                data=md_report,
                file_name=f"{slug}_analysis_report.md",
                mime="text/markdown",
                type="secondary" if is_multi else "primary",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="Download JSON Report (.json)",
                data=json_report,
                file_name=f"{slug}_analysis_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("Preview Markdown Report", expanded=False):
            st.markdown(md_report)

    st.divider()
    hdr_col, clr_col = st.columns([4, 1])
    hdr_col.subheader("Session Analysis History")
    history: list[dict[str, Any]] = st.session_state.get("analysis_history", [])
    if history and clr_col.button("Clear History", use_container_width=True):
        st.session_state["analysis_history"] = []
        st.rerun()

    if not history:
        st.caption("No completed runs in this session yet.")
        return

    for idx, entry in enumerate(history):
        phases = ", ".join(entry.get("completed_phases", []))
        metrics_parts: list[str] = []
        if entry.get("job_match_result"):
            jm = entry["job_match_result"]
            skill_pct = jm.get("skill_comparison", {}).get("skill_match_percentage")
            if skill_pct is not None:
                metrics_parts.append(f"Skill Match: {float(skill_pct):.1f}%")
            sim = jm.get("semantic_similarity", 0.0)
            metrics_parts.append(f"Semantic: {sim:.1f}%")
        if entry.get("ats_result"):
            ats_score = entry["ats_result"].get("overall_score", 0.0)
            metrics_parts.append(f"ATS: {ats_score:.1f}/100")

        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 1])
            c1.markdown(f"**{entry.get('filename', 'resume.pdf')}**")
            c1.caption(f"Phases: {phases}")
            c2.caption(f"Updated at {entry.get('updated_at', '')}")
            if metrics_parts:
                c2.caption(" | ".join(metrics_parts))
            if c3.button("Restore", key=f"restore_hist_{idx}", use_container_width=True):
                target_key = entry.get("file_key", "")
                resumes = st.session_state.get("resumes", {})
                if target_key in resumes:
                    target_record = resumes[target_key]
                    st.session_state["_pending_active_resume_key"] = target_key
                else:
                    target_record = record
                for key in (
                    "analysis_result",
                    "job_match_result",
                    "job_match_jd",
                    "ats_result",
                    "ats_jd",
                    "improvement_result",
                    "improvement_jd",
                ):
                    target_record[key] = entry.get(key)
                st.rerun()


def _render_uploaded_resumes_overview(
    file_keys: list[str], valid_keys: list[str]
) -> str | None:
    """Display uploaded resume summary (1 or 2–5 files) and return the active key."""
    pending_active_key = st.session_state.pop("_pending_active_resume_key", None)
    if pending_active_key in valid_keys:
        st.session_state["active_resume_key"] = pending_active_key

    if len(file_keys) == 1:
        record = _get_resume_record(file_keys[0])
        extraction: PDFExtractionResult | None = record.get("extraction")
        if extraction is None:
            st.error(
                record.get("extraction_error")
                or "Could not extract readable text from the uploaded PDF."
            )
            return None
        meta_col1, meta_col2, meta_col3 = st.columns(3)
        meta_col1.metric("Uploaded File", record["filename"])
        meta_col2.metric("Pages", extraction.page_count)
        meta_col3.metric("Extracted Words", extraction.word_count)

        with st.expander("Preview Extracted Resume Text", expanded=False):
            st.text_area(
                "Extracted text",
                value=extraction.text,
                height=200,
                disabled=True,
                label_visibility="collapsed",
            )
        return valid_keys[0]

    st.markdown("### Uploaded Resumes")
    summary_col1, summary_col2 = st.columns(2)
    summary_col1.metric("Uploaded Files", f"{len(file_keys)} / {MAX_UPLOADED_RESUMES}")
    summary_col2.metric("Ready for Analysis", f"{len(valid_keys)} / {len(file_keys)}")

    status_rows: list[dict[str, Any]] = []
    failed_items: list[tuple[str, str]] = []
    for key in file_keys:
        record = _get_resume_record(key)
        filename = _format_resume_label(key, file_keys)
        extraction = record.get("extraction")
        if extraction is not None:
            done_phases: list[str] = []
            if record.get("analysis_result") is not None:
                done_phases.append("Analyzed")
            if record.get("job_match_result") is not None:
                done_phases.append("Matched")
            if record.get("ats_result") is not None:
                done_phases.append("ATS")
            if record.get("improvement_result") is not None:
                done_phases.append("Improved")
            status = ", ".join(done_phases) if done_phases else "Ready"
            status_rows.append(
                {
                    "Resume File": filename,
                    "Status": status,
                    "Pages": extraction.page_count,
                    "Words": extraction.word_count,
                }
            )
        else:
            err = record.get("extraction_error") or "Failed to extract text."
            failed_items.append((filename, err))
            status_rows.append(
                {
                    "Resume File": filename,
                    "Status": "Error",
                    "Pages": 0,
                    "Words": 0,
                }
            )

    st.dataframe(status_rows, hide_index=True, use_container_width=True)
    for failed_name, err_msg in failed_items:
        st.error(f"{failed_name}: {err_msg}")

    if not valid_keys:
        return None

    if st.session_state.get("active_resume_key") not in valid_keys:
        st.session_state["active_resume_key"] = valid_keys[0]

    active_key = st.selectbox(
        "Active Resume (for text preview & single-resume tabs)",
        options=valid_keys,
        format_func=lambda key: _format_resume_label(key, valid_keys),
        key="active_resume_key",
    )
    active_record = _get_resume_record(active_key)
    active_extraction: PDFExtractionResult = active_record["extraction"]
    with st.expander(
        f"Preview Extracted Text — {_format_resume_label(active_key, valid_keys)}",
        expanded=False,
    ):
        st.text_area(
            "Extracted text",
            value=active_extraction.text,
            height=200,
            disabled=True,
            label_visibility="collapsed",
            key=f"preview_text_{active_key}",
        )
    return active_key


def main() -> None:
    """Run the AI Resume Analyzer Streamlit dashboard."""
    _apply_styles()
    ollama_ready = _render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">AI Resume Analyzer</div>
            <div class="hero-subtitle">
                Private, local-first resume analysis, job description matching,
                transparent ATS diagnostics, and truthful CV improvement suggestions.
            </div>
            <span class="hero-pill">Ollama • Llama 3.1</span>
            <span class="hero-pill">Sentence Transformers</span>
            <span class="hero-pill">PyPDF</span>
            <span class="hero-pill">100% Local Privacy</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        f"Upload Resume(s) (PDF, 1 to {MAX_UPLOADED_RESUMES} files)",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            f"Upload 1 text-based PDF or up to {MAX_UPLOADED_RESUMES} PDFs at once "
            f"(max {DEFAULT_MAX_FILE_SIZE_MB} MB each)."
        ),
    )

    if not uploaded_files:
        st.session_state.pop("resumes", None)
        st.session_state.pop("uploaded_file_keys", None)
        st.session_state.pop("active_resume_key", None)
        st.info(
            f"Upload 1 to {MAX_UPLOADED_RESUMES} text-based PDF resume(s) above "
            "to unlock all 5 analysis tabs."
        )
        return

    unique_files, duplicate_names = _deduplicate_uploaded_files(uploaded_files)
    if duplicate_names:
        st.warning(
            "Skipped duplicate file(s): " + ", ".join(dict.fromkeys(duplicate_names))
        )

    if len(unique_files) > MAX_UPLOADED_RESUMES:
        st.error(
            f"You uploaded {len(unique_files)} unique resumes. "
            f"Please upload at most {MAX_UPLOADED_RESUMES} resumes at a time; "
            f"only the first {MAX_UPLOADED_RESUMES} will be loaded."
        )
        unique_files = unique_files[:MAX_UPLOADED_RESUMES]

    file_keys = _sync_uploaded_resumes(unique_files)
    valid_keys = _get_valid_resume_keys(file_keys)
    active_key = _render_uploaded_resumes_overview(file_keys, valid_keys)
    if active_key is None:
        return

    tab_analysis, tab_job_match, tab_ats, tab_improve, tab_report = st.tabs(
        [
            "Resume Analysis",
            "Job Match",
            "ATS Check",
            "Improve Resume",
            "Report & History",
        ]
    )

    with tab_analysis:
        _render_resume_analysis_tab(valid_keys, active_key, ollama_ready)

    with tab_job_match:
        _render_job_matching_tab(valid_keys, active_key, ollama_ready)

    with tab_ats:
        _render_ats_analysis_tab(valid_keys, active_key, ollama_ready)

    with tab_improve:
        _render_improvement_tab(valid_keys, active_key, ollama_ready)

    with tab_report:
        _render_report_and_history_tab(valid_keys, active_key)


if __name__ == "__main__":
    main()
