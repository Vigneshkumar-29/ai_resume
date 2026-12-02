"""Main Streamlit application for AI Resume Analyzer (Phases 1–3)."""

import html
from typing import Any

import streamlit as st

from utils.ats_analyzer import ATSAnalysisError, run_ats_analysis
from utils.job_matcher import JobMatchError, match_resume_to_job
from utils.pdf_reader import (
    DEFAULT_MAX_FILE_SIZE_MB,
    PDFExtractionResult,
    PDFProcessingError,
    extract_text_from_pdf,
)
from utils.resume_analyzer import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    ResumeAnalysisError,
    analyze_resume,
    check_ollama_status,
)
from utils.skill_extractor import MIN_JOB_DESCRIPTION_CHARS

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_styles() -> None:
    """Apply a minimal light-mode theme with a clean blue accent."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .section-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        .card-title {
            color: #1E3A8A;
            font-size: 1rem;
            font-weight: 600;
            margin-bottom: 0.4rem;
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
        .stButton > button[kind="primary"] {
            background-color: #2563EB;
            border-color: #2563EB;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> bool:
    """Render local Ollama status and Phase 1–2 capabilities in the sidebar."""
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
                "before running analysis."
            )

        if st.button("Refresh Ollama Status", use_container_width=True):
            st.rerun()

        st.divider()
        st.subheader("Active Features")
        st.markdown(
            "**Phase 1 – Resume Analyzer**\n"
            "- PDF upload & validation\n"
            "- Text extraction via PyPDF\n"
            "- Candidate info & AI feedback\n\n"
            "**Phase 2 – Job Matching**\n"
            "- Resume & JD skill extraction\n"
            "- Matching vs. missing skills\n"
            "- Sentence Transformers similarity\n"
            "- Experience relevance analysis\n\n"
            "**Phase 3 – ATS Analysis**\n"
            "- Keyword & section checks\n"
            "- Formatting & structure review\n"
            "- Transparent score breakdown"
        )

        st.divider()
        st.caption(
            "Privacy: Resumes and job descriptions are processed locally via Ollama "
            f"(`{DEFAULT_OLLAMA_URL}`) and local embeddings without paid APIs or logging."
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
    kpi3.metric(
        "Skills Matched",
        f"{matched_count} / {required_count}",
    )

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
            {
                "Skill Count": {
                    "Matching Skills": matched_count,
                    "Missing Skills": missing_count,
                }
            },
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


def _extract_uploaded_resume(uploaded_file: Any) -> PDFExtractionResult | None:
    """Validate and extract text from the uploaded PDF with user-friendly errors."""
    try:
        return extract_text_from_pdf(
            uploaded_file,
            filename=uploaded_file.name,
            max_size_mb=DEFAULT_MAX_FILE_SIZE_MB,
        )
    except PDFProcessingError as exc:
        st.error(str(exc))
        return None
    except Exception:
        st.error("An unexpected error occurred while reading the uploaded PDF.")
        return None


def _render_resume_analysis_tab(
    extraction: PDFExtractionResult, ollama_ready: bool
) -> None:
    """Render Phase 1 resume analysis tab."""
    analyze_clicked = st.button(
        "Analyze Resume",
        type="primary",
        disabled=not ollama_ready,
        key="btn_analyze_resume",
    )

    if not ollama_ready:
        st.warning(
            "Local Ollama service or `llama3.1:latest` is unavailable. "
            "Check the sidebar status and refresh once Ollama is running."
        )

    if analyze_clicked:
        progress_bar = st.progress(0, text="Preparing resume text for local AI...")
        try:
            progress_bar.progress(25, text="Sending resume to local Llama 3.1 model...")
            with st.spinner("Analyzing resume locally with Ollama (Llama 3.1)..."):
                result = analyze_resume(extraction.text)
            progress_bar.progress(100, text="Analysis complete.")
            st.session_state["analysis_result"] = result
        except ResumeAnalysisError as exc:
            progress_bar.empty()
            st.error(str(exc))
            return
        except Exception:
            progress_bar.empty()
            st.error("An unexpected error occurred during AI resume analysis.")
            return

    if "analysis_result" in st.session_state:
        st.divider()
        _render_analysis_results(st.session_state["analysis_result"])


def _render_job_matching_tab(
    extraction: PDFExtractionResult, ollama_ready: bool
) -> None:
    """Render Phase 2 job description matching tab."""
    job_description = st.text_area(
        "Paste Target Job Description",
        height=200,
        placeholder=(
            "Paste the job responsibilities, required skills, and qualifications here..."
        ),
        help=f"Provide at least {MIN_JOB_DESCRIPTION_CHARS} characters for accurate matching.",
    )

    match_clicked = st.button(
        "Match Resume to Job",
        type="primary",
        disabled=not ollama_ready,
        key="btn_match_job",
    )

    if not ollama_ready:
        st.warning(
            "Local Ollama service or `llama3.1:latest` is unavailable. "
            "Check the sidebar status and refresh once Ollama is running."
        )

    if match_clicked:
        if len(job_description.strip()) < MIN_JOB_DESCRIPTION_CHARS:
            st.error(
                f"Please enter a job description with at least "
                f"{MIN_JOB_DESCRIPTION_CHARS} characters."
            )
            return

        cached_skills: list[str] | None = None
        if "analysis_result" in st.session_state:
            existing = st.session_state["analysis_result"]
            combined = existing.get("technical_skills", []) + existing.get(
                "soft_skills", []
            )
            if combined:
                cached_skills = combined

        progress_bar = st.progress(0, text="Extracting skills from resume and job description...")
        try:
            progress_bar.progress(
                35, text="Computing semantic similarity and skill match..."
            )
            with st.spinner(
                "Matching resume against job description (Llama 3.1 + Sentence Transformers)..."
            ):
                match_result = match_resume_to_job(
                    resume_text=extraction.text,
                    job_description=job_description,
                    cached_resume_skills=cached_skills,
                )
            progress_bar.progress(100, text="Job matching complete.")
            st.session_state["shared_job_description"] = job_description
            st.session_state["job_match_result"] = match_result
        except JobMatchError as exc:
            progress_bar.empty()
            st.error(str(exc))
            return
        except Exception:
            progress_bar.empty()
            st.error("An unexpected error occurred during job description matching.")
            return

    if "job_match_result" in st.session_state:
        st.divider()
        _render_job_match_results(st.session_state["job_match_result"])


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
            "action verbs and skills. Paste a job description above for role-specific keyword matching."
        )
        action_verbs = structure.get("action_verbs_found", [])
        st.markdown("**Detected Action Verbs**")
        _render_skill_badges(
            action_verbs,
            badge_class="skill-badge",
            empty_msg="No common action verbs detected.",
        )


def _render_ats_analysis_tab(
    extraction: PDFExtractionResult, ollama_ready: bool
) -> None:
    """Render Phase 3 transparent ATS analysis tab."""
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

    has_jd = bool(ats_jd.strip())
    needs_ollama = has_jd and "job_match_result" not in st.session_state
    run_clicked = st.button(
        "Run ATS Analysis",
        type="primary",
        disabled=needs_ollama and not ollama_ready,
        key="btn_run_ats",
    )

    if needs_ollama and not ollama_ready:
        st.warning(
            "Local Ollama is unavailable for extracting job description keywords. "
            "Clear the job description box for a general ATS check, or start Ollama."
        )

    if run_clicked:
        cached_skills: list[str] | None = None
        if "analysis_result" in st.session_state:
            existing = st.session_state["analysis_result"]
            cached_skills = existing.get("technical_skills", []) + existing.get(
                "soft_skills", []
            )

        cached_jd_skills: dict[str, list[str]] | None = None
        cached_sim: float | None = None
        if (
            has_jd
            and ats_jd.strip() == st.session_state.get("shared_job_description", "").strip()
            and "job_match_result" in st.session_state
        ):
            jm = st.session_state["job_match_result"]
            cached_jd_skills = jm.get("jd_skills")
            cached_sim = jm.get("semantic_similarity")
            if not cached_skills:
                cached_skills = jm.get("resume_skills")

        progress_bar = st.progress(0, text="Checking resume sections and structure...")
        try:
            progress_bar.progress(45, text="Analyzing keywords and computing transparent score...")
            with st.spinner("Running transparent ATS analysis..."):
                ats_result = run_ats_analysis(
                    resume_text=extraction.text,
                    page_count=extraction.page_count,
                    job_description=ats_jd if has_jd else None,
                    cached_resume_skills=cached_skills or None,
                    cached_jd_skills=cached_jd_skills,
                    cached_semantic_similarity=cached_sim,
                )
            progress_bar.progress(100, text="ATS analysis complete.")
            st.session_state["ats_result"] = ats_result
        except ATSAnalysisError as exc:
            progress_bar.empty()
            st.error(str(exc))
            return
        except Exception:
            progress_bar.empty()
            st.error("An unexpected error occurred during ATS analysis.")
            return

    if "ats_result" in st.session_state:
        st.divider()
        _render_ats_results(st.session_state["ats_result"])


def main() -> None:
    """Run the AI Resume Analyzer Streamlit dashboard."""
    _apply_styles()
    ollama_ready = _render_sidebar()

    st.title("AI Resume Analyzer")
    st.caption(
        "Upload a PDF resume to analyze candidate strengths and match skills against "
        "a target job description using local Llama 3.1 and Sentence Transformers."
    )

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
        help=f"Accepted format: text-based PDF up to {DEFAULT_MAX_FILE_SIZE_MB} MB.",
    )

    if uploaded_file is None:
        st.info("Upload a PDF resume above to get started.")
        return

    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("active_file_key") != file_key:
        st.session_state["active_file_key"] = file_key
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("job_match_result", None)
        st.session_state.pop("ats_result", None)

    extraction = _extract_uploaded_resume(uploaded_file)
    if extraction is None:
        return

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    meta_col1.metric("File", uploaded_file.name)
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

    tab_analysis, tab_job_match, tab_ats = st.tabs(
        [
            "Resume Analysis (Phase 1)",
            "Job Description Match (Phase 2)",
            "ATS Analysis (Phase 3)",
        ]
    )

    with tab_analysis:
        _render_resume_analysis_tab(extraction, ollama_ready)

    with tab_job_match:
        _render_job_matching_tab(extraction, ollama_ready)

    with tab_ats:
        _render_ats_analysis_tab(extraction, ollama_ready)


if __name__ == "__main__":
    main()
