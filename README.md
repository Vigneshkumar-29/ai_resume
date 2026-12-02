# AI Resume Analyzer

A privacy-first, beginner-friendly Generative AI application built with **Python**, **Streamlit**, **PyPDF**, **Sentence Transformers**, and a locally hosted **Llama 3.1** model via **Ollama**.

> **Status:** Complete (Phases 1–5 implemented and verified).

## Key Features

### 1. Resume Upload & AI Analysis (Phase 1)
- Accepts **1 to 5** text-based `.pdf` resumes at once (up to 5 MB each) with duplicate detection, header/empty/encryption/unreadable-text validation, and per-file error isolation (`utils/pdf_reader.py`).
- Supports both single-resume analysis and sequential multi-resume batch analysis with a Candidate Comparison Overview table (`utils/resume_analyzer.py`).
- Extracts candidate information (name, education, work experience, projects, certifications), technical/soft skills, project evaluations, strengths, and improvement suggestions using local Llama 3.1.

### 2. Resume & Job Description Matching (Phase 2)
- Extracts technical and soft skills from resumes and the target job description (`utils/skill_extractor.py`), caching job description skills once across multi-resume batches.
- Compares exact and close semantic skill matches vs. missing skills and computes contextual resume-to-JD similarity via Sentence Transformers (`all-MiniLM-L6-V2`) (`utils/job_matcher.py`).
- Generates a ranked **Candidate Ranking Leaderboard**, side-by-side score comparison chart, and candidate-level experience alignment explanations without inventing qualifications.

### 3. Transparent ATS Readiness Check (Phase 3)
- Checks standard resume sections, formatting/parseability signals (length, page count, bullets, PDF font/glyph artifacts), and keyword coverage (`utils/ats_analyzer.py`).
- Supports single-resume checks and multi-resume side-by-side ATS comparison tables/charts in both General and Job-Targeted modes, reusing cached skills and embeddings.
- Produces a transparent 100-point educational rubric breakdown with an explicit disclaimer that it is not an actual score from any commercial ATS platform.

### 4. Resume Improvement Assistant (Phase 4)
- Rewrites weak or user-selected bullet points with stronger action verbs while preserving factual accuracy (`utils/resume_improver.py`).
- Supports targeted per-candidate improvements (including custom bullet rewrites) as well as optional batch improvement generation across multiple uploaded resumes.
- Generates tailored professional summary drafts, technical keyword guidance, and actionable recommendations.

### 5. Reports, Session History & Polished Dashboard (Phase 5)
- Enforces a crisp light-mode dashboard theme with blue accents (`.streamlit/config.toml` + `app.py`).
- Exports both **individual** and **combined multi-resume comparison** reports in Markdown (`.md`) and JSON (`.json`) in memory (`utils/report_generator.py`).
- Tracks session-only analysis history with one-click restore and clear controls.

## Screenshots

### 1. Multi-Resume Upload & Dashboard Overview
Upload 1 to 5 PDF resumes at once with live Ollama status detection, extracted page/word counts, and an active-resume selector.

![Multi-Resume Upload & Dashboard Overview](assets/screenshot_dashboard_upload.jpg)

### 2. Candidate Ranking Leaderboard & Score Comparison
Compare multiple resumes side by side against a target job description using required skill coverage, Sentence Transformers semantic similarity, and missing skill summaries.

![Candidate Ranking Leaderboard & Score Comparison](assets/screenshot_candidate_leaderboard.png)

### 3. Experience Relevance & Actionable Recommendations
Inspect AI-generated alignment explanations, relevant resume highlights, and honest gap-bridging recommendations grounded strictly in the candidate's resume.

![Experience Relevance & Actionable Recommendations](assets/screenshot_experience_relevance.png)

## System Architecture

```text
User (Browser)
  ↓
Streamlit Dashboard (app.py)
  ├── PDF Validation & Extraction (PyPDF → utils/pdf_reader.py)
  ├── Local LLM Analysis & Improvements (Ollama REST API / Llama 3.1)
  ├── Skill Extraction & Semantic Similarity (Sentence Transformers)
  ├── Transparent ATS Diagnostics (Rule-based + Keyword Checks)
  └── In-Memory Report Export (Markdown / JSON)
```

## Project Structure

```text
ai_resume/
├── .streamlit/
│   └── config.toml             # Forced light theme with blue accent
├── app.py                      # Streamlit dashboard (Phases 1–5)
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py           # PDF validation & PyPDF extraction
│   ├── resume_analyzer.py      # Shared Ollama REST client & Phase 1 analyzer
│   ├── skill_extractor.py      # Resume & job description skill extraction
│   ├── job_matcher.py          # Skill matching & Sentence Transformers similarity
│   ├── ats_analyzer.py         # Transparent ATS section, structure & keyword checks
│   ├── resume_improver.py      # Honest bullet rewrites, summaries & keyword advice
│   └── report_generator.py     # In-memory Markdown & JSON report builder
├── assets/
│   ├── screenshot_dashboard_upload.jpg
│   ├── screenshot_candidate_leaderboard.png
│   └── screenshot_experience_relevance.png
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── .gitignore
└── .env.example
```

## Local Setup & Run Instructions

### Prerequisites
- **OS:** Windows 11 (or macOS / Linux)
- **Python:** 3.10 or newer
- **Ollama:** Running locally at `http://localhost:11434`
- **Model:** Pull `llama3.1:latest`:
  ```powershell
  ollama pull llama3.1:latest
  ```

### Installation & Launch

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Copy environment configuration template
Copy-Item .env.example .env

# 4. Run the application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Troubleshooting

- **Sidebar shows Ollama disconnected:** Ensure the Ollama desktop app or `ollama serve` is running locally on port `11434`, and confirm `llama3.1:latest` is installed (`ollama list`).
- **Scanned PDF warning:** PyPDF reads selectable text only; export your resume as a text-based PDF rather than a scanned image.
- **Slow local inference:** Local 8B models take longer on CPU-only hardware; wait for the progress bar to complete (request timeout is set to 240 seconds).

## Development Roadmap

- [x] **Phase 1:** Basic Resume Analyzer
- [x] **Phase 2:** Resume and Job Matching
- [x] **Phase 3:** ATS Analysis
- [x] **Phase 4:** Resume Improvement Assistant
- [x] **Phase 5:** Final Application Polish, Reports & Documentation
