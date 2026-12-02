# AI Resume Analyzer

A beginner-friendly Generative AI application built with **Python**, **Streamlit**, **PyPDF**, **Sentence Transformers**, and a locally hosted **Llama 3.1** model via **Ollama**.

> **Current Status:** **Phase 1 (Basic Resume Analyzer)**, **Phase 2 (Resume and Job Matching)**, and **Phase 3 (ATS Analysis)** implemented and verified.

## Implemented Features

### Phase 1 – Basic Resume Analyzer
- **PDF Upload & Validation:** Accepts text-based `.pdf` files up to 5 MB, checks valid PDF headers, and handles empty, invalid, encrypted, or image-only PDFs gracefully (`utils/pdf_reader.py`).
- **PDF Text Extraction:** Extracts and cleans readable text across all pages using `pypdf`.
- **Local AI Resume Analysis:** Connects to the local Ollama REST API (`http://localhost:11434`) using `llama3.1:latest` via `requests` (`utils/resume_analyzer.py`).
- **Structured Dashboard Output:** Displays candidate summary, extracted candidate info (name, education, work experience, projects, certifications), technical and soft skills, project evaluations, strengths, and improvement suggestions (`app.py`).

### Phase 2 – Resume and Job Matching
- **Skill Extraction:** Extracts technical/soft skills from resumes and required/preferred skills from job descriptions (`utils/skill_extractor.py`).
- **Skill Comparison:** Identifies exact and close semantic skill matches as well as missing skills (`utils/job_matcher.py`).
- **Semantic Similarity:** Computes contextual similarity between the resume and job description locally using Sentence Transformers (`all-MiniLM-L6-V2`).
- **Experience Relevance:** Uses local Llama 3.1 to explain how the candidate's actual experience aligns with the job description and suggest honest next steps.

### Phase 3 – ATS Analysis
- **Section Detection:** Checks for standard resume sections (Contact Information, Summary/Profile, Education, Skills, Experience/Projects) and reports missing sections (`utils/ats_analyzer.py`).
- **Formatting & Structure Review:** Evaluates word count, page count, bullet usage, PDF glyph/encoding cleanliness, and measurable impact.
- **Keyword Matching:** Matches extracted job description keywords and skills (or evaluates action verbs in general mode).
- **Transparent Scoring:** Computes a clear 100-point educational score breakdown explaining exact points earned per criterion, with an explicit disclaimer that it is not an actual commercial ATS score.

## Project Structure

```text
ai_resume/
├── app.py                  # Streamlit dashboard (Phases 1–3)
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py       # PDF validation & extraction
│   ├── resume_analyzer.py  # Local Ollama Llama 3.1 client
│   ├── skill_extractor.py  # Resume & job description skill extraction
│   ├── job_matcher.py      # Skill comparison & Sentence Transformers similarity
│   └── ats_analyzer.py     # Transparent ATS section, structure & keyword analysis
├── assets/
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── .gitignore
└── .env.example
```

## Local Setup & Run Instructions

### Prerequisites

- **OS:** Windows 11
- **Python:** 3.10 or newer
- **Ollama:** Installed and running locally at `http://localhost:11434`
- **Model:** `llama3.1:latest` pulled locally:
  ```powershell
  ollama pull llama3.1:latest
  ```

### Installation & Launch

```powershell
# 1. Create and activate a virtual environment (optional if packages are installed)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Copy environment configuration template
Copy-Item .env.example .env

# 4. Run the Streamlit app
streamlit run app.py
```

## Development Roadmap

- [x] **Phase 1:** Basic Resume Analyzer (PDF upload, PyPDF extraction, Ollama Llama 3.1 analysis)
- [x] **Phase 2:** Resume and Job Matching (skill extraction, matching/missing skills, Sentence Transformers similarity)
- [x] **Phase 3:** ATS Analysis (keyword matching, missing sections, structure review, transparent score breakdown)
- [ ] **Phase 4:** Resume Improvement Assistant
- [ ] **Phase 5:** Final Application Polish & Reporting
