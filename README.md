# AI Resume Analyzer

A beginner-friendly Generative AI application built with **Python**, **Streamlit**, **PyPDF**, and a locally hosted **Llama 3.1** model via **Ollama**.

> **Status:** Project structure initialized. Implementation has not started yet (see [PROJECT_SPEC.md](PROJECT_SPEC.md) for phased development plan).

## Project Structure

```text
ai_resume/
├── app.py
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py
│   ├── resume_analyzer.py
│   ├── skill_extractor.py
│   └── job_matcher.py
├── assets/
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── .gitignore
└── .env.example
```

## Planned Setup (Local Environment)

- **OS:** Windows 11
- **Python:** 3.10+
- **Local LLM Runtime:** Ollama (`http://localhost:11434`)
- **Model:** `llama3.1:latest`

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template
Copy-Item .env.example .env

# 4. Run the Streamlit app (once Phase 1 is implemented)
streamlit run app.py
```

## Development Phases

1. **Phase 1:** Basic Resume Analyzer (PDF upload, PyPDF extraction, Ollama Llama 3.1 analysis)
2. **Phase 2:** Resume and Job Matching
3. **Phase 3:** ATS Analysis
4. **Phase 4:** Resume Improvement Assistant
5. **Phase 5:** Final Application Polish & Reporting
