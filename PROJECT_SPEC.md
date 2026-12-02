# AI Resume Analyzer
## Project Development Specification

> Mirrors the specification in [doc.md](doc.md).

### 1. Project Overview

**Project Name:** AI Resume Analyzer

**Project Type:** Generative AI Application

**Development Level:** Beginner-friendly

**Primary Goal:**

Develop an AI-powered resume analysis application that allows users to upload PDF resumes, extract candidate information, identify technical skills, and evaluate how well their resume matches a given job description.

The application should use a locally hosted Large Language Model through Ollama to ensure privacy and avoid paid API dependencies.

### 2. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Llama 3.1 |
| Local Model Runtime | Ollama |
| PDF Processing | PyPDF |
| API Integration | Python Requests |
| Data Processing | Pandas (future phase) |
| Embeddings | Sentence Transformers (future phase) |
| Version Control | Git and GitHub |

### 3. System Architecture

User
↓
Streamlit Interface
↓
PDF Upload
↓
PDF Text Extraction (PyPDF)
↓
Resume Text Processing
↓
Prompt Engineering
↓
Ollama REST API
↓
Llama 3.1 Local Model
↓
AI Resume Analysis
↓
Display Results

### 4. Project Folder Structure

```text
ai-resume-analyzer/
│
├── app.py
│
├── utils/
│   ├── __init__.py
│   ├── pdf_reader.py
│   ├── resume_analyzer.py
│   ├── skill_extractor.py
│   └── job_matcher.py
│
├── assets/
│
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── .gitignore
└── .env.example
```

Create additional modules only when required by the relevant development phase.

### 5. Core Functional Requirements

**Feature 1: Resume Upload**
- Accept PDF files.
- Validate file type and size.
- Handle invalid or empty files.
- Extract readable PDF text.

**Feature 2: Resume Information Extraction**
- Identify candidate name when available.
- Identify education.
- Extract technical skills.
- Identify work experience.
- Identify projects and certifications.

**Feature 3: AI Resume Analysis**
- Generate a candidate summary.
- Identify technical and soft skills.
- Evaluate project descriptions.
- Identify resume strengths.
- Provide improvement suggestions.

**Feature 4: Job Description Matching**
- Accept a job description.
- Compare resume skills with job requirements.
- Identify matching skills.
- Identify missing skills.
- Explain the relevance of the candidate's experience.

**Feature 5: ATS Analysis**
- Analyze relevant keywords.
- Check important resume sections.
- Identify potential formatting problems.
- Generate a transparent matching score based on defined criteria.

Do not claim that the generated score is an actual score from a commercial ATS platform.

**Feature 6: Resume Improvement Assistant**
- Improve weak resume bullet points.
- Generate professional summaries.
- Suggest relevant keywords.
- Recommend improvements without inventing candidate experience.

### 6. Development Phases

Implement the project incrementally. Do not implement every feature in a single step.

#### Phase 1 – Basic Resume Analyzer

Requirements:
- Build Streamlit interface.
- Implement PDF upload.
- Extract PDF text using PyPDF.
- Integrate Ollama with Llama 3.1.
- Generate AI resume analysis.
- Display results in Streamlit.
- Handle errors and invalid inputs.

Acceptance criteria:
- Application runs locally.
- User can upload a PDF.
- Resume content is extracted correctly.
- Local Llama 3.1 generates analysis.
- Results are displayed successfully.

#### Phase 2 – Resume and Job Matching

Requirements:
- Add job description input.
- Extract relevant skills from the resume.
- Extract required skills from job descriptions.
- Compare matching and missing skills.
- Introduce semantic similarity using Sentence Transformers.
- Display matching results clearly.

#### Phase 3 – ATS Analysis

Requirements:
- Add keyword matching.
- Identify missing resume sections.
- Analyze resume structure.
- Generate a transparent scoring system.
- Explain how the score is calculated.

#### Phase 4 – Resume Improvement Assistant

Requirements:
- Rewrite weak bullet points.
- Improve professional summaries.
- Suggest relevant technical keywords.
- Generate actionable improvement recommendations.
- Preserve the accuracy of the candidate's actual experience.

#### Phase 5 – Final Application

Requirements:
- Improve Streamlit dashboard design.
- Add downloadable analysis reports.
- Add analysis history if appropriate.
- Improve validation and error handling.
- Prepare GitHub documentation.
- Test the complete application.

### 7. UI Design Requirements

Create a clean, professional, modern dashboard.

Design preferences:
- Minimal and professional layout.
- Light background with a blue accent color.
- Clear section headings.
- Responsive layout.
- Simple PDF upload area.
- Organized analysis results.
- Progress indicators during AI processing.
- Skill matching visualizations.
- Easy-to-understand recommendations.

Avoid unnecessary animations, excessive colors, and complicated UI components.

### 8. Development Rules for Codex

Follow these rules throughout development:

1. Build one phase at a time.
2. Keep the implementation beginner-friendly.
3. Use modular Python code.
4. Avoid unnecessary dependencies.
5. Prefer local and open-source models.
6. Do not use paid APIs.
7. Use Ollama's local REST API.
8. Add proper exception handling.
9. Validate user-uploaded files.
10. Never expose personal resume information in logs.
11. Never invent qualifications or skills.
12. Keep functions small and reusable.
13. Explain important implementation decisions.
14. Test each feature before proceeding.
15. Update README.md whenever major features are completed.

### 9. Local Environment

Operating System: Windows 11

Python: Python 3.10 or newer

Ollama API:

```text
http://localhost:11434
```

Model:

```text
llama3.1:latest
```

Initial dependencies:

```text
streamlit
pypdf
requests
```

Run the application:

```powershell
streamlit run app.py
```

### 10. Expected Final Product

The completed application should allow a user to:

1. Upload a resume in PDF format.
2. View extracted resume information.
3. Receive AI-generated resume analysis.
4. Enter a job description.
5. Compare resume skills against job requirements.
6. Identify missing skills.
7. View a transparent resume matching score.
8. Receive resume improvement suggestions.
9. Download the analysis report.

### 11. Project Quality Goals

The final application should demonstrate practical understanding of:

- Python application development.
- Generative AI and LLM integration.
- Prompt engineering.
- REST API integration.
- PDF document processing.
- Natural Language Processing.
- Semantic similarity.
- Resume and job description analysis.
- Streamlit application development.
- Error handling and modular architecture.

### 12. Final Instruction

Treat this document as the main development specification.

Before implementing a new phase:

1. Inspect the existing project structure.
2. Understand the previously implemented functionality.
3. Identify the requirements of the current phase.
4. Implement only the required changes.
5. Test the implementation.
6. Explain the files created or modified.
7. Provide commands to run and verify the application.

Do not unnecessarily rewrite working code.

Prioritize a functional, reliable, beginner-friendly application over unnecessary architectural complexity.

The objective is to build a complete, practical Generative AI project suitable for demonstrating in technical interviews and including in a fresher's resume.
