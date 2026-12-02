"""Resume analysis client powered by a local Ollama Llama 3.1 REST API."""

import json
import os
import re
import time
from typing import Any

import requests

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:latest")
MAX_RESUME_CHARS = 10000

SYSTEM_PROMPT = (
    "You are an objective, helpful career and resume analyst. "
    "Analyze only the text provided in the resume. "
    "Never invent, guess, or assume candidate qualifications, skills, "
    "degrees, companies, dates, or projects that are not explicitly stated. "
    "If information is missing, use 'Not found' for strings or [] for lists. "
    "Always respond with valid JSON matching the requested schema."
)


class ResumeAnalysisError(Exception):
    """Raised when local AI resume analysis fails or returns invalid output."""


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 5,
) -> tuple[bool, str]:
    """Check whether Ollama is reachable locally and the target model is installed."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.ConnectionError:
        return (
            False,
            f"Cannot connect to Ollama at {base_url}. Make sure Ollama is running.",
        )
    except requests.Timeout:
        return False, f"Timed out connecting to Ollama at {base_url}."
    except (requests.RequestException, ValueError):
        return False, f"Received an unexpected response from Ollama at {base_url}."

    installed_models = [
        item.get("name", "")
        for item in payload.get("models", [])
        if isinstance(item, dict)
    ]
    model_base = model.split(":")[0]
    model_found = any(
        installed == model or installed.startswith(f"{model_base}:")
        for installed in installed_models
    )

    if not model_found:
        return (
            False,
            f"Ollama is running, but model '{model}' was not found. "
            f"Run: ollama pull {model}",
        )

    return True, f"Connected to Ollama ({model})"


def build_resume_analysis_prompt(resume_text: str) -> str:
    """Create a structured prompt for Phase 1 resume extraction and analysis."""
    trimmed_text = resume_text.strip()[:MAX_RESUME_CHARS]
    return f"""Analyze the following resume text and return a JSON object with this exact structure:

{{
  "candidate_info": {{
    "name": "Candidate full name if present, otherwise 'Not found'",
    "education": ["Degree, institution, and dates/details if present"],
    "work_experience": ["Role, organization, duration, and brief factual scope if present"],
    "projects": ["Project name and brief description if present"],
    "certifications": ["Certification name if present"]
  }},
  "candidate_summary": "A clear 2-4 sentence factual summary of the candidate based strictly on the resume.",
  "technical_skills": ["Only technical skills explicitly mentioned in the resume"],
  "soft_skills": ["Only soft skills explicitly stated or clearly evidenced in the resume"],
  "project_evaluations": [
    {{
      "project": "Project name",
      "evaluation": "Constructive evaluation of clarity, technical depth, and measurable impact"
    }}
  ],
  "strengths": ["3 to 5 specific strengths observed in the resume"],
  "improvement_suggestions": ["3 to 5 practical, beginner-friendly suggestions without inventing experience"]
}}

Strict rules:
- Use ONLY facts explicitly present in the resume text below.
- Do NOT invent skills, certifications, job titles, metrics, or projects.
- If a section is absent in the resume, return [] (or "Not found" for name).
- Keep all feedback clear, constructive, and concise.

Resume text:
\"\"\"
{trimmed_text}
\"\"\""""


def _as_string_list(value: Any) -> list[str]:
    """Normalize a JSON field into a clean list of non-empty strings."""
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_project_evaluations(value: Any) -> list[dict[str, str]]:
    """Normalize project evaluation items into {'project': ..., 'evaluation': ...} dicts."""
    if not isinstance(value, list):
        return []

    normalized: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            project = str(item.get("project", "")).strip() or "Project"
            evaluation = str(item.get("evaluation", "")).strip()
            if evaluation:
                normalized.append({"project": project, "evaluation": evaluation})
        elif isinstance(item, str) and item.strip():
            normalized.append({"project": "Project", "evaluation": item.strip()})
    return normalized


def parse_json_response(raw_response: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an Ollama model text response."""
    if not raw_response or not raw_response.strip():
        raise ResumeAnalysisError("The local AI model returned an empty response.")

    cleaned = raw_response.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not brace_match:
            raise ResumeAnalysisError(
                "Could not parse structured output from the AI model response."
            )
        try:
            parsed = json.loads(brace_match.group(0))
        except json.JSONDecodeError as exc:
            raise ResumeAnalysisError(
                "The AI model response was not valid JSON. Please try again."
            ) from exc

    if not isinstance(parsed, dict):
        raise ResumeAnalysisError("Unexpected response format from the AI model.")
    return parsed


def call_ollama_json(
    system_prompt: str,
    user_prompt: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
    temperature: float = 0.2,
    num_predict: int = 700,
    max_total_seconds: int = 600,
) -> dict[str, Any]:
    """Stream a chat request from Ollama's local REST API and parse its JSON response."""
    endpoint = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "format": "json",
        "keep_alive": "10m",
        "options": {"temperature": temperature, "num_predict": num_predict},
    }

    chunks: list[str] = []
    started_at = time.monotonic()

    try:
        with requests.post(
            endpoint,
            json=payload,
            stream=True,
            timeout=(10, timeout),
        ) as response:
            if response.status_code == 404:
                raise ResumeAnalysisError(
                    f"Model '{model}' was not found in Ollama. Run: ollama pull {model}"
                )

            if not response.ok:
                raise ResumeAnalysisError(
                    f"Ollama returned HTTP {response.status_code} during local AI processing."
                )

            for line in response.iter_lines(decode_unicode=True):
                if time.monotonic() - started_at > max_total_seconds:
                    raise ResumeAnalysisError(
                        "Local AI generation exceeded the maximum allowed time. Please try again."
                    )
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if "error" in event:
                    raise ResumeAnalysisError(
                        f"Ollama error: {event['error']}"
                    )

                msg = event.get("message")
                if isinstance(msg, dict) and msg.get("content"):
                    chunks.append(str(msg["content"]))
                elif event.get("response"):
                    chunks.append(str(event["response"]))

                if event.get("done"):
                    break
    except ResumeAnalysisError:
        raise
    except requests.ConnectionError as exc:
        raise ResumeAnalysisError(
            f"Could not connect to Ollama at {base_url}. "
            "Please ensure the Ollama service is running locally."
        ) from exc
    except requests.Timeout as exc:
        raise ResumeAnalysisError(
            "The local AI model timed out waiting for tokens. Please try again."
        ) from exc
    except requests.RequestException as exc:
        raise ResumeAnalysisError(
            "An error occurred while communicating with the local Ollama server."
        ) from exc

    return parse_json_response("".join(chunks))


def parse_analysis_response(raw_response: str) -> dict[str, Any]:
    """Parse and normalize Phase 1 resume analysis JSON output returned by Ollama."""
    parsed = parse_json_response(raw_response)

    raw_info = parsed.get("candidate_info", {})
    if not isinstance(raw_info, dict):
        raw_info = {}

    candidate_name = str(raw_info.get("name", "")).strip() or "Not found"
    candidate_summary = (
        str(parsed.get("candidate_summary", "")).strip()
        or "No summary was generated from the provided resume."
    )

    return {
        "candidate_info": {
            "name": candidate_name,
            "education": _as_string_list(raw_info.get("education")),
            "work_experience": _as_string_list(raw_info.get("work_experience")),
            "projects": _as_string_list(raw_info.get("projects")),
            "certifications": _as_string_list(raw_info.get("certifications")),
        },
        "candidate_summary": candidate_summary,
        "technical_skills": _as_string_list(parsed.get("technical_skills")),
        "soft_skills": _as_string_list(parsed.get("soft_skills")),
        "project_evaluations": _normalize_project_evaluations(
            parsed.get("project_evaluations")
        ),
        "strengths": _as_string_list(parsed.get("strengths")),
        "improvement_suggestions": _as_string_list(
            parsed.get("improvement_suggestions")
        ),
    }


def analyze_resume(
    resume_text: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> dict[str, Any]:
    """Send extracted resume text to the local Ollama REST API and return structured analysis."""
    if not resume_text or not resume_text.strip():
        raise ResumeAnalysisError("Resume text is empty and cannot be analyzed.")

    parsed = call_ollama_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=build_resume_analysis_prompt(resume_text),
        base_url=base_url,
        model=model,
        timeout=timeout,
        temperature=0.2,
        num_predict=1000,
    )
    return parse_analysis_response(json.dumps(parsed))
