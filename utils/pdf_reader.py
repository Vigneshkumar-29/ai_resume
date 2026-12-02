"""PDF validation and text extraction helpers using PyPDF."""

from dataclasses import dataclass
import io
import re
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

DEFAULT_MAX_FILE_SIZE_MB = 5


class PDFProcessingError(Exception):
    """Raised when an uploaded PDF fails validation or text extraction."""


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result returned after extracting text from a PDF resume."""

    text: str
    page_count: int
    word_count: int
    char_count: int


def _clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace while preserving line breaks for readability."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned_lines: list[str] = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def validate_pdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_size_mb: int = DEFAULT_MAX_FILE_SIZE_MB,
) -> None:
    """Validate file extension, size limits, non-empty content, and PDF header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Please upload a valid PDF file with a .pdf extension.")

    if not file_bytes:
        raise PDFProcessingError("The uploaded PDF file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFProcessingError(
            f"The uploaded PDF exceeds the {max_size_mb} MB size limit."
        )

    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError(
            "The uploaded file does not appear to be a valid PDF document."
        )


def extract_text_from_pdf(
    uploaded_file: BinaryIO,
    filename: str | None = None,
    max_size_mb: int = DEFAULT_MAX_FILE_SIZE_MB,
) -> PDFExtractionResult:
    """Validate an uploaded PDF file and extract readable text from all pages."""
    if uploaded_file is None:
        raise PDFProcessingError("No file was provided.")

    resolved_name = filename or getattr(uploaded_file, "name", "")
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    file_bytes = uploaded_file.read()
    validate_pdf_bytes(file_bytes, resolved_name, max_size_mb=max_size_mb)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFProcessingError(
            "Could not read the PDF file. It may be corrupted or unsupported."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            "An unexpected error occurred while opening the PDF file."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise PDFProcessingError(
                    "This PDF is password-protected. Please upload an unlocked PDF."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                "This PDF is encrypted and could not be unlocked for reading."
            ) from exc

    if not reader.pages:
        raise PDFProcessingError("The uploaded PDF contains no pages.")

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if page_text.strip():
            page_texts.append(page_text)

    combined_text = _clean_extracted_text("\n\n".join(page_texts))
    if not combined_text:
        raise PDFProcessingError(
            "No readable text was found in this PDF. "
            "If it is a scanned image-based PDF, please upload a text-based PDF."
        )

    return PDFExtractionResult(
        text=combined_text,
        page_count=len(reader.pages),
        word_count=len(combined_text.split()),
        char_count=len(combined_text),
    )
