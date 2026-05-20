"""Document text extraction utilities for PDFs and image uploads.

ไฟล์นี้รับผิดชอบขั้นตอน OCR / text extraction:
- PDF ที่มี embedded text จะอ่านด้วย pypdf
- รูปภาพจะอ่านด้วย Tesseract OCR ผ่าน pytesseract
- ข้อความที่ได้จะถูก clean ก่อนส่งต่อไปวิเคราะห์ความเสี่ยง
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import BinaryIO

from PIL import Image
from pypdf import PdfReader


SUPPORTED_IMAGE_TYPES = {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}


class TextExtractionError(RuntimeError):
    """Raised when a file cannot be converted into readable text."""


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(file_obj: BinaryIO) -> str:
    """Extract embedded PDF text with pypdf."""
    reader = PdfReader(file_obj)
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"[Page {page_number}]\n{page_text}")
    return clean_text("\n\n".join(pages))


def extract_text_from_image(file_obj: BinaryIO) -> str:
    """Run Tesseract OCR on an uploaded image."""
    try:
        import pytesseract
    except ImportError as exc:
        raise TextExtractionError(
            "pytesseract is not installed. Install requirements and Tesseract OCR."
        ) from exc

    try:
        image = Image.open(file_obj)
        # ใช้ทั้งภาษาอังกฤษและไทย เพราะสัญญา/ตัวอย่างงานอาจมีสองภาษา
        text = pytesseract.image_to_string(image, lang="eng+tha")
    except Exception as exc:  # pragma: no cover - depends on local OCR binary
        raise TextExtractionError(
            "Could not OCR this image. Check that Tesseract OCR is installed."
        ) from exc

    return clean_text(text)


def extract_text_from_upload(file_obj: BinaryIO, filename: str) -> str:
    """Extract text from a PDF or image-like upload."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix == "pdf":
        text = extract_text_from_pdf(file_obj)
    elif suffix in SUPPORTED_IMAGE_TYPES:
        text = extract_text_from_image(file_obj)
    else:
        raise TextExtractionError("Unsupported file type. Please upload PDF or image files.")

    if not text:
        raise TextExtractionError(
            "No readable text was found. Try a clearer scan or an image with OCR enabled."
        )
    return text


def extract_text_from_path(path: str | Path) -> str:
    """Extract text from a local path, useful for tests and CLI checks."""
    path = Path(path)
    with path.open("rb") as file_obj:
        return extract_text_from_upload(file_obj, path.name)


def save_upload_temporarily(file_obj: BinaryIO, suffix: str) -> Path:
    """Persist an upload for tools that need a file path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_obj.read())
        return Path(tmp.name)
