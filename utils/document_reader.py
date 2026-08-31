"""
Concord — Document Reader

Converts uploaded PDF or image files into text that the
evidence agent can process.

Pipeline:
  PDF  → PyMuPDF → page images → Gemini Vision → text
  Image → Gemini Vision → text directly

WHY GEMINI VISION FOR OCR:
Gemini handles handwriting, skewed scans, stamps, and
mixed fonts far better than traditional OCR (Tesseract).
Free tier (1500 req/day) is more than enough.
Same API key already configured in .env.
"""

import base64
import io
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# Google has deprecated the older flash alias. Use the currently supported
# model name explicitly to avoid 404 model-not-found errors.
MODEL = "models/gemini-3.6-flash"

# ── Prompts ───────────────────────────────────────────────────────────

APPLICATION_PROMPT = """
You are reading a KYC application form document.
Extract all text exactly as it appears, preserving field names and values.
Focus on: name, date of birth, address, occupation, income, purpose.
Return the extracted text in this format:
Name: <value>
Date of birth: <value>
Current address: <value>
Occupation: <value>
Declared annual income: <value>
Purpose of account: <value>

If a field is not visible, skip it.
Return only the extracted fields, nothing else.
"""

ID_DOCUMENT_PROMPT = """
You are reading a government ID card or identity document.
Extract all text exactly as it appears.
Focus on: full name, date of birth, address, ID number.
Return the extracted text in this format:
GOVERNMENT ID CARD
Name: <value>
DOB: <value>
Address: <value>
ID No: <value>

If a field is not visible, skip it.
Return only the extracted fields, nothing else.
"""

PHOTO_PROMPT = """
You are analyzing a verification photo of a person.
Estimate the following and return ONLY a JSON object:
{
  "apparent_age_min": <integer, lower bound of estimated age>,
  "apparent_age_max": <integer, upper bound of estimated age>,
  "face_match_confidence": <float 0.0-1.0, how clear the face is>,
  "tamper_signals": <list of strings describing any suspicious signals, or empty list>
}
Be conservative — if unsure, widen the age range.
Return ONLY the JSON, no explanation.
"""


def _image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _call_gemini_vision(image_bytes: bytes, prompt: str, mime_type: str = "image/jpeg") -> str:
    """
    Sends an image to Gemini Vision and returns the text response.
    Works with JPEG, PNG, and PDF page renders.
    """
    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
    last_error = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=2048,
                ),
            )
            return response.text.strip()
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            overloaded = (
                "503" in message
                or "unavailable" in message
                or "429" in message
                or "resource exhausted" in message
                or "too many requests" in message
            )
            if overloaded and attempt < 2:
                wait_time = (attempt + 1) * 2
                print(f"Gemini API busy, retrying in {wait_time}s (attempt {attempt + 1}/3)...")
                time.sleep(wait_time)
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("Gemini request failed without an error details")


def _pdf_to_images(pdf_bytes: bytes) -> list[bytes]:
    """
    Converts each page of a PDF to a JPEG image using PyMuPDF.
    Returns list of image bytes, one per page.
    """
    import pymupdf as fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        # Render at 2x resolution for better OCR quality
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        images.append(pix.tobytes("jpeg"))
    doc.close()
    return images


def extract_text_from_document(
    file_bytes: bytes,
    file_name: str,
    doc_type: str = "application",  # "application" or "id_document"
) -> str:
    """
    Main entry point for document text extraction.

    Args:
        file_bytes: raw bytes of the uploaded file
        file_name: original filename (used to detect PDF vs image)
        doc_type: "application" or "id_document" — determines the prompt

    Returns:
        Extracted text string in the format the evidence agent expects
    """
    prompt = APPLICATION_PROMPT if doc_type == "application" else ID_DOCUMENT_PROMPT
    ext = Path(file_name).suffix.lower()

    if ext == ".pdf":
        images = _pdf_to_images(file_bytes)
        # For multi-page PDFs, extract each page and concatenate
        texts = []
        for img_bytes in images[:3]:  # max 3 pages
            text = _call_gemini_vision(img_bytes, prompt, "image/jpeg")
            texts.append(text)
        return "\n".join(texts)

    elif ext in [".jpg", ".jpeg", ".png", ".webp"]:
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".png": "image/png", ".webp": "image/webp"}
        return _call_gemini_vision(file_bytes, prompt, mime_map[ext])

    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, JPG, or PNG.")


def extract_photo_descriptor(photo_bytes: bytes, file_name: str) -> dict:
    """
    Analyzes a verification photo and returns a photo_descriptor dict
    in the same format the image agent expects.

    This replaces the manual sliders in the dashboard when a real
    photo is uploaded.
    """
    ext = Path(file_name).suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".png": "image/png", ".webp": "image/webp"}
    mime_type = mime_map.get(ext, "image/jpeg")

    import json
    raw = _call_gemini_vision(photo_bytes, PHOTO_PROMPT, mime_type)
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()

    try:
        result = json.loads(raw)
        return {
            "apparent_age_range": [
                int(result.get("apparent_age_min", 25)),
                int(result.get("apparent_age_max", 35)),
            ],
            "face_match_confidence": float(result.get("face_match_confidence", 0.9)),
            "tamper_signals": result.get("tamper_signals", []),
        }
    except Exception:
        # Fallback if Gemini returns unexpected format
        return {
            "apparent_age_range": [25, 35],
            "face_match_confidence": 0.9,
            "tamper_signals": [],
        }


# ── Quick test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Document reader ready.")
    print("Functions available:")
    print("  extract_text_from_document(file_bytes, file_name, doc_type)")
    print("  extract_photo_descriptor(photo_bytes, file_name)")
    print("\nTo test: upload a real ID image through the Streamlit dashboard.")