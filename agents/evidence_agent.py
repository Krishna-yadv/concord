"""
Concord — Evidence Extraction Agent

WHAT THIS AGENT DOES:
Takes one KYC case and extracts structured facts from two sources
independently:
  1. The application form text (what the person CLAIMED)
  2. The ID document text (what their ID ACTUALLY says)

It returns two clean JSON objects — one per source — with the same
field names so the contradiction agent can compare them directly later.

WHY INDEPENDENT EXTRACTION MATTERS:
If we extracted both sources together in one prompt, the LLM might
subconsciously "reconcile" them and smooth over contradictions before
we even get to compare them. Keeping extraction separate ensures each
source is read on its own terms, with no cross-contamination.

WHERE THIS RUNS:
Your laptop. No GPU needed — this is just an API call to Groq.

INTERVIEW TALKING POINT:
"I separated extraction from comparison deliberately so I could debug
each stage independently. If the system misses a contradiction, I can
tell whether extraction got the wrong field or whether the comparison
logic failed — those are two completely different bugs with different
fixes."
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

# Load your GROQ_API_KEY from the .env file in your project root
load_dotenv(Path(__file__).parent.parent / ".env")

# --- Model choice ---
# Groq aliases change over time, so prefer an env override with a safe
# default that is currently available to this account. If your account does
# not have access to the default, set GROQ_MODEL in .env to a model that is
# enabled for your Groq account.
DEFAULT_MODELS = [
    "qwen/qwen3.8-27b",
    "allam-2-7b",
    "openai/gpt-oss-20b",
]
MODEL = os.getenv("GROQ_MODEL") or DEFAULT_MODELS[0]
MODEL_CANDIDATES = [MODEL, *[m for m in DEFAULT_MODELS if m != MODEL]]

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# --- The extraction prompt ---
# Notice: we ask for JSON only, with explicit field names and a
# fallback value of null. This is "structured output via prompting"
# which is standard practice when an API doesn't support native
# function calling / JSON mode.
EXTRACTION_PROMPT = """
You are a KYC document analyst. Extract the following fields from the
provided text and return ONLY a valid JSON object — no explanation,
no markdown, no backticks.

Fields to extract:
- name        (string)
- dob         (string, normalize to YYYY-MM-DD format if possible)
- address     (string)
- occupation  (string or null if not present)
- income      (integer, annual amount in INR, or null if not present)

If a field is not mentioned in the text, set it to null.
Return only the JSON object.

Text to extract from:
{text}
"""


def extract_fields(text: str, source_label: str) -> dict:
    """
    Calls Groq with the extraction prompt and returns a parsed dict.

    source_label is just for logging — "application" or "id_document"
    — so you can tell which source caused a parsing error if one occurs.

    The try/except around json.loads is important: LLMs occasionally
    add a stray comment or trailing comma. Rather than crashing the
    whole pipeline on one bad case, we return an error dict and keep
    going — your eval script can flag these separately.
    """
    prompt = EXTRACTION_PROMPT.format(text=text)

    last_error = None
    response = None

    for model_name in MODEL_CANDIDATES:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,      # 0 = deterministic, critical for extraction
                                    # tasks where you want the same answer every
                                    # time, not creative variation
                max_tokens=300,     # extraction output is always short; this
                                    # saves tokens and speeds up the call
            )
            break
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            if "model_not_found" not in message and "does not exist" not in message and "do not have access" not in message:
                raise

    if response is None:
        raise last_error

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if the model added them despite instructions
    # (some models do this ~5% of the time regardless of what you ask)
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()

    try:
        parsed = json.loads(raw)
        parsed["_source"] = source_label   # tag so downstream knows origin
        parsed["_raw_llm_output"] = raw    # keep for debugging
        return parsed
    except json.JSONDecodeError as e:
        # Don't crash — return a structured error dict instead
        return {
            "_source": source_label,
            "_error": f"JSON parse failed: {e}",
            "_raw_llm_output": raw,
        }


def run_evidence_agent(case: dict) -> dict:
    """
    Main entry point. Takes one case dict (as loaded from cases.jsonl)
    and returns a dict with two extracted field sets.

    This is the function the LangGraph pipeline will call in week 3.
    Keeping it as a plain function (not a class) makes it easy to test
    in isolation and easy to wire into LangGraph as a node later.
    """
    app_fields = extract_fields(
        text=case["application_text"],
        source_label="application",
    )
    id_fields = extract_fields(
        text=case["id_document_text"],
        source_label="id_document",
    )

    return {
        "case_id": case["case_id"],
        "application_fields": app_fields,
        "id_document_fields": id_fields,
        # We pass the photo descriptor through untouched here —
        # the image agent will handle it separately in week 2
        "photo_descriptor": case["photo_descriptor"],
        # Ground truth is kept for eval but never shown to the
        # contradiction agent — it must reason from evidence only
        "ground_truth": {
            "label": case["label"],
            "contradiction_type": case["contradiction_type"],
        },
    }


# --- Quick test when you run this file directly ---
if __name__ == "__main__":
    import json
    from pathlib import Path

    cases_path = Path(__file__).parent.parent / "data" / "cases.jsonl"
    with open(cases_path) as f:
        cases = [json.loads(line) for line in f]

    # Test on one clean and one contradicted case
    test_cases = [
        next(c for c in cases if c["label"] == "clean"),
        next(c for c in cases if c["contradiction_type"] == "age_mismatch"),
    ]

    for case in test_cases:
        print(f"\n{'='*55}")
        print(f"Case ID : {case['case_id']}")
        print(f"Label   : {case['label']} ({case['contradiction_type']})")
        result = run_evidence_agent(case)
        print("\nExtracted from APPLICATION:")
        print(json.dumps(result["application_fields"], indent=2))
        print("\nExtracted from ID DOCUMENT:")
        print(json.dumps(result["id_document_fields"], indent=2))