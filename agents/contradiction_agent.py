"""
Concord — Contradiction Agent

WHAT THIS AGENT DOES:
Compares the outputs of the evidence agent and image agent to find
contradictions across three modalities (application text, ID document,
photo), then produces:
  1. A list of specific field-level contradictions found
  2. A confidence score (how certain we are about the verdict)
  3. A decision: does this case need policy grounding (RAG) or not?

WHY CONFIDENCE SCORING EXISTS:
Not all contradictions are equal. A 34-year DOB gap is obviously
fraud — high confidence, no need to check policy. A 2-character
name variation might be a nickname or a transliteration difference
— low confidence, we should check what the policy actually says
before flagging it. The confidence score drives this branching.

WHY NO LLM IN THIS AGENT:
The comparison logic here is deterministic — we're comparing
specific field values, not interpreting free text. Using an LLM
for deterministic comparisons would add latency, cost, and
unpredictability where none is needed.

This is an important architectural decision:
"Use LLMs where you need language understanding.
 Use Python where you need deterministic logic."

INTERVIEW TALKING POINT:
"The contradiction agent uses pure Python for field comparison —
no LLM involved. I only call an LLM when I genuinely need language
understanding, like extraction or policy interpretation. Using an
LLM for string comparison would be adding complexity with no benefit,
and it would make the comparison step non-deterministic."
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from pipeline.state import ConcordState


# ── Confidence thresholds ────────────────────────────────────────────
# Below this score → trigger RAG retrieval before giving a verdict
# Above this score → confident enough to go straight to verdict
CONFIDENCE_THRESHOLD = 0.75

# ── Severity weights ─────────────────────────────────────────────────
# How much each type of mismatch reduces our confidence that
# a simple comparison is sufficient (i.e. pushes us toward RAG)
# High weight = clear, obvious signal = HIGH confidence = no RAG needed
# Low weight = ambiguous signal = LOW confidence = RAG needed

FIELD_SEVERITY = {
    "dob":     0.95,   # DOB mismatch is almost always real fraud
    "name":    0.60,   # name mismatch could be nickname/typo — ambiguous
    "address": 0.85,   # address mismatch is usually significant
}

PHOTO_RISK_SEVERITY = {
    "high":   0.95,   # major photo discrepancy = high confidence signal
    "medium": 0.55,   # borderline photo risk = ambiguous, check policy
    "low":    0.10,   # low photo risk = not a contradiction signal
}


def _compare_text_fields(
    app_fields: dict,
    id_fields: dict,
) -> list[dict]:
    """
    Compares application fields against ID document fields.
    Returns a list of contradiction dicts for any mismatches found.

    Only compares fields where BOTH sources have a non-null value.
    If one source doesn't have a field (e.g. ID doesn't carry income),
    we can't call it a contradiction — we just skip it.

    WHY THIS MATTERS:
    Comparing against null would produce false positives on every case
    since IDs don't carry occupation or income. False positives destroy
    your precision metric in the benchmark — an interviewer will ask
    how you handled this.
    """
    contradictions = []

    for field in ["name", "dob", "address"]:
        app_val = app_fields.get(field)
        id_val = id_fields.get(field)

        # Skip if either source doesn't have this field
        if not app_val or not id_val:
            continue

        # Normalize before comparing — strip whitespace, lowercase
        # This avoids flagging "Mumbai" vs "mumbai" as a contradiction
        app_normalized = str(app_val).strip().lower()
        id_normalized = str(id_val).strip().lower()

        if app_normalized != id_normalized:
            contradictions.append({
                "field": field,
                "application_says": app_val,
                "id_says": id_val,
                "severity": FIELD_SEVERITY.get(field, 0.7),
            })

    return contradictions


def _compare_income_occupation(app_fields: dict) -> list[dict]:
    """
    Checks if declared income is plausible for the stated occupation.
    This is an intra-source check (application vs itself) rather than
    cross-source — a different kind of contradiction.

    Uses rough income bands matching our data generator's logic.
    """
    occupation = app_fields.get("occupation")
    income = app_fields.get("income")

    if not occupation or not income:
        return []

    occupation_lower = str(occupation).lower()

    # Low-income occupations with suspiciously high declared income
    low_income_keywords = [
        "delivery", "retail", "security", "data entry", "clerk", "associate"
    ]
    is_low_occupation = any(kw in occupation_lower for kw in low_income_keywords)

    # INR 800,000 = rough 95th percentile for low-income occupations
    if is_low_occupation and income > 800000:
        return [{
            "field": "income_occupation",
            "application_says": f"{occupation} earning INR {income:,}",
            "id_says": "N/A (intra-source check)",
            "severity": 0.75,
        }]

    return []


def _score_confidence(
    text_contradictions: list[dict],
    income_contradictions: list[dict],
    image_assessment: dict,
) -> tuple[float, bool]:
    """
    Produces a confidence score and a needs_policy_check flag.

    LOGIC:
    - No contradictions of any kind → high confidence it's clean (0.95)
    - Clear, high-severity contradictions → high confidence it's fraud (0.90+)
    - Borderline signals → low confidence → needs policy check

    Returns:
        confidence (float): 0.0 to 1.0
        needs_policy_check (bool): True if confidence < CONFIDENCE_THRESHOLD
    """
    all_contradictions = text_contradictions + income_contradictions

    # Case 1: No text/income contradictions at all
    if not all_contradictions:
        photo_risk = image_assessment.get("overall_photo_risk", "low")
        photo_severity = PHOTO_RISK_SEVERITY.get(photo_risk, 0.1)

        if photo_risk == "low":
            # Clean on all fronts — high confidence it's clean
            return 0.95, False
        elif photo_risk == "medium":
            # Only a medium photo signal — ambiguous, check policy
            return 0.50, True
        else:
            # High photo risk despite clean text — unusual, check policy
            return 0.60, True

    # Case 2: Contradictions found — score based on their severity
    # Higher severity = more obvious = higher confidence in fraud verdict
    max_severity = max(c["severity"] for c in all_contradictions)
    num_contradictions = len(all_contradictions)

    # Multiple contradictions boost confidence further
    confidence = max_severity
    if num_contradictions > 1:
        confidence = min(0.99, confidence + 0.05 * (num_contradictions - 1))

    # Photo risk can boost confidence if it corroborates text findings
    photo_risk = image_assessment.get("overall_photo_risk", "low")
    if photo_risk == "high" and all_contradictions:
        confidence = min(0.99, confidence + 0.05)

    needs_policy_check = confidence < CONFIDENCE_THRESHOLD
    return round(confidence, 3), needs_policy_check


def run_contradiction_agent(state: ConcordState) -> ConcordState:
    """
    Main entry point — called as a LangGraph node in week 3.

    Takes the current pipeline state (after evidence + image nodes),
    runs all comparisons, and returns an updated state with:
      - contradictions list
      - confidence score
      - needs_policy_check flag

    This function is also called a SECOND TIME after the RAG node
    (if triggered), with retrieved_policies now populated in the state.
    On the second pass, the same comparison logic runs but the verdict
    node will have policy context to work with.
    """
    app_fields = state.get("application_fields", {}) or {}
    id_fields = state.get("id_document_fields", {}) or {}
    image_assessment = state.get("image_assessment", {}) or {}

    # Run all comparisons
    text_contradictions = _compare_text_fields(app_fields, id_fields)
    income_contradictions = _compare_income_occupation(app_fields)
    all_contradictions = text_contradictions + income_contradictions

    # Score confidence
    confidence, needs_policy_check = _score_confidence(
        text_contradictions,
        income_contradictions,
        image_assessment,
    )

    # Update and return state
    return {
        **state,
        "contradictions": all_contradictions,
        "confidence": confidence,
        "needs_policy_check": needs_policy_check,
    }


# ── Quick test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate what the state looks like after evidence + image nodes
    test_state_clean = {
        "case_id": "test_clean",
        "application_fields": {
            "name": "Ria Rastogi", "dob": "1979-02-03",
            "address": "H.No. 19, Dara Road, Tumkur 441416",
            "occupation": "Teacher", "income": 540000,
        },
        "id_document_fields": {
            "name": "Ria Rastogi", "dob": "1979-02-03",
            "address": "H.No. 19, Dara Road, Tumkur 441416",
        },
        "image_assessment": {"overall_photo_risk": "low"},
    }

    test_state_fraud = {
        "case_id": "test_fraud",
        "application_fields": {
            "name": "Chatresh Pandya", "dob": "1964-02-19",
            "address": "11/581, Dhawan Marg, Tumkur-198777",
            "occupation": "Delivery Executive", "income": 3900000,
        },
        "id_document_fields": {
            "name": "Chatresh Pandya", "dob": "1998-01-21",
            "address": "11/581, Dhawan Marg, Tumkur-198777",
        },
        "image_assessment": {"overall_photo_risk": "high"},
    }

    for state in [test_state_clean, test_state_fraud]:
        result = run_contradiction_agent(state)
        print(f"\nCase: {state['case_id']}")
        print(f"Contradictions : {result['contradictions']}")
        print(f"Confidence     : {result['confidence']}")
        print(f"Needs RAG      : {result['needs_policy_check']}")