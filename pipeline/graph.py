"""
Concord — LangGraph Pipeline

Wires all agents into a stateful graph:

START
  ↓
guardrail_node      ← NEW: validates input before anything else
  ↓
[if input is safe]
  ↓
evidence_node
  ↓
image_node
  ↓
contradiction_node
  ↓
[conditional RAG]
  ↓
verdict_node
  ↓
END
"""

import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langgraph.graph import StateGraph, END
from pipeline.state import ConcordState
from agents.evidence_agent import run_evidence_agent
from agents.image_agent import run_image_agent
from agents.contradiction_agent import run_contradiction_agent, CONFIDENCE_THRESHOLD
from utils.guardrails import run_input_guardrails, run_field_guardrails


# ── Node functions ───────────────────────────────────────────────────
# Each node takes the full state, does one job, returns updated state.

def _blocked_state(state: ConcordState, reason: str) -> ConcordState:
    return {
        **state,
        "guardrail_passed": False,
        "guardrail_reason": reason,
        "verdict": "blocked",
        "risk_level": "high",
        "explanation": f"Input rejected by guardrails: {reason}",
        "requires_manual_review": True,
        "confidence": 0.0,
        "needs_policy_check": False,
        "contradictions": [],
        "retrieved_policies": [],
        "policy_basis": "guardrails",
    }


def guardrail_node(state: ConcordState) -> ConcordState:
    """Rejects unsafe input before any model call is made."""
    passed, reason = run_input_guardrails(
        state["application_text"],
        state["id_document_text"],
    )
    if not passed:
        return _blocked_state(state, reason)

    return {
        **state,
        "guardrail_passed": True,
        "guardrail_reason": "",
    }

def evidence_node(state: ConcordState) -> ConcordState:
    """Runs evidence extraction agent on application + ID text."""
    result = run_evidence_agent({
        "case_id": state["case_id"],
        "application_text": state["application_text"],
        "id_document_text": state["id_document_text"],
        "photo_descriptor": state["photo_descriptor"],
        "label": "",
        "contradiction_type": "",
    })
    return {
        **state,
        "application_fields": result["application_fields"],
        "id_document_fields": result["id_document_fields"],
    }


def image_node(state: ConcordState) -> ConcordState:
    """Runs image verification agent on photo descriptor."""
    case = {
        "case_id": state["case_id"],
        "photo_descriptor": state["photo_descriptor"],
        "ground_truth_fields": {},
    }
    id_dob = (state.get("id_document_fields") or {}).get("dob")
    result = run_image_agent(case, id_dob=id_dob)
    return {**state, "image_assessment": result}


def contradiction_node(state: ConcordState) -> ConcordState:
    """Compares fields, scores confidence, sets needs_policy_check."""
    passed, reason = run_field_guardrails(
        state.get("application_fields") or {},
        state.get("id_document_fields") or {},
    )
    if not passed:
        return _blocked_state(state, reason)

    return run_contradiction_agent(state)


def rag_node(state: ConcordState) -> ConcordState:
    """
    Triggered only when confidence < CONFIDENCE_THRESHOLD.
    Retrieves relevant policy rules and adds them to state.
    """
    from rag.policy_retriever import get_retriever
    retriever = get_retriever()

    contradictions = state.get("contradictions") or []
    image = state.get("image_assessment") or {}

    # Build query from what we found
    if contradictions:
        fields = [c["field"] for c in contradictions]
        query = f"mismatch in fields: {', '.join(fields)} between application and ID document"
    elif image.get("overall_photo_risk") in {"medium", "high"}:
        query = "photo apparent age does not match ID document date of birth"
    else:
        query = "KYC application risk assessment"

    policies = retriever.retrieve(query, n_results=3)
    return {**state, "retrieved_policies": policies}


def verdict_node(state: ConcordState) -> ConcordState:
    """
    Final node. Produces the verdict using all available evidence
    including retrieved policies if the RAG node ran.
    """
    if state.get("verdict") == "blocked":
        return state

    contradictions = state.get("contradictions") or []
    image = state.get("image_assessment") or {}
    policies = state.get("retrieved_policies") or []
    confidence = state.get("confidence", 0.5)

    # Determine verdict
    has_text_contradiction = len(contradictions) > 0
    has_photo_risk = image.get("overall_photo_risk") in {"medium", "high"}

    if has_text_contradiction or (has_photo_risk and confidence > 0.5):
        verdict = "contradicted"
        risk_level = "high" if confidence > 0.85 else "medium"
        requires_review = True
    else:
        verdict = "clean"
        risk_level = "low"
        requires_review = False

    # Build explanation
    parts = []
    for c in contradictions:
        parts.append(
            f"{c['field']} mismatch: application says '{c['application_says']}', "
            f"ID says '{c['id_says']}'"
        )
    if has_photo_risk:
        parts.append(f"photo risk: {image.get('risk_reason', 'elevated photo risk')}")
    if not parts:
        parts.append("No contradictions detected across all three modalities.")

    explanation = " | ".join(parts)

    # Policy basis — which rules applied
    policy_basis = (
        ", ".join(p["rule_id"] for p in policies) if policies else "none"
    )

    return {
        **state,
        "verdict": verdict,
        "risk_level": risk_level,
        "explanation": explanation,
        "requires_manual_review": requires_review,
        "policy_basis": policy_basis,
    }


# ── Conditional edge ─────────────────────────────────────────────────

def should_retrieve_policy(state: ConcordState) -> str:
    """
    Decides which node runs after contradiction_node.
    Returns "rag_node" or "verdict_node".
    """
    if state.get("needs_policy_check"):
        return "rag_node"
    return "verdict_node"


# ── Build the graph ──────────────────────────────────────────────────

def build_pipeline() -> StateGraph:
    graph = StateGraph(ConcordState)

    # Add nodes
    graph.add_node("guardrail_node", guardrail_node)
    graph.add_node("evidence_node", evidence_node)
    graph.add_node("image_node", image_node)
    graph.add_node("contradiction_node", contradiction_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("verdict_node", verdict_node)

    # Add edges
    graph.set_entry_point("guardrail_node")
    graph.add_conditional_edges(
        "guardrail_node",
        lambda s: "evidence_node" if s.get("guardrail_passed") else END,
        {
            "evidence_node": "evidence_node",
            END: END,
        },
    )
    graph.add_edge("evidence_node", "image_node")
    graph.add_edge("image_node", "contradiction_node")

    # Conditional branch — the agentic RAG decision point
    graph.add_conditional_edges(
        "contradiction_node",
        should_retrieve_policy,
        {
            "rag_node": "rag_node",
            "verdict_node": "verdict_node",
        },
    )

    graph.add_edge("rag_node", "verdict_node")
    graph.add_edge("verdict_node", END)

    return graph.compile()


# ── Test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path

    pipeline = build_pipeline()

    cases_path = Path(__file__).parent.parent / "data" / "cases.jsonl"
    with open(cases_path) as f:
        cases = [json.loads(line) for line in f]

    test_cases = [
        next(c for c in cases if c["label"] == "clean"),
        next(c for c in cases if c["contradiction_type"] == "age_mismatch"),
        next(c for c in cases if c["contradiction_type"] == "income_occupation_mismatch"),
    ]

    for case in test_cases:
        print(f"\n{'='*55}")
        print(f"Case         : {case['case_id']}")
        print(f"Ground truth : {case['label']} ({case['contradiction_type']})")

        initial_state = {
            "case_id": case["case_id"],
            "application_text": case["application_text"],
            "id_document_text": case["id_document_text"],
            "photo_descriptor": case["photo_descriptor"],
        }

        result = pipeline.invoke(initial_state)

        print(f"Verdict      : {result['verdict']}")
        print(f"Risk level   : {result['risk_level']}")
        print(f"Confidence   : {result['confidence']}")
        print(f"RAG used     : {bool(result.get('retrieved_policies'))}")
        print(f"Policy basis : {result.get('policy_basis')}")
        print(f"Explanation  : {result['explanation'][:120]}...")
        print(f"Manual review: {result['requires_manual_review']}")