"""
Concord — Pipeline State Definition

WHAT THIS FILE IS:
Defines the TypedDict that represents the shared state flowing
through the entire LangGraph pipeline.

WHY TYPEDDICT AND NOT A PLAIN DICT:
TypedDict gives you two things a plain dict doesn't:
  1. Every field is named and typed — Python will catch typos
     at development time, not at runtime during a demo
  2. LangGraph reads this definition to understand what fields
     each node is allowed to read and write

Think of this as the formal contract between all your agents.
If the evidence agent writes 'application_fields', the
contradiction agent knows exactly what key to read — because
both are working from this same definition.

INTERVIEW TALKING POINT:
"I used a TypedDict state definition so the pipeline has a
single source of truth for data flow. Any field that passes
between agents is defined here — which makes debugging easy
because you always know exactly what each node received and
what it produced."

HOW TO READ THIS FILE:
Each field has a comment explaining:
- Which node writes it
- Which nodes read it
- What it contains
"""

from typing import Optional, TypedDict


class ConcordState(TypedDict):
    """
    The single shared state dict that flows through every node
    in the Concord LangGraph pipeline.

    Populated progressively — early nodes write their fields,
    later nodes read them. Fields not yet written are None.
    """

    # ── Input ──────────────────────────────────────────────
    # Written by: the caller (your test script or dashboard)
    # Read by: all nodes
    case_id: str
    application_text: str
    id_document_text: str
    photo_descriptor: dict

    # ── Evidence Node output ────────────────────────────────
    # Written by: evidence_node
    # Read by: contradiction_node
    application_fields: Optional[dict]
    id_document_fields: Optional[dict]

    # ── Image Node output ───────────────────────────────────
    # Written by: image_node
    # Read by: contradiction_node, verdict_node
    image_assessment: Optional[dict]

    # ── Contradiction Node output ───────────────────────────
    # Written by: contradiction_node
    # Read by: conditional edge (decides next node),
    #          rag_node, verdict_node
    contradictions: Optional[list]      # list of field-level mismatches found
    confidence: Optional[float]         # 0.0 to 1.0 — how sure are we?
    needs_policy_check: Optional[bool]  # True = go to RAG node next
                                        # False = go straight to verdict

    # ── RAG Node output ─────────────────────────────────────
    # Written by: rag_node (only runs on low-confidence cases)
    # Read by: contradiction_node (second pass), verdict_node
    retrieved_policies: Optional[list]  # relevant policy rules fetched

    # ── Verdict Node output ─────────────────────────────────
    # Written by: verdict_node (final node)
    # Read by: your dashboard, eval benchmark
    verdict: Optional[str]              # "clean" or "contradicted"
    risk_level: Optional[str]           # "low", "medium", "high"
    explanation: Optional[str]          # human-readable reason for verdict
    requires_manual_review: Optional[bool]
    policy_basis: Optional[str]         # which rule(s) backed the verdict

    # ── Guardrail output ───────────────────────────────────
    # Written by: guardrail_node or contradiction_node on rejection
    # Read by: dashboard, eval benchmark
    guardrail_passed: Optional[bool]
    guardrail_reason: Optional[str]