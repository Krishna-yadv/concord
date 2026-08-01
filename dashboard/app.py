"""
Concord — Streamlit Dashboard (with real document upload)
Run with: streamlit run dashboard/app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Concord — KYC Risk Detection",
    page_icon="🔍",
    layout="wide",
)

# ── Cached resources ──────────────────────────────────────────────────
@st.cache_data
def load_benchmark():
    path = Path(__file__).parent.parent / "eval" / "benchmark_results.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None

@st.cache_resource
def load_pipeline():
    from pipeline.graph import build_pipeline
    return build_pipeline()

# ── Sample cases ──────────────────────────────────────────────────────
SAMPLE_CASES = {
    "Clean case": {
        "application_text": (
            "Name: Ria Rastogi\n"
            "Date of birth: 1979-02-03\n"
            "Current address: H.No. 19, Dara Road, Tumkur 441416\n"
            "Occupation: Teacher\n"
            "Declared annual income: INR 540,000\n"
            "Purpose of account: Savings account for salary deposits."
        ),
        "id_document_text": (
            "GOVERNMENT ID CARD\n"
            "Name: Ria Rastogi\n"
            "DOB: 03/02/1979\n"
            "Address: H.No. 19, Dara Road, Tumkur 441416\n"
            "ID No: AB123456"
        ),
        "apparent_age_min": 43, "apparent_age_max": 49, "face_confidence": 0.95,
    },
    "Age mismatch (fraud)": {
        "application_text": (
            "Name: Chatresh Pandya\n"
            "Date of birth: 1964-02-19\n"
            "Current address: 11/581, Dhawan Marg, Tumkur-198777\n"
            "Occupation: Sales Manager\n"
            "Declared annual income: INR 675,939\n"
            "Purpose of account: Business transactions."
        ),
        "id_document_text": (
            "GOVERNMENT ID CARD\n"
            "Name: Chatresh Pandya\n"
            "DOB: 21/01/1998\n"
            "Address: 11/581, Dhawan Marg, Tumkur-198777\n"
            "ID No: CD789012"
        ),
        "apparent_age_min": 58, "apparent_age_max": 64, "face_confidence": 0.91,
    },
    "Income/occupation mismatch": {
        "application_text": (
            "Name: Kamya Narula\n"
            "Date of birth: 1978-11-29\n"
            "Current address: 45, MG Road, Bengaluru 560001\n"
            "Occupation: Delivery Executive\n"
            "Declared annual income: INR 3,914,620\n"
            "Purpose of account: Investment account."
        ),
        "id_document_text": (
            "GOVERNMENT ID CARD\n"
            "Name: Kamya Narula\n"
            "DOB: 29/11/1978\n"
            "Address: 45, MG Road, Bengaluru 560001\n"
            "ID No: EF345678"
        ),
        "apparent_age_min": 44, "apparent_age_max": 50, "face_confidence": 0.93,
    },
}

# ── Header ────────────────────────────────────────────────────────────
st.title("🔍 Concord")
st.caption("Cross-Modal KYC Identity Fraud Detection System")
st.divider()

# ── Input mode toggle ─────────────────────────────────────────────────
input_mode = st.radio(
    "Input mode:",
    ["📝 Manual text / sample cases", "📄 Upload real documents"],
    horizontal=True,
)
st.divider()

# ── Layout ────────────────────────────────────────────────────────────
col_input, col_result = st.columns([1, 1], gap="large")

application_text = ""
id_document_text = ""
photo_descriptor = {"apparent_age_range": [25, 35], "tamper_signals": [], "face_match_confidence": 0.9}

with col_input:
    st.subheader("Input")

    # ── Mode 1: Manual / sample ───────────────────────────────────────
    if input_mode == "📝 Manual text / sample cases":
        sample_choice = st.selectbox(
            "Load a sample case:",
            ["— type manually —"] + list(SAMPLE_CASES.keys()),
        )
        sample = SAMPLE_CASES.get(sample_choice, {
            "application_text": "", "id_document_text": "",
            "apparent_age_min": 25, "apparent_age_max": 35, "face_confidence": 0.90,
        })

        application_text = st.text_area(
            "Application form text", value=sample["application_text"], height=180,
            placeholder="Name: ...\nDate of birth: ...\nCurrent address: ...\nOccupation: ...\nDeclared annual income: INR ...",
        )
        id_document_text = st.text_area(
            "ID document text", value=sample["id_document_text"], height=150,
            placeholder="GOVERNMENT ID CARD\nName: ...\nDOB: ...\nAddress: ...",
        )

        st.markdown("**Photo descriptor**")
        c1, c2 = st.columns(2)
        with c1:
            age_min = st.number_input("Apparent age min", 18, 90, value=sample["apparent_age_min"])
        with c2:
            age_max = st.number_input("Apparent age max", 18, 90, value=sample["apparent_age_max"])
        face_conf = st.slider("Face match confidence", 0.0, 1.0, value=sample["face_confidence"], step=0.01)
        photo_descriptor = {
            "apparent_age_range": [int(age_min), int(age_max)],
            "tamper_signals": [],
            "face_match_confidence": float(face_conf),
        }

    # ── Mode 2: Real document upload ──────────────────────────────────
    else:
        st.info("Upload real documents — Gemini Vision will extract the text automatically.")

        app_file = st.file_uploader(
            "Upload application form (PDF or image)",
            type=["pdf", "jpg", "jpeg", "png"],
            key="app_upload",
        )
        id_file = st.file_uploader(
            "Upload ID document (PDF or image)",
            type=["pdf", "jpg", "jpeg", "png"],
            key="id_upload",
        )
        photo_file = st.file_uploader(
            "Upload verification photo (optional — replaces sliders)",
            type=["jpg", "jpeg", "png"],
            key="photo_upload",
        )

        # Process uploaded files
        if app_file:
            with st.spinner("Reading application form..."):
                try:
                    from utils.document_reader import extract_text_from_document
                    application_text = extract_text_from_document(
                        app_file.read(), app_file.name, doc_type="application"
                    )
                    st.success("Application form read successfully")
                    with st.expander("View extracted text"):
                        st.text(application_text)
                except Exception as e:
                    st.error(f"Failed to read application: {e}")

        if id_file:
            with st.spinner("Reading ID document..."):
                try:
                    from utils.document_reader import extract_text_from_document
                    id_document_text = extract_text_from_document(
                        id_file.read(), id_file.name, doc_type="id_document"
                    )
                    st.success("ID document read successfully")
                    with st.expander("View extracted text"):
                        st.text(id_document_text)
                except Exception as e:
                    st.error(f"Failed to read ID document: {e}")

        if photo_file:
            with st.spinner("Analyzing verification photo..."):
                try:
                    from utils.document_reader import extract_photo_descriptor
                    photo_descriptor = extract_photo_descriptor(
                        photo_file.read(), photo_file.name
                    )
                    st.success(
                        f"Photo analyzed — apparent age: "
                        f"{photo_descriptor['apparent_age_range'][0]}–"
                        f"{photo_descriptor['apparent_age_range'][1]} years"
                    )
                except Exception as e:
                    st.error(f"Failed to analyze photo: {e}")
        else:
            # Fallback sliders if no photo uploaded
            st.markdown("**Photo descriptor (manual — or upload photo above)**")
            c1, c2 = st.columns(2)
            with c1:
                age_min = st.number_input("Apparent age min", 18, 90, value=25)
            with c2:
                age_max = st.number_input("Apparent age max", 18, 90, value=35)
            face_conf = st.slider("Face match confidence", 0.0, 1.0, value=0.90, step=0.01)
            photo_descriptor = {
                "apparent_age_range": [int(age_min), int(age_max)],
                "tamper_signals": [],
                "face_match_confidence": float(face_conf),
            }

    run_button = st.button("🔍 Run Analysis", type="primary", use_container_width=True)

# ── Results panel ─────────────────────────────────────────────────────
with col_result:
    st.subheader("Analysis Result")

    if not run_button:
        st.info("Fill in the input and click Run Analysis.")
    else:
        if not application_text.strip() or not id_document_text.strip():
            st.error("Both application text and ID document text are required.")
        else:
            with st.spinner("Running pipeline..."):
                try:
                    pipeline = load_pipeline()
                    state = pipeline.invoke({
                        "case_id": "dashboard_input",
                        "application_text": application_text,
                        "id_document_text": id_document_text,
                        "photo_descriptor": photo_descriptor,
                    })

                    verdict       = state.get("verdict", "clean")
                    risk_level    = state.get("risk_level", "low")
                    confidence    = state.get("confidence", 0.0)
                    explanation   = state.get("explanation", "")
                    contradictions = state.get("contradictions") or []
                    policies      = state.get("retrieved_policies") or []
                    manual_review = state.get("requires_manual_review", False)
                    app_fields    = state.get("application_fields") or {}
                    id_fields     = state.get("id_document_fields") or {}
                    image_result  = state.get("image_assessment") or {}
                    policy_basis  = state.get("policy_basis", "none")

                    if verdict == "blocked":
                        st.error(
                            f"🚫 INPUT BLOCKED — {state.get('guardrail_reason', 'guardrail triggered')}"
                        )
                        st.stop()

                    # Verdict badge
                    if verdict == "contradicted":
                        st.error(f"⚠️ CONTRADICTED — {risk_level.upper()} RISK")
                    else:
                        st.success("✅ CLEAN — LOW RISK")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Confidence", f"{confidence:.0%}")
                    m2.metric("Risk Level", risk_level.upper())
                    m3.metric("Manual Review", "Required" if manual_review else "Not needed")

                    st.divider()

                    # Contradictions
                    if contradictions:
                        st.markdown("**Contradictions detected:**")
                        for c in contradictions:
                            st.warning(
                                f"**{c['field'].replace('_', ' ').title()}** — "
                                f"Application says `{c['application_says']}`, "
                                f"ID says `{c['id_says']}`"
                            )
                    else:
                        st.markdown("**Contradictions:** None in text fields")

                    # Photo assessment
                    st.markdown("**Photo assessment:**")
                    photo_risk = image_result.get("overall_photo_risk", "low")
                    photo_reason = image_result.get("risk_reason", "No significant risk detected")
                    age_gap = image_result.get("age_gap_years", 0)
                    if photo_risk == "high":
                        st.warning(f"🖼️ High photo risk — {photo_reason} (age gap: {age_gap} yrs)")
                    elif photo_risk == "medium":
                        st.info(f"🖼️ Medium photo risk — {photo_reason}")
                    else:
                        st.success(f"🖼️ Low photo risk — {photo_reason}")

                    # Extracted fields
                    with st.expander("View extracted fields"):
                        fc1, fc2 = st.columns(2)
                        with fc1:
                            st.markdown("**Application:**")
                            for k, v in app_fields.items():
                                if not k.startswith("_") and v:
                                    st.text(f"{k}: {v}")
                        with fc2:
                            st.markdown("**ID document:**")
                            for k, v in id_fields.items():
                                if not k.startswith("_") and v:
                                    st.text(f"{k}: {v}")

                    # Policy rules
                    if policies:
                        with st.expander("View retrieved policy rules"):
                            for p in policies:
                                st.markdown(
                                    f"**[{p['rule_id']}]** ({p['severity']}) — "
                                    f"{p['rule_text'][:200]}..."
                                )

                    st.divider()
                    st.markdown("**Explanation:**")
                    st.write(explanation)

                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    st.exception(e)

# ── Benchmark section ─────────────────────────────────────────────────
st.divider()
st.subheader("📊 Benchmark Results")

benchmark = load_benchmark()
if benchmark:
    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric("Pipeline (with RAG)", f"{benchmark['baseline']['accuracy']:.1%}", "Accuracy")
        st.caption(f"P: {benchmark['baseline']['precision']:.1%} | R: {benchmark['baseline']['recall']:.1%} | F1: {benchmark['baseline']['f1']:.1%}")
    with b2:
        st.metric("Pipeline (no RAG)", f"{benchmark['ablation_no_rag']['accuracy']:.1%}", "Accuracy")
        st.caption(f"P: {benchmark['ablation_no_rag']['precision']:.1%} | R: {benchmark['ablation_no_rag']['recall']:.1%} | F1: {benchmark['ablation_no_rag']['f1']:.1%}")
    with b3:
        st.metric("Fine-tuned Qwen2.5-1.5B", f"{benchmark['finetuned']['accuracy']:.1%}", "Accuracy")
        st.caption(f"P: {benchmark['finetuned']['precision']:.1%} | R: {benchmark['finetuned']['recall']:.1%} | F1: {benchmark['finetuned']['f1']:.1%}")

    breakdown = benchmark.get("breakdown_baseline", {})
    if breakdown:
        st.markdown("**Accuracy by contradiction type:**")
        types = [k.replace("_", " ").title() for k in breakdown if k != "none"]
        accs  = [v["accuracy"] * 100 for k, v in breakdown.items() if k != "none"]
        fig = go.Figure(go.Bar(
            x=types, y=accs,
            marker_color=["#22c55e" if a == 100 else "#f59e0b" for a in accs],
            text=[f"{a:.0f}%" for a in accs], textposition="auto",
        ))
        fig.update_layout(
            yaxis=dict(range=[0, 110], title="Accuracy (%)"),
            xaxis_title="Contradiction Type", height=320,
            margin=dict(t=20, b=20),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Run eval/benchmark.py first to see benchmark results.")

st.caption("Concord — Cross-Modal KYC Identity Fraud Detection | LangGraph · Groq · Gemini · ChromaDB · PEFT/LoRA")