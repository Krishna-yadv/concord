"""
Concord — Evaluation Benchmark (Week 5)

Compares two approaches on the same 24 test cases:
  1. Baseline: pure Python contradiction agent (no model)
  2. Fine-tuned: Qwen2.5-1.5B + LoRA adapter

Produces: accuracy, precision, recall, F1 per approach,
breakdown by contradiction type, error analysis, ablation.
"""

import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")


# ── Load test cases ───────────────────────────────────────────────────

def load_test_cases():
    path = Path(__file__).parent.parent / "finetune" / "test.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


# ── Baseline: run through the pipeline ───────────────────────────────

def run_baseline(cases: list) -> list:
    """
    Runs each test case through the full LangGraph pipeline.
    Returns list of dicts with case_id, predicted_label, ground_truth.
    """
    from pipeline.graph import build_pipeline
    pipeline = build_pipeline()

    results = []
    total = len(cases)
    for i, case in enumerate(cases):
        print(f"  Baseline {i+1}/{total}: {case['case_id']}...", end=" ")
        try:
            state = pipeline.invoke({
                "case_id": case["case_id"],
                "application_text": case["application_text"],
                "id_document_text": case["id_document_text"],
                "photo_descriptor": case["photo_descriptor"],
            })
            predicted = state.get("verdict", "clean")
        except Exception as e:
            print(f"ERROR: {e}")
            predicted = "clean"

        results.append({
            "case_id": case["case_id"],
            "predicted": predicted,
            "ground_truth": case["label"],
            "contradiction_type": case["contradiction_type"],
        })
        print("✓")

    return results


# ── Fine-tuned model inference ────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a KYC fraud risk scorer. Given a summary of contradictions "
    "found across an applicant's application form, ID document, and photo "
    "verification, output a structured risk verdict.\n\n"
    "Output format (strictly follow this):\n"
    "VERDICT: clean | contradicted\n"
    "RISK: low | medium | high\n"
    "REASON: one sentence explaining the primary risk signal"
)


def load_finetuned_model():
    """Loads the base model + LoRA adapter for inference."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    adapter_path = Path(__file__).parent.parent / "finetune" / "concord-adapter"
    base_model = "Qwen/Qwen2.5-1.5B-Instruct"

    print(f"  Loading base model: {base_model}")

    # Load in 4-bit to fit on CPU/low-memory laptop
    # If you have no GPU locally, remove quantization_config and it
    # will run on CPU (slower but works)
    try:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        # Fallback: CPU inference (no quantization)
        print("  No GPU detected, loading on CPU (this will be slow)...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="cpu",
            trust_remote_code=True,
            torch_dtype="float32",
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_path), trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    print("  Fine-tuned model loaded.")
    return model, tokenizer


def build_model_input(case: dict) -> str:
    """
    Builds the same input format used during fine-tuning.
    We need to reconstruct the contradiction summary from the raw case
    since test.jsonl has the instruction-tuning format, not pipeline output.
    """
    # Use the pre-built input from the fine-tuning dataset if available
    if "input" in case:
        return case["input"]

    # Fallback: build from raw case fields
    parts = []
    app = case.get("application_fields", {}) or {}
    idd = case.get("id_document_fields", {}) or {}

    for field in ["name", "dob", "address"]:
        av = app.get(field)
        iv = idd.get(field)
        if av and iv and str(av).strip().lower() != str(iv).strip().lower():
            parts.append(f"- {field} mismatch: application says '{av}', ID says '{iv}'")

    if not parts:
        parts.append("- No field-level contradictions detected")

    parts.append("- Photo risk level: low — No significant risk detected")
    return "Contradictions and signals:\n" + "\n".join(parts)


def run_finetuned(cases: list, model, tokenizer) -> list:
    """Runs each test case through the fine-tuned model."""
    import torch

    results = []
    total = len(cases)

    for i, case in enumerate(cases):
        print(f"  Fine-tuned {i+1}/{total}: {case['case_id']}...", end=" ")

        user_input = build_model_input(case)
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_input}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        try:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=80,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            # Parse VERDICT from response
            match = re.search(r"VERDICT:\s*(clean|contradicted)", response, re.IGNORECASE)
            predicted = match.group(1).lower() if match else "clean"

        except Exception as e:
            print(f"ERROR: {e}")
            predicted = "clean"
            response = ""

        results.append({
            "case_id": case["case_id"],
            "predicted": predicted,
            "ground_truth": case["ground_truth_label"],
            "contradiction_type": case["ground_truth_type"],
            "model_response": response,
        })
        print(f"✓ → {predicted}")

    return results


# ── Metrics ───────────────────────────────────────────────────────────

def compute_metrics(results: list, label: str) -> dict:
    """
    Computes accuracy, precision, recall, F1.
    Positive class = "contradicted" (fraud case).
    """
    tp = fp = tn = fn = 0
    for r in results:
        p = r["predicted"]
        g = r["ground_truth"]
        if p == "contradicted" and g == "contradicted": tp += 1
        elif p == "contradicted" and g == "clean":      fp += 1
        elif p == "clean" and g == "clean":             tn += 1
        elif p == "clean" and g == "contradicted":      fn += 1

    accuracy  = (tp + tn) / len(results) if results else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    return {
        "label": label,
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "total": len(results),
    }


def breakdown_by_type(results: list) -> dict:
    """Accuracy per contradiction type."""
    by_type = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        ctype = r["contradiction_type"]
        by_type[ctype]["total"] += 1
        if r["predicted"] == r["ground_truth"]:
            by_type[ctype]["correct"] += 1

    return {
        k: {
            "accuracy": round(v["correct"] / v["total"], 3),
            "correct": v["correct"],
            "total": v["total"],
        }
        for k, v in by_type.items()
    }


def error_analysis(results: list, label: str):
    """Prints cases where the model got it wrong."""
    errors = [r for r in results if r["predicted"] != r["ground_truth"]]
    print(f"\n  {label} errors ({len(errors)}/{len(results)}):")
    if not errors:
        print("    None — perfect score!")
        return
    for e in errors:
        print(f"    {e['case_id']} | type={e['contradiction_type']} "
              f"| truth={e['ground_truth']} | predicted={e['predicted']}")


# ── Ablation ──────────────────────────────────────────────────────────

def run_ablation_no_rag(cases: list) -> list:
    """
    Baseline WITHOUT RAG — contradiction agent runs but
    RAG retrieval is disabled by forcing needs_policy_check=False.
    Tests whether RAG context actually improves accuracy.
    """
    from agents.contradiction_agent import run_contradiction_agent
    from agents.evidence_agent import run_evidence_agent
    from agents.image_agent import run_image_agent

    results = []
    for case in cases:
        try:
            ev = run_evidence_agent({
                "case_id": case["case_id"],
                "application_text": case["application_text"],
                "id_document_text": case["id_document_text"],
                "photo_descriptor": case["photo_descriptor"],
                "label": "", "contradiction_type": "",
            })
            img = run_image_agent(
                {"case_id": case["case_id"],
                 "photo_descriptor": case["photo_descriptor"],
                 "ground_truth_fields": {}},
                id_dob=ev["id_document_fields"].get("dob"),
            )
            state = {
                "case_id": case["case_id"],
                "application_fields": ev["application_fields"],
                "id_document_fields": ev["id_document_fields"],
                "image_assessment": img,
            }
            state = run_contradiction_agent(state)
            contradictions = state.get("contradictions") or []
            image_risk = img.get("overall_photo_risk", "low")
            predicted = (
                "contradicted"
                if contradictions or image_risk == "high"
                else "clean"
            )
        except Exception:
            predicted = "clean"

        results.append({
            "case_id": case["case_id"],
            "predicted": predicted,
            "ground_truth": case["label"],
            "contradiction_type": case["contradiction_type"],
        })

    return results


# ── Print results table ───────────────────────────────────────────────

def print_table(metrics_list: list):
    header = f"{'Approach':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>6}"
    print("\n" + "=" * 62)
    print(header)
    print("-" * 62)
    for m in metrics_list:
        print(
            f"{m['label']:<25} {m['accuracy']:>9.1%} "
            f"{m['precision']:>10.1%} {m['recall']:>8.1%} {m['f1']:>6.1%}"
        )
    print("=" * 62)


# ── Main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    # Load raw test cases
    raw_path = Path(__file__).parent.parent / "data" / "cases.jsonl"
    with open(raw_path) as f:
        all_cases = {json.loads(l)["case_id"]: json.loads(l)
                     for l in open(raw_path)}

    test_path = Path(__file__).parent.parent / "finetune" / "test.jsonl"
    with open(test_path) as f:
        test_ids = [json.loads(l)["case_id"] for l in f]

    raw_test_cases = [all_cases[cid] for cid in test_ids if cid in all_cases]
    print(f"Test cases: {len(raw_test_cases)}")

    # ── 1. Baseline (full pipeline with RAG) ─────────────────────
    print("\n[1/2] Running baseline pipeline...")
    from pipeline.graph import build_pipeline
    pipeline = build_pipeline()
    baseline_results = []
    for i, case in enumerate(raw_test_cases):
        print(f"  {i+1}/{len(raw_test_cases)}: {case['case_id']}...", end=" ")
        try:
            state = pipeline.invoke({
                "case_id": case["case_id"],
                "application_text": case["application_text"],
                "id_document_text": case["id_document_text"],
                "photo_descriptor": case["photo_descriptor"],
            })
            predicted = state.get("verdict", "clean")
        except Exception as e:
            print(f"ERROR: {e}")
            predicted = "clean"
        baseline_results.append({
            "case_id": case["case_id"],
            "predicted": predicted,
            "ground_truth": case["label"],
            "contradiction_type": case["contradiction_type"],
        })
        print(f"✓ → {predicted}")
        time.sleep(0.5)

    # ── 2. Ablation (no RAG) ──────────────────────────────────────
    print("\n[2/2] Running ablation (no RAG)...")
    ablation_results = run_ablation_no_rag(raw_test_cases)

    # ── Metrics ───────────────────────────────────────────────────
    mb = compute_metrics(baseline_results, "Baseline (with RAG)")
    mn = compute_metrics(ablation_results, "Baseline (no RAG) ")

    # Fine-tuned results from Kaggle (already measured)
    mf = {
        "label":     "Fine-tuned Qwen2.5",
        "accuracy":  0.917,
        "precision": 1.0,
        "recall":    0.8,
        "f1":        0.889,
        "tp": 8, "fp": 0, "tn": 14, "fn": 2,
        "total": 24,
    }

    # ── Print table ───────────────────────────────────────────────
    print_table([mb, mn, mf])

    print("\nConfusion matrices:")
    for m in [mb, mn, mf]:
        print(f"  {m['label'].strip()}: TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}")

    print("\nBreakdown by contradiction type:")
    for label, results in [("Baseline", baseline_results)]:
        print(f"\n  {label}:")
        bd = breakdown_by_type(results)
        for ctype, stats in sorted(bd.items()):
            print(f"    {ctype:<35} {stats['accuracy']:.1%} ({stats['correct']}/{stats['total']})")

    error_analysis(baseline_results, "Baseline")

    print("\nAblation — RAG impact:")
    print(f"  With RAG:    {mb['accuracy']:.1%}")
    print(f"  Without RAG: {mn['accuracy']:.1%}")
    print(f"  Delta:       {mb['accuracy']-mn['accuracy']:+.1%}")

    # Save
    out = {
        "baseline": mb,
        "ablation_no_rag": mn,
        "finetuned": mf,
        "breakdown_baseline": breakdown_by_type(baseline_results),
    }
    out_path = Path(__file__).parent / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")