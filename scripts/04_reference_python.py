"""Passo 4 — gerar gabarito de referência (Python, fp32, sem ONNX).

NLI: pipeline('text-classification') aplicado em premise+hypothesis joint input.
Saída por par: { label, score }. Comparar argmax label com gabarito esperado.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from _common import FIXTURES, MODEL_ID, RAW_DIR, RESULTS_DIR

# id2label canônico (mesmo do 03_convert) — patcheamos no checkpoint copy.
CANONICAL_ID2LABEL = {
    0: "contradiction",
    1: "entailment",
    2: "neutral",
}


def main() -> int:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    src = str(RAW_DIR if RAW_DIR.exists() else MODEL_ID)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src)
    model.eval()

    pairs = json.loads(Path(FIXTURES).read_text())
    gabarito = []
    t0 = time.perf_counter()
    for p in pairs:
        enc = tok(
            p["premise"], p["hypothesis"],
            return_tensors="pt", truncation=True, padding="max_length", max_length=128,
        )
        with torch.no_grad():
            logits = model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).tolist()
            pred_id = int(torch.argmax(logits).item())
        gabarito.append({
            "premise": p["premise"],
            "hypothesis": p["hypothesis"],
            "expected": p["expected"],
            "predicted_id": pred_id,
            "predicted_label": CANONICAL_ID2LABEL[pred_id],
            "probs": {CANONICAL_ID2LABEL[i]: float(probs[i]) for i in range(3)},
            "correct": CANONICAL_ID2LABEL[pred_id] == p["expected"],
        })
    dt = time.perf_counter() - t0

    correct = sum(1 for x in gabarito if x["correct"])
    payload = {
        "model_id": MODEL_ID,
        "n_pairs": len(pairs),
        "total_seconds": dt,
        "avg_ms_per_pair": (dt / len(pairs)) * 1000,
        "accuracy": correct / len(pairs),
        "items": gabarito,
    }
    (Path(RESULTS_DIR) / "04_reference_python.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False)
    )
    print(f"[04] Python fp32 acc: {correct}/{len(pairs)} ({100*correct/len(pairs):.1f}%) — {payload['avg_ms_per_pair']:.0f} ms/par")
    return 0


if __name__ == "__main__":
    sys.exit(main())
