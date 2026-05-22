"""Passo 2 — inspecionar arquitetura: NLI head? id2label compatível com zero-shot?

Transformers.js v3 `pipeline('zero-shot-classification')` espera id2label cuja
case-insensitive matching contenha 'entailment' / 'contradiction' / 'neutral'.
Se o checkpoint usa labels numéricos (0/1/2), patch o config antes de exportar.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from _common import MODEL_ID, RAW_DIR, RESULTS_DIR


# Ordem segundo o model card: 0=Contradiction, 1=Entailment, 2=Neutral
CANONICAL_ID2LABEL = {
    "0": "contradiction",
    "1": "entailment",
    "2": "neutral",
}


def main() -> int:
    from transformers import AutoConfig, AutoModelForSequenceClassification

    src = str(RAW_DIR if RAW_DIR.exists() else MODEL_ID)
    config = AutoConfig.from_pretrained(src)
    architectures = list(getattr(config, "architectures", []) or [])
    id2label = {str(k): v for k, v in dict(getattr(config, "id2label", {}) or {}).items()}

    model = AutoModelForSequenceClassification.from_pretrained(src)
    cls_name = type(model).__name__

    num_labels = int(getattr(config, "num_labels", 0))
    needs_label_patch = not all(
        any(canon in str(v).lower() for canon in ("entailment", "contradiction", "neutral"))
        for v in id2label.values()
    )

    report = {
        "model_id": MODEL_ID,
        "architectures": architectures,
        "model_class": cls_name,
        "id2label": id2label,
        "num_labels": num_labels,
        "needs_label_patch_for_zero_shot": needs_label_patch,
        "canonical_id2label_for_patch": CANONICAL_ID2LABEL,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (Path(RESULTS_DIR) / "02_inspect_arch.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )

    if num_labels != 3:
        print(f"[02] ERRO: esperado 3 labels (NLI), got {num_labels}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
