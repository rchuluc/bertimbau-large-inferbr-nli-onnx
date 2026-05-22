"""Passo 3 — converter HF → ONNX (fp32 + q8) no layout do Transformers.js v3.

Mudanças vs NER spike:
  • task = 'text-classification' (sequence classification, não token)
  • patch id2label se ainda for numérico — Transformers.js zero-shot pipeline
    procura 'entailment'/'contradiction'/'neutral' nos nomes das labels
"""
from __future__ import annotations
import json, shutil, sys, time
from pathlib import Path
from _common import FIXED_DIR, MODEL_ID, MODELS_DIR, RAW_DIR, RESULTS_DIR

OUT_DIR = MODELS_DIR / MODEL_ID
ONNX_DIR = OUT_DIR / "onnx"

CANONICAL_ID2LABEL = {
    "0": "contradiction",
    "1": "entailment",
    "2": "neutral",
}
CANONICAL_LABEL2ID = {v: int(k) for k, v in CANONICAL_ID2LABEL.items()}


def patch_config_id2label(src_dir: Path, dst_dir: Path) -> Path:
    """Copia src_dir → dst_dir patchando config.json com id2label canônico
    para o pipeline zero-shot do Transformers.js. Idempotente."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file():
            shutil.copy2(p, dst_dir / p.name)

    config_path = dst_dir / "config.json"
    cfg = json.loads(config_path.read_text())
    cfg["id2label"] = CANONICAL_ID2LABEL
    cfg["label2id"] = CANONICAL_LABEL2ID
    # garante que o num_labels segue 3
    cfg["num_labels"] = 3
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    return dst_dir


def export_fp32(src: Path, onnx_dir: Path) -> Path:
    from optimum.exporters.onnx import main_export

    onnx_dir.mkdir(parents=True, exist_ok=True)
    main_export(
        model_name_or_path=str(src),
        output=str(onnx_dir),
        task="text-classification",
        opset=14,
        framework="pt",
        do_validation=True,
        no_post_process=True,
    )
    onnx_file = onnx_dir / "model.onnx"
    if not onnx_file.exists():
        candidates = sorted(onnx_dir.glob("*.onnx"))
        candidates[0].rename(onnx_file)
    return onnx_file


def quantize_q8(fp32: Path, q8: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(
        model_input=str(fp32),
        model_output=str(q8),
        weight_type=QuantType.QUInt8,
    )
    return q8


def copy_tokenizer_and_config(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "config.json",
    ]:
        s = src_dir / fname
        if s.exists():
            shutil.copy2(s, out_dir / fname)


def main() -> int:
    if not RAW_DIR.exists():
        print(f"[03] ERRO: raw dir vazio: {RAW_DIR}. Rode 01 primeiro.")
        return 2

    # Fonte: prefere FIXED_DIR (tem tokenizer.json regerado); fallback RAW_DIR
    src_for_tokenizer = FIXED_DIR if (FIXED_DIR / "tokenizer.json").exists() else RAW_DIR
    # PATCHED_DIR symlinks safetensors + arquivos grandes (evita duplicar 1.3GB),
    # mas COPIA config.json para patchar id2label sem mutar RAW_DIR.
    PATCHED_DIR = RAW_DIR.parent / (RAW_DIR.name + "__patched")
    PATCHED_DIR.mkdir(parents=True, exist_ok=True)
    BIG_FILES = {"model.safetensors", "pytorch_model.bin", "tf_model.h5"}
    for p in RAW_DIR.iterdir():
        if not p.is_file():
            continue
        dst = PATCHED_DIR / p.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if p.name in BIG_FILES:
            dst.symlink_to(p.resolve())
        else:
            shutil.copy2(p, dst)
    if src_for_tokenizer != RAW_DIR:
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            s = src_for_tokenizer / fname
            if s.exists():
                shutil.copy2(s, PATCHED_DIR / fname)
    # Patch id2label
    cfg_path = PATCHED_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["id2label"] = CANONICAL_ID2LABEL
    cfg["label2id"] = CANONICAL_LABEL2ID
    cfg["num_labels"] = 3
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    t0 = time.perf_counter()
    fp32 = export_fp32(PATCHED_DIR, ONNX_DIR)
    t_fp32 = time.perf_counter() - t0

    q8 = ONNX_DIR / "model_quantized.onnx"
    t1 = time.perf_counter()
    quantize_q8(fp32, q8)
    t_q8 = time.perf_counter() - t1

    copy_tokenizer_and_config(PATCHED_DIR, OUT_DIR)

    report = {
        "fp32_bytes": fp32.stat().st_size,
        "q8_bytes": q8.stat().st_size,
        "export_seconds": t_fp32,
        "quantize_seconds": t_q8,
        "id2label_patched": CANONICAL_ID2LABEL,
    }
    (RESULTS_DIR / "03_convert.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
