"""Passo 1 — baixar repo do HF e garantir tokenizer fast."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
from _common import FIXED_DIR, MODEL_ID, RAW_DIR, RESULTS_DIR


def hf_download() -> None:
    cmd = ["hf", "download", MODEL_ID, "--local-dir", str(RAW_DIR)]
    try:
        subprocess.run(cmd, check=True)
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=MODEL_ID, local_dir=str(RAW_DIR))


def materialize_fast(src: Path, dst: Path) -> None:
    from transformers import AutoTokenizer
    dst.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(src) if src.exists() else MODEL_ID)
    tok.save_pretrained(str(dst))


def main() -> int:
    if not RAW_DIR.exists() or not any(RAW_DIR.iterdir()):
        hf_download()

    fast_ok = (RAW_DIR / "tokenizer.json").exists()
    if not fast_ok:
        materialize_fast(RAW_DIR, FIXED_DIR)
        fast_ok = (FIXED_DIR / "tokenizer.json").exists()

    report = {
        "model_id": MODEL_ID,
        "fast_tokenizer_native": (RAW_DIR / "tokenizer.json").exists(),
        "fast_tokenizer_after_fix": (FIXED_DIR / "tokenizer.json").exists(),
    }
    (RESULTS_DIR / "01_download_and_inspect.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    return 0 if fast_ok else 2


if __name__ == "__main__":
    sys.exit(main())
