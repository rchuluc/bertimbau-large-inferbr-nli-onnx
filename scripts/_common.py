"""Constantes compartilhadas entre scripts do spike NLI."""
from __future__ import annotations
import os
from pathlib import Path

MODEL_ID = os.environ.get("MODEL_ID", "felipesfpaula/bertimbau-large-InferBr-NLI")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw" / MODEL_ID.replace("/", "__")
FIXED_DIR = ROOT / "raw" / (MODEL_ID.replace("/", "__") + "__fixed")
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIXTURES = ROOT / "fixtures" / "nli-pairs.json"

for d in (RAW_DIR.parent, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
