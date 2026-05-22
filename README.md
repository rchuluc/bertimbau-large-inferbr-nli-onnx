# bertimbau-large-inferbr-nli-onnx — Conversion Pipeline

ONNX conversion (fp32 + dynamic int8) of [`felipesfpaula/bertimbau-large-InferBr-NLI`](https://huggingface.co/felipesfpaula/bertimbau-large-InferBr-NLI) for use with [Transformers.js](https://github.com/huggingface/transformers.js) (v3+).

Published model: **[rchuluc/bertimbau-large-inferbr-nli-onnx](https://huggingface.co/rchuluc/bertimbau-large-inferbr-nli-onnx)** on Hugging Face Hub.

## What this is

Reproducible 5-step pipeline that takes a Brazilian-Portuguese NLI model (`BertForSequenceClassification`, 3 classes) from a Hugging Face checkpoint and produces an ONNX bundle in the layout expected by Transformers.js v3, plus a parity gate that validates the JS-side output against a PyTorch reference.

```
HF checkpoint (PyTorch)
   │
   │  optimum.exporters.onnx.main_export   (task='text-classification')
   ▼
onnx/model.onnx (fp32)
   │
   │  onnxruntime.quantization.quantize_dynamic (QUInt8)
   ▼
onnx/model_quantized.onnx (int8)
   │
   │  patch config.json id2label → contradiction/entailment/neutral
   ▼
hf upload rchuluc/bertimbau-large-inferbr-nli-onnx
```

## Why

- The upstream `felipesfpaula/bertimbau-large-InferBr-NLI` ships PyTorch weights only — Transformers.js needs ONNX + `tokenizer.json`.
- Labels in the upstream `config.json` are generic (`LABEL_0/1/2`); the `zero-shot-classification` pipeline in Transformers.js looks for `entailment` / `contradiction` / `neutral` by substring match.
- q8 quantization brings the model from 1.34 GB (fp32) to 336 MB without measurable accuracy drop on the 12-pair control set.

## Reproduce

```bash
uv sync
pnpm install --ignore-workspace

uv run scripts/01_download_and_inspect.py    # download + verify tokenizer.json
uv run scripts/02_inspect_arch.py            # confirm NLI 3-class head
uv run scripts/03_convert.py                 # optimum export → fp32 → q8
uv run scripts/04_reference_python.py        # PyTorch gabarito on 12 NLI pairs

node scripts/05_parity_js.mjs q8             # JS parity check (gate: ≥90%)
```

Outputs (under `results/`):

```
01_download_and_inspect.json   # tokenizer.json native? regen needed?
02_inspect_arch.json           # architectures, id2label, num_labels
03_convert.json                # fp32/q8 sizes + export/quant timings
04_reference_python.json       # 12 NLI pairs with PyTorch predictions
05_parity_q8.json              # JS predictions + parity vs PyTorch
```

## Verified parity

12 PT-BR NLI control pairs (cultural / civic domain), reference = PyTorch fp32:

| stack | dtype | parity vs PyTorch | accuracy vs ground truth | latency (Node, CPU) |
|---|---|---|---|---|
| Transformers.js v3 + onnxruntime-node | q8 | **12/12 (100%)** | **12/12 (100%)** | 48 ms/pair |

Maximum absolute logit divergence reported by Optimum during export: `0.00011`.

## Layout uploaded to HF

```
config.json                 # id2label patched
tokenizer.json
tokenizer_config.json
special_tokens_map.json
vocab.txt
onnx/
  model.onnx                # fp32 — 1.34 GB
  model_quantized.onnx      # q8 — 336 MB
```

## Gotchas (documented during the spike)

- **`pipeline('text-classification')` in Transformers.js v3 ignores `text_pair`.** For NLI direct, drop to `AutoTokenizer` + `AutoModelForSequenceClassification` and call `tokenizer(premise, { text_pair: hypothesis })`. The `zero-shot-classification` pipeline is unaffected — it builds the pair internally.
- **Optimum copies the full repo to its output dir.** After `main_export`, the `onnx/` folder contains duplicates of `config.json`/`tokenizer.json`/etc. Strip them before uploading to HF (only `model.onnx` + `model_quantized.onnx` belong under `onnx/`).
- **Patch `config.json` on a copy, not in place.** Use symlinks for the big weight files (`model.safetensors`) to avoid duplicating ~1.3 GB.
- **`id2label` patch is mandatory** for Transformers.js zero-shot pipeline to identify the entailment class. Upstream `LABEL_0/1/2` won't be recognized.

## Credits

- Upstream model: [Felipe S. F. Paula](https://huggingface.co/felipesfpaula) — [`bertimbau-large-InferBr-NLI`](https://huggingface.co/felipesfpaula/bertimbau-large-InferBr-NLI)
- Base model: [NeuralMind AI](https://github.com/neuralmind-ai/portuguese-bert) — BERTimbau-large
- Dataset: InferBR (PT-BR NLI)
- Sibling repo (NER variant): [`rchuluc/bertimbau-large-ner-total-onnx`](https://github.com/rchuluc/bertimbau-large-ner-total-onnx)

License: MIT (inherited from upstream).
