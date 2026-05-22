// Uso: node scripts/05_parity_js.mjs [fp32|q8]
//
// Paridade JS (Transformers.js) vs gabarito Python fp32. Mede:
//   1. Paridade de label argmax (predicted_label vs Python)
//   2. Accuracy vs ground-truth (mesma métrica do gabarito)
//
// NLI direto via pipeline('text-classification'), top_k=null pra todas as probs.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    AutoTokenizer,
    AutoModelForSequenceClassification,
    env,
    softmax,
} from '@huggingface/transformers';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SPIKE_DIR = path.resolve(__dirname, '..');

const DTYPE = (process.argv[2] || 'fp32').toLowerCase();
const MODEL_ID = process.env.MODEL_ID || 'felipesfpaula/bertimbau-large-InferBr-NLI';
const GABARITO = path.join(SPIKE_DIR, 'results', '04_reference_python.json');
const OUT = path.join(SPIKE_DIR, 'results', `05_parity_${DTYPE}.json`);

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = path.join(SPIKE_DIR, 'models');

const gabarito = JSON.parse(fs.readFileSync(GABARITO, 'utf8'));
// pipeline('text-classification') ignora text_pair em Transformers.js v3.
// Carrega tokenizer + model direto e chama tokenizer(premise, hypothesis)
// que entende pair input via API HF padrão.
const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModelForSequenceClassification.from_pretrained(MODEL_ID, { dtype: DTYPE });
const id2label = model.config.id2label || { 0: 'contradiction', 1: 'entailment', 2: 'neutral' };

const report = {
  model_id: MODEL_ID, dtype: DTYPE, n_pairs: gabarito.items.length,
  per_item: [],
  parity_with_python: 0,
  accuracy_vs_ground_truth: 0,
};

const t0 = performance.now();
for (const item of gabarito.items) {
  // Tokenizer aceita pair input (premise, hypothesis) e gera input_ids
  // com [CLS] premise [SEP] hypothesis [SEP] + token_type_ids.
  const enc = await tokenizer(item.premise, {
    text_pair: item.hypothesis,
    truncation: true,
    padding: 'max_length',
    max_length: 128,
    return_tensors: 'pt',
  });
  const out = await model(enc);
  const logits = out.logits.data; // Float32Array [3]
  const probs = softmax(Array.from(logits));
  let argmaxId = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[argmaxId]) argmaxId = i;
  const predicted_label = String(id2label[argmaxId]).toLowerCase();

  const matches_python = predicted_label === item.predicted_label;
  const matches_truth = predicted_label === item.expected;
  if (matches_python) report.parity_with_python++;
  if (matches_truth) report.accuracy_vs_ground_truth++;

  report.per_item.push({
    premise: item.premise.slice(0, 50),
    hypothesis: item.hypothesis.slice(0, 50),
    expected: item.expected,
    py: item.predicted_label,
    js: predicted_label,
    matches_python,
    matches_truth,
  });
}
report.total_seconds = (performance.now() - t0) / 1000;
report.avg_ms_per_pair = (report.total_seconds * 1000) / report.n_pairs;
report.parity_pct = (100 * report.parity_with_python) / report.n_pairs;
report.accuracy_pct = (100 * report.accuracy_vs_ground_truth) / report.n_pairs;

fs.writeFileSync(OUT, JSON.stringify(report, null, 2));
console.log(
  `[05] ${DTYPE}: parity_py ${report.parity_with_python}/${report.n_pairs} ` +
    `(${report.parity_pct.toFixed(1)}%) — acc_truth ${report.accuracy_vs_ground_truth}/${report.n_pairs} ` +
    `(${report.accuracy_pct.toFixed(1)}%) — ${report.avg_ms_per_pair.toFixed(0)} ms/par`,
);

const gate = report.parity_pct >= 90 && report.avg_ms_per_pair < 500;
process.exit(gate ? 0 : 1);
