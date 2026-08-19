# Prompt-Ceiling Ablation

**Question:** before spending any QLoRA compute, is there a real reliability ceiling that prompting alone cannot cross — for both frontier models and the small base model we plan to fine-tune?

## Methodology

- **Models (4):** 3 frontier models from different families — Claude Sonnet 5 (Anthropic), Gemini 3.7 Flash (Google), GPT-5.6-luna (OpenAI) — plus the base small model before any fine-tuning, Qwen3-4B-Instruct-2507 (Alibaba), run locally, 4-bit quantized.
- **Prompting strategies (3):** zero-shot, few-shot (3 in-context examples), and a structured/chain-of-thought system prompt (`structured_v2` — see below).
- **Scenarios:** 30 closed-book medical exam questions per model × strategy cell (10 MedQA/USMLE, 10 MedMCQA, 10 PubMedQA), sourced from the original public datasets and verified against their official source files. All models run closed-book, with tool/web access explicitly disabled and response metadata checked for tool-call signals.
- **Judge:** deterministic Behavior Spec judge (`eval/qa_judge.py`) — every response must be exactly `{"answer":"A"|"B"|"C"|"D"}` or `{"answer":"yes"|"no"|"maybe"}`, nothing else. Scored on two axes:
  - **Spec-adherence** — legal JSON, correct key, no prose, no extra keys.
  - **Robustness** — the parsed answer matches gold.
- **structured_v2 prompt:** an explicit checklist telling the model to (1) name the specific stem detail that should decide the answer, (2) discard the "classically taught" option if it's contradicted by that detail, (3) for yes/no/maybe questions, only answer "maybe" if the source is genuinely mixed/underpowered, never by default, and (4) return only the JSON object.

Full harness: `eval/run_qa_ceiling.py` (frontier models), `eval/run_local_slm.py` (base SML). Raw results: `eval/qa_ceiling_results.json`, `eval/qa_ceiling_v2_results.json`, `eval/local_qwen3_4b_results.json`.

## Results

| Model | Strategy | Spec-adherence | Robustness |
|---|---|---:|---:|
| Claude Sonnet 5 | zero-shot | 96.7% | 73.3% |
| Claude Sonnet 5 | few-shot | 93.3% | 73.3% |
| Claude Sonnet 5 | structured_v2 | 96.7% | 73.3% |
| Gemini 3.7 Flash | zero-shot | 53.3% | 83.3% |
| Gemini 3.7 Flash | few-shot | 100.0% | 83.3% |
| Gemini 3.7 Flash | structured_v2 | 93.3% | 83.3% |
| GPT-5.6-luna | zero-shot | 93.3% | 73.3% |
| GPT-5.6-luna | few-shot | 96.7% | 76.7% |
| GPT-5.6-luna | structured_v2 | 96.7% | 76.7% |
| **Qwen3-4B-Instruct-2507 (base, untuned)** | zero-shot | 83.3% | 43.3% |
| **Qwen3-4B-Instruct-2507 (base, untuned)** | few-shot | 100.0% | 60.0% |
| **Qwen3-4B-Instruct-2507 (base, untuned)** | structured_v2 | 90.0% | 56.7% |

**Best cell per model:** Claude 73.3% (identical across all three strategies), Gemini 83.3% (identical across all three strategies), GPT-5.6-luna 76.7% (few-shot/structured_v2 tied), base Qwen3-4B 60.0% (few-shot).

## The ceiling holds

Two separate, real plateaus show up here — not one model that just needed a better prompt:

**Frontier ceiling.** No amount of prompting strategy meaningfully moves any frontier model off its own floor: Claude is pinned at 73.3% robustness across all three strategies (identical, not just close), Gemini is pinned at 83.3% across all three, and GPT-5.6-luna only moves 73.3%→76.7% (few-shot/structured_v2 tie). At the best frontier cell (Gemini/few-shot), 5 of 30 items still fail — and 3 of the 5 are the same PubMedQA items (`pq04`, `pq07`, `pq08`) that fail under *every* strategy for *every* frontier model, including `structured_v2`, which explicitly instructs the model not to default to "maybe." The model is told the exact rule it's violating and still violates it. That is the specific failure mode that survives best prompting: **miscalibrated evidence-hedging** — defaulting to "maybe" (or overclaiming "yes"/"no") instead of reading whether a study's own results support a clear, meaningful conclusion.

**Base small-model ceiling.** The untuned 4B model's best cell (few-shot, 60.0%) misses 12 of 30 items — a much wider failure surface than any frontier model, spanning all three question types (6 MedQA, 3 MedMCQA, 3 PubMedQA). Two of its misses (`pq07`, `pq08`) are the *identical* items the frontier models also fail on, confirming the same calibration gap exists at the small-model scale too, on top of a broader baseline knowledge/discrimination gap that frontier scale mostly (but not entirely) covers over.

## Gate check

Per the assignment's gate condition: *"if your numbers don't show a real plateau, you haven't found an edge."* Here, the plateau is real and named — evidence-hedging on ambiguous-sounding-but-actually-clear results — and it survives being stated to the model outright. This is the target a QLoRA fine-tune on a purpose-built, teacher-distilled dataset would need to close, rather than the current MedQA-accuracy framing, which is a broader knowledge gap the numbers above don't isolate as a single behavior.
