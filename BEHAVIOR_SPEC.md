# Behavior Spec

## As currently implemented (MVP)

> Given one closed-book medical exam question — a 4-option multiple-choice question or a yes/no/maybe evidence question — the model returns exactly one valid JSON object matching `{"answer": <letter or yes/no/maybe>}`, with no prose, hedging, or extra keys, and the selected answer must match the correct gold label for that question.

This is what `eval/qa_judge.py` actually scores (`spec_adherence` = format half of this sentence, `robustness` = correctness half), and what `finetune/train_qlora.py` is fine-tuned toward.

## Why this is probably the wrong spec

The assignment's Core Challenge asks for a narrow *behavior* — a rule about **how** the model responds, reliably, regardless of topic — not whether it **knows** the right answer. This spec smuggles a knowledge/capability test (get the multiple-choice question right) in under behavior-spec language. Two concrete problems:

1. **It's a capability benchmark, not a behavior.** "The answer must be factually correct" is graded on medical knowledge spanning cardiology, pharmacology, pediatrics, evidence interpretation, etc. — exactly the "broad domain, diffuse data" and "trivia accuracy" patterns the assignment explicitly rules out. A narrow behavior spec should be checkable by a stranger without medical expertise; this one isn't.
2. **The training data doesn't teach a habit.** We fine-tuned on the official MedQA train split — a broad public exam bank, not a distilled dataset built around one consistent behavioral pattern. The assignment's "the dataset is the deliverable" premise assumes the data is generated/filtered specifically to instill the target behavior; ours wasn't.

A corrected spec would isolate one of the two concrete, already-proven-to-survive-prompting failure modes found in `PROMPT_CEILING_ABLATION.md` — e.g. evidence-hedging calibration on PubMedQA-style questions ("never default to 'maybe' unless the source is genuinely mixed") — and pair it with a purpose-built, teacher-distilled training set targeting only that habit, across any topic. That rework is scoped but not yet started.
