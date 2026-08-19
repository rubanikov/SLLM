"""QLoRA fine-tune Qwen3-4B-Instruct-2507 on the official MedQA train split.

Uses the exact same Behavior Spec / prompt (ZERO_SHOT) as the closed-book eval
so the fine-tune is learning to answer in the same format we test against.
Trains on a random subset of a given size, for the train-size ablation.

Tracks training loss, validation loss, validation accuracy (exact-match on the
parsed answer letter), and validation macro-F1 every epoch against a held-out
slice of the official MedQA dev split (never used for training or for the
30-item closed-book test set). Saves a checkpoint every epoch plus the full
metric history, so a later pass can tell whether more epochs would still help.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import traceback
from pathlib import Path

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from mlflow_tracking import init_tracking  # noqa: E402
from qa_judge import parse_output  # noqa: E402
from run_qa_ceiling import ZERO_SHOT, render_question  # noqa: E402

BASE_REPO = "Qwen/Qwen3-4B-Instruct-2507"
TRAIN_FILE = ROOT / "data/medqa_original/US/4_options/phrases_no_exclude_train.jsonl"
DEV_FILE = ROOT / "data/medqa_original/US/4_options/phrases_no_exclude_dev.jsonl"
LETTERS = ["A", "B", "C", "D"]


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            items.append({"question": row["question"], "options": row["options"], "gold": row["answer_idx"]})
    return items


def to_messages(item: dict) -> list[dict]:
    fake = {"type": "mc4", "question": item["question"], "options": item["options"]}
    return [
        {"role": "system", "content": ZERO_SHOT},
        {"role": "user", "content": render_question(fake)},
        {"role": "assistant", "content": json.dumps({"answer": item["gold"]})},
    ]


class GenerationEvalCallback(TrainerCallback):
    """Answer-level validation accuracy/F1 via actual generation, not teacher-forced logits.

    SFTTrainer's internal loss path reshapes logits in ways that don't play well
    with a custom compute_metrics/preprocess_logits_for_metrics hook (it handed
    preprocess_logits_for_metrics something that wasn't full-shaped logits at
    all). Generating explicitly and parsing with the same qa_judge used
    everywhere else in this project sidesteps that entirely, and matches how
    every other eval in this project actually measures correctness. Validation
    *loss* still comes from SFTTrainer's own eval loop (unaffected by this).
    """

    def __init__(self, tokenizer, val_items: list[dict], max_examples: int = 60):
        self.tokenizer = tokenizer
        self.val_items = val_items[:max_examples]
        self.records: list[dict] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        was_training = model.training
        model.eval()
        golds: list[str] = []
        preds: list[str] = []
        for item in self.val_items:
            messages = [
                {"role": "system", "content": ZERO_SHOT},
                {"role": "user", "content": render_question({"type": "mc4", **item})},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=32, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
                )
            text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            parsed = parse_output(text, "mc4")
            preds.append(parsed["answer"] if parsed else "?")
            golds.append(item["gold"])
        if was_training:
            model.train()

        accuracy = sum(g == p for g, p in zip(golds, preds)) / max(len(golds), 1)
        f1_macro = f1_score(golds, preds, labels=LETTERS, average="macro", zero_division=0)
        record = {
            "epoch": state.epoch,
            "step": state.global_step,
            "val_answer_accuracy": accuracy,
            "val_answer_f1_macro": f1_macro,
            "n": len(golds),
        }
        self.records.append(record)
        print(f"[val@epoch {state.epoch:.2f}] accuracy={accuracy:.3f} f1_macro={f1_macro:.3f} (n={len(golds)})")
        if mlflow.active_run():
            mlflow.log_metrics(
                {"val_answer_accuracy": accuracy, "val_answer_f1_macro": f1_macro},
                step=state.global_step,
            )


class MlflowStepLogger(TrainerCallback):
    """Mirrors the Trainer's own logging_steps output (train loss, eval_loss,
    learning_rate) into MLflow as step-indexed metrics, so the standard
    training/eval loss curves show up in the dashboard without touching
    SFTTrainer's internals."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not mlflow.active_run():
            return
        numeric = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        if numeric:
            mlflow.log_metrics(numeric, step=state.global_step)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, required=True)
    parser.add_argument("--val-size", type=int, default=300, help="Examples used for teacher-forced eval loss")
    parser.add_argument(
        "--val-gen-size", type=int, default=60, help="Examples used for generation-based accuracy/F1 (slower)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    init_tracking()
    run = mlflow.start_run(run_name=f"medqa-{args.train_size}-e{args.epochs}", log_system_metrics=True)
    mlflow.log_params(
        {
            "train_size": args.train_size,
            "val_size": args.val_size,
            "val_gen_size": args.val_gen_size,
            "seed": args.seed,
            "epochs": args.epochs,
            "base_model": BASE_REPO,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 2e-4,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 8,
            "max_length": 1152,
        }
    )
    mlflow.set_tags({"dataset_size": str(args.train_size), "out_dir": str(args.out_dir)})

    train_items = load_items(TRAIN_FILE)
    rng = random.Random(args.seed)
    rng.shuffle(train_items)
    train_subset = train_items[: args.train_size]
    if len(train_subset) < args.train_size:
        raise SystemExit(f"Requested {args.train_size} but only {len(train_subset)} train items available")

    dev_items = load_items(DEV_FILE)
    rng_val = random.Random(12345)  # fixed, independent of train seed/order
    rng_val.shuffle(dev_items)
    val_subset = dev_items[: args.val_size]

    train_ds = Dataset.from_list([{"messages": to_messages(it)} for it in train_subset])
    val_ds = Dataset.from_list([{"messages": to_messages(it)} for it in val_subset])
    print(f"Training on {len(train_ds)} examples, validating on {len(val_ds)} dev examples -> {args.out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_REPO)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(BASE_REPO, quantization_config=quant_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    sft_config = SFTConfig(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None,
        report_to=[],
        max_length=1152,
        assistant_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        batch_eval_metrics=False,
    )

    gen_callback = GenerationEvalCallback(tokenizer, val_subset, max_examples=args.val_gen_size)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=[gen_callback, MlflowStepLogger()],
    )
    trainer.train()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    tokenizer.save_pretrained(str(args.out_dir))

    log_path = args.out_dir / "training_log.json"
    log_path.write_text(
        json.dumps({"trainer_log": trainer.state.log_history, "val_generation_metrics": gen_callback.records}, indent=2),
        encoding="utf-8",
    )
    mlflow.log_artifact(str(log_path))
    (args.out_dir / "mlflow_run_id.txt").write_text(run.info.run_id, encoding="utf-8")
    print(f"Saved adapter to {args.out_dir}")
    print(f"Saved full train/val metric history to {log_path}")
    print(f"MLflow run: {run.info.run_id} (experiment: {run.info.experiment_id})")
    mlflow.end_run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if mlflow.active_run():
            mlflow.log_text(traceback.format_exc(), "crash_traceback.txt")
            mlflow.set_tag("failure_stage", "training")
            mlflow.end_run(status="FAILED")
        raise
