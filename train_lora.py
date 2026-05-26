"""Tiny Unsloth QLoRA smoke test for Athena-style chat examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
DEFAULT_DATA = Path("data/train.jsonl")
DEFAULT_OUTPUT = Path("outputs/athena-qwen2.5-coder-0.5b-lora")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use QLoRA 4-bit model loading (default: enabled).",
    )
    parser.add_argument(
        "--validate-data",
        action="store_true",
        help="Validate JSONL records and exit without importing training libraries.",
    )
    parser.add_argument(
        "--check-cuda",
        action="store_true",
        help="Validate data, print the PyTorch CUDA status, and exit without loading a model.",
    )
    return parser.parse_args()


def load_and_validate_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training data not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_number}: expected a non-empty messages list")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                ):
                    raise ValueError(
                        f"{path}:{line_number}: each message needs a valid role and text content"
                    )
            if messages[-1]["role"] != "assistant":
                raise ValueError(f"{path}:{line_number}: last message must be an assistant reply")
            records.append(record)

    if not records:
        raise ValueError(f"No training records found in {path}")
    return records


def cuda_status(require_cuda: bool = True) -> bool:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Install a CUDA-enabled PyTorch build first; see README.md."
        ) from exc

    available = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {available}")
    if available:
        try:
            probe = torch.ones((16, 16), device="cuda")
            checksum = float((probe @ probe).sum().item())
            torch.cuda.synchronize()
        except RuntimeError as exc:
            raise RuntimeError(
                "PyTorch discovered CUDA but a CUDA tensor operation failed. "
                "Refusing to start GPU fine-tuning."
            ) from exc
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device 0: {torch.cuda.get_device_name(0)}")
        print(f"CUDA tensor operation: OK (checksum={checksum:.1f})")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    elif require_cuda:
        raise RuntimeError(
            "CUDA is not available to PyTorch. Refusing to start GPU fine-tuning; "
            "verify the driver and CUDA-enabled PyTorch install."
        )
    return available


def main() -> None:
    args = parse_args()
    records = load_and_validate_records(args.data)
    print(f"Validated {len(records)} chat examples from {args.data}.")

    if args.validate_data:
        return

    cuda_status(require_cuda=True)
    if args.check_cuda:
        return

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
        full_finetuning=False,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        max_seq_length=args.max_seq_length,
        use_rslora=False,
        loftq_config=None,
    )

    dataset = Dataset.from_list(records)

    def format_messages(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        texts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in batch["messages"]
        ]
        return {"text": texts}

    dataset = dataset.map(format_messages, batched=True)
    bf16 = torch.cuda.is_bf16_supported()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=args.max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_steps=2,
            max_steps=args.max_steps,
            learning_rate=2e-4,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=args.seed,
            output_dir=str(args.output_dir),
            report_to="none",
            dataset_num_proc=1,
            packing=False,
            fp16=not bf16,
            bf16=bf16,
            save_steps=args.max_steps,
            save_total_limit=1,
        ),
    )
    trainer.train()
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir}.")


if __name__ == "__main__":
    main()
