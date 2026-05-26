"""Run a short generation from the base Qwen coder model or a saved LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

from train_lora import DEFAULT_MODEL, DEFAULT_OUTPUT, cuda_status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base", action="store_true", help="Ignore an existing adapter.")
    parser.add_argument(
        "--prompt",
        default="Write a Python function that returns the first duplicate item in a list.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--check-cuda",
        action="store_true",
        help="Print the PyTorch CUDA status and exit without loading a model.",
    )
    parser.add_argument(
        "--require-adapter",
        action="store_true",
        help="Fail instead of falling back to the base model when no saved adapter exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cuda_status(require_cuda=True)
    if args.check_cuda:
        return

    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    adapter_config = args.adapter / "adapter_config.json"
    if args.require_adapter and not adapter_config.is_file():
        raise FileNotFoundError(f"Saved LoRA adapter not found: {adapter_config}")
    use_adapter = not args.base and adapter_config.is_file()
    model_source = str(args.adapter) if use_adapter else args.model
    print(f"Loading {'adapter' if use_adapter else 'base model'}: {model_source}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_source,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(model)

    messages = [
        {
            "role": "system",
            "content": "You are Athena, a careful autonomous coding agent.",
        },
        {"role": "user", "content": args.prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
