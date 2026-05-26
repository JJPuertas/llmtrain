# Athena LLM Training Brief

## Objective

Set up a minimal local fine-tuning workspace for Athena-style coding-agent behavior. Proceed conservatively with a very small model first, then scale only after the pipeline works.

## Hardware context

- CPU: Intel i9-12900H
- RAM visible in WSL: about 15.45 GB total, about 13 GB available during inspection
- GPU on Windows host: NVIDIA RTX 3080 Laptop GPU
- VRAM: 8 GB, about 7.7 GB free during inspection
- CUDA driver: 13.2 on Windows host
- Important: WSL previously did not clearly expose the GPU, so first verify CUDA from the training environment.

## Model choice

The earlier 3B recommendation felt too big. Revised progression:

1. Smoke test / pipeline validation:
   - `Qwen/Qwen2.5-Coder-0.5B-Instruct`
2. First serious local fine-tune:
   - `Qwen/Qwen2.5-Coder-1.5B-Instruct`
3. Only if needed after the pipeline and data are proven:
   - `Qwen/Qwen2.5-Coder-3B-Instruct`

Do not start with 3B.

## Training approach

Use LoRA / QLoRA with Unsloth if CUDA works.

Initial smoke-test settings:

- model: `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- examples: 20–100 initially
- steps: 20–50 initially
- sequence length: 1024 or 2048
- micro batch size: 1
- gradient accumulation: 8–16
- gradient checkpointing: enabled
- LoRA only

The first goal is not quality. The first goal is to prove:

- CUDA works
- model downloads
- data loads
- training runs
- adapter saves
- inference works after fine-tune

## Dataset shape

Prefer chat format JSONL:

```json
{"messages":[{"role":"system","content":"You are Athena, an autonomous coding agent."},{"role":"user","content":"Investigate this repo and explain how it works."},{"role":"assistant","content":"Here is the repo structure..."}]}
```

Good Athena training examples should come from:

- successful repo investigations
- task plans
- code edits
- bug fixes
- tool-use traces
- final summaries
- examples of good Athena behavior

Start with 100–500 clean examples if available, but 20–50 is enough for the first smoke test.

## Requested workspace structure

Create or update this workspace with a minimal runnable training scaffold:

```text
llmtrain/
  data/
    train.jsonl
  train_lora.py
  infer.py
  requirements.txt
  README.md
```

## Required next steps for Codex

1. Inspect this `llmtrain` workspace.
2. Create the minimal fine-tuning scaffold above.
3. Use `Qwen/Qwen2.5-Coder-0.5B-Instruct` as the default model.
4. Include CUDA verification in README and/or scripts.
5. Keep configs small and safe for an 8 GB RTX 3080 Laptop GPU.
6. Include a tiny example `data/train.jsonl` so the pipeline can be smoke-tested.
7. Do not attempt long training automatically unless explicitly instructed.
8. Prefer clear scripts and documentation over complexity.

## Success criteria

- `pip install -r requirements.txt` is documented.
- CUDA verification command is documented.
- `python train_lora.py` can run a tiny LoRA smoke test.
- `python infer.py` can test the base model or saved adapter.
- Files are organized for scaling to 1.5B later.
