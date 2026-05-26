# Athena Qwen LoRA Smoke Test

This directory contains a minimal local QLoRA/LoRA smoke test for
`Qwen/Qwen2.5-Coder-0.5B-Instruct`. It is intended to verify the pipeline
before adding more data or moving to the 1.5B model.

The default training run is intentionally small:

- 20 chat-format starter examples in `data/train.jsonl`
- 4-bit QLoRA loading through Unsloth
- sequence length `1024`
- micro batch size `1`, gradient accumulation `8`
- LoRA rank `8`
- `20` optimizer steps
- adapter output under `outputs/athena-qwen2.5-coder-0.5b-lora`

## Environment

Use a clean Python environment. On native Windows, the current Unsloth
documentation recommends Conda and requires a CUDA-enabled PyTorch install
before installing Unsloth:

```powershell
conda create --name athena-lora python=3.12 -y
conda activate athena-lora
nvidia-smi
```

Install the CUDA-enabled PyTorch build selected for the available NVIDIA
driver from the [PyTorch installer](https://pytorch.org/get-started/locally/).
For example, when the `cu130` wheel is appropriate for the driver:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Unsloth also documents WSL and Docker alternatives. Do not train until
PyTorch sees CUDA from the environment in which the scripts will run.

## Verify CUDA

First verify the GPU is visible to the host and to PyTorch:

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
python train_lora.py --check-cuda
```

`train_lora.py --check-cuda` allocates CUDA tensors and performs a small matrix
multiplication. Training refuses to start unless that operation succeeds, which
prevents an accidental slow CPU run or a run with a broken CUDA environment.

## Validate Data

Validation does not import PyTorch or download a model:

```powershell
python train_lora.py --validate-data
```

Each JSONL line contains a `messages` conversation ending in an assistant
reply. Replace the sample records with clean task traces before evaluating
behavior or scaling the run.

## Tiny Training Run

After CUDA verification, use two steps as a download-and-pipeline test:

```powershell
python train_lora.py --max-steps 2 --output-dir outputs/smoke-2steps
```

Run the bounded default only after the two-step path succeeds:

```powershell
python train_lora.py
```

The saved adapter and tokenizer are written to
`outputs/athena-qwen2.5-coder-0.5b-lora`. Increase data volume or switch to
`Qwen/Qwen2.5-Coder-1.5B-Instruct` only after adapter inference works and GPU
memory use is understood.

## Inference

The inference script loads the default saved adapter when it exists and
otherwise loads the base model:

```powershell
python infer.py --prompt "Inspect a Python package and outline a safe bug-fix workflow."
python infer.py --base --prompt "Write a small pathlib example."
python infer.py --adapter outputs/smoke-2steps --require-adapter --prompt "Explain how you verify a code edit."
```

Without `--base`, inference uses an adapter only when its `adapter_config.json`
exists; otherwise it falls back to the base model. Use `--require-adapter` when
verifying that training produced a loadable adapter. These commands download
or load model weights and run generation; they are not part of lightweight
repository validation.

## Files

- `data/train.jsonl`: tiny Athena-style chat-format starter data
- `train_lora.py`: data validation, CUDA guard, and bounded Unsloth QLoRA run
- `infer.py`: base-model or adapter generation check
- `requirements.txt`: Unsloth dependency after CUDA-enabled PyTorch setup

References:

- [Unsloth Windows installation](https://unsloth.ai/docs/get-started/install/windows-installation)
- [Unsloth chat templates](https://unsloth.ai/docs/basics/chat-templates)
- [Unsloth inference](https://docs.unsloth.ai/basics/inference)
