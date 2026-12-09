"""Serve Qwen3.5 through vLLM on Modal, as a backup to the Kaggle kernel.

The vLLM settings match ``spike/kaggle/serve_qwen.py`` (fp16, 8192 context,
0.90 memory, no images) so runs stay comparable; only the GPU differs and no
tunnel is needed, because Modal gives the app a stable HTTPS URL.

Set ``POKELLMON_LORA`` (an HF repo id or a path vLLM can read) to serve a
fine-tuned LoRA adapter beside the base model.  It is registered under
``POKELLMON_LORA_NAME`` (default ``pokellmon-sft``), which is the ``model``
field an eval client sends to pick it (``spike/eval_decisions.py`` arm
``qwen_sft``).  ``POKELLMON_LORA_RANK`` must be at least the adapter's rank.
The base model name stays served unchanged, so the ``qwen`` arm is unaffected.

The API key comes from the Modal secret ``pokellmon-vllm-key`` (variable
``VLLM_API_KEY``), never from this file. Deploy and stop:

    modal deploy spike/modal/serve_qwen_modal.py
    modal app stop pokellmon-vllm

The container scales to zero after ``IDLE_MINUTES`` without requests, so an
idle deployment costs nothing. Override the model or GPU with
``POKELLMON_MODEL`` and ``POKELLMON_GPU`` at deploy time.
"""

import os
import subprocess

import modal

MODEL = os.environ.get("POKELLMON_MODEL", "Qwen/Qwen3.5-9B")
GPU = os.environ.get("POKELLMON_GPU", "L40S")
# Live runs keep 8192 so they stay comparable; a thinking eval needs room for
# long reasoning (the model card recommends up to 32,768 output tokens).
MAX_LEN = os.environ.get("POKELLMON_MAX_LEN", "8192")
# LoRA serving is off unless POKELLMON_LORA names an adapter.  vLLM 0.34.0
# supports Qwen3.5 LoRA (release notes: Qwen3.5 embedding modules and partial
# LoRA on GatedDeltaNet fixes); see docs.vllm.ai LoRA page.
LORA = os.environ.get("POKELLMON_LORA", "")
LORA_NAME = os.environ.get("POKELLMON_LORA_NAME", "pokellmon-sft")
LORA_RANK = os.environ.get("POKELLMON_LORA_RANK", "16")
VLLM_VERSION = "0.34.0"
PORT = 8000
IDLE_MINUTES = 5
BOOT_MINUTES = 20

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04",
                              add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "POKELLMON_MODEL": MODEL,
          "POKELLMON_MAX_LEN": MAX_LEN, "POKELLMON_LORA": LORA,
          "POKELLMON_LORA_NAME": LORA_NAME,
          "POKELLMON_LORA_RANK": LORA_RANK})
)
hf_cache = modal.Volume.from_name("pokellmon-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("pokellmon-vllm-cache",
                                    create_if_missing=True)

app = modal.App("pokellmon-vllm")


@app.function(
    image=image,
    gpu=GPU,
    scaledown_window=IDLE_MINUTES * 60,
    timeout=30 * 60,  # a long thinking reply outlasts 10 minutes
    volumes={"/root/.cache/huggingface": hf_cache,
             "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("pokellmon-vllm-key")],
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=BOOT_MINUTES * 60)
def serve():
    model = os.environ["POKELLMON_MODEL"]
    command = [
        "vllm", "serve", model, "--served-model-name", model,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["VLLM_API_KEY"], "--dtype", "float16",
        "--max-model-len", os.environ["POKELLMON_MAX_LEN"], "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
    ]
    if LORA:
        # name=path: the eval client picks the adapter by sending that name
        # as the request's "model" (arm qwen_sft).
        command += [
            "--enable-lora", "--max-loras", "1",
            "--max-lora-rank", LORA_RANK,
            "--lora-modules", f"{LORA_NAME}={LORA}",
        ]
    subprocess.Popen(command)
