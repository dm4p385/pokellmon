"""Serve Qwen3.5 through vLLM on Modal, as a backup to the Kaggle kernel.

The vLLM settings match ``spike/kaggle/serve_qwen.py`` (fp16, 8192 context,
0.90 memory, no images) so runs stay comparable; only the GPU differs and no
tunnel is needed, because Modal gives the app a stable HTTPS URL.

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
          "POKELLMON_MAX_LEN": MAX_LEN})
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
    subprocess.Popen([
        "vllm", "serve", model, "--served-model-name", model,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["VLLM_API_KEY"], "--dtype", "float16",
        "--max-model-len", os.environ["POKELLMON_MAX_LEN"], "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
    ])
