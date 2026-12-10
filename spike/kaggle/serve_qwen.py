"""Kaggle GPU server for the Step 6 base-Qwen pilot (private, short-lived).

Serves ``Qwen/Qwen3.5-4B`` with vLLM on 127.0.0.1:8000 and exposes it through
the account's ngrok static development domain. Run this as a private Kaggle
script kernel with internet and a GPU (T4 x2).

Secrets: the ngrok authtoken comes from the Kaggle secret ``NGROK_AUTHTOKEN``
when it exists; otherwise this file expects the private kernel copy to fill the
placeholder. The vLLM API key is the private kernel's ``PILOT_API_KEY``. Neither
value is in the committed file or printed.

The model source defaults to the Hugging Face hub (`Qwen/Qwen3.5-4B`): a hub
download measured faster than reading the 9 GB dataset from the Kaggle input
FUSE mount. `POKELLMON_MODEL_SOURCE=dataset` restores the mount path, and
`POKELLMON_MODEL_PATH` overrides both.

This script ran end to end on 2026-11-17 on T4 x2 with an **ephemeral**
``*.ngrok-free.app`` URL: the account's free static ``*.ngrok-free.dev`` host is
blocked by TLS proxy from the pilot machine and the free plan cannot reserve or
rename a domain. The static-domain path (``--url``) is implemented but was not
exercised. See ``spike/FINDINGS.md``.

Markers in the kernel log: ``SERVER_READY``, ``TUNNEL_READY``, ``MODEL_URL=``,
``LOCAL_OK``, ``TUNNEL_OK``, ``FATAL=``.
"""

from __future__ import annotations

import json
import glob
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = "Qwen/Qwen3.5-4B"
LOCAL_MODEL = "/kaggle/input/pokellmon-qwen35-4b"
# HF download is the measured default: the input FUSE mount read 9 GB slower
# than the hub download. Set POKELLMON_MODEL_SOURCE=dataset to go back.
MODEL_SOURCE = os.environ.get("POKELLMON_MODEL_SOURCE", "hf").strip().lower()
MODEL_PATH_OVERRIDE = os.environ.get("POKELLMON_MODEL_PATH", "").strip()
PORT = 8000
# A fine-tuned LoRA adapter (PEFT format, train/sft_lora.py) attached as a
# Kaggle dataset is found by its adapter_config.json and served next to the
# base model as LORA_NAME (the eval arm qwen_sft asks for that name). The
# base model keeps its own name, so the qwen arm runs on the same server.
LORA_PATH_OVERRIDE = os.environ.get("POKELLMON_LORA_PATH", "").strip()
LORA_NAME = os.environ.get("POKELLMON_LORA_NAME", "pokellmon-sft")
LORA_MAX_RANK = os.environ.get("POKELLMON_LORA_RANK", "16")
SERVE_SECONDS = 3 * 60 * 60
WORK = "/kaggle/working"
HF_CACHE = os.path.join(WORK, "hf-cache")
VLLM_LOG = os.path.join(WORK, "vllm.log")
NGROK_LOG = os.path.join(WORK, "ngrok.log")
# 0.34.0 failed engine init on T4 until flashinfer's JIT could link the
# driver's libcuda.so (see the stub below). Keep the version configurable.
VLLM_VERSION = os.environ.get("VLLM_VERSION", "0.34.0")
PILOT_API_KEY = os.environ.get("PILOT_API_KEY", "REPLACE_WITH_PILOT_API_KEY")
STATIC_DOMAIN = os.environ.get("NGROK_DOMAIN", "REPLACE_WITH_STATIC_DOMAIN")
NGROK_AUTHTOKEN = os.environ.get("NGROK_AUTHTOKEN",
                                 "REPLACE_WITH_NGROK_AUTHTOKEN")


def log(*parts) -> None:
    print(*parts, flush=True)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    shown = [
        "<redacted>" if part in (NGROK_AUTHTOKEN, PILOT_API_KEY) else part
        for part in cmd[:6]
    ]
    log("RUN", " ".join(shown), "...")
    return subprocess.run(cmd, text=True, **kwargs)


def find_local_model() -> str:
    """Find the mounted model dataset even if Kaggle nests its path."""
    for path in (LOCAL_MODEL, "/kaggle/input/<kaggle-user>/pokellmon-qwen35-4b"):
        if os.path.exists(os.path.join(path, "config.json")):
            return path
    try:
        for root, dirs, files in os.walk("/kaggle/input"):
            if ("config.json" in files
                    and "model.safetensors.index.json" in files):
                return root
            if root.count(os.sep) > 5:
                dirs[:] = []
    except OSError:
        pass
    return ""


def find_lora() -> str:
    """The attached adapter folder, or "" (then no LoRA is served)."""
    if LORA_PATH_OVERRIDE:
        return LORA_PATH_OVERRIDE
    try:
        for root, dirs, files in os.walk("/kaggle/input"):
            if "adapter_config.json" in files:
                return root
            if root.count(os.sep) > 6:
                dirs[:] = []
    except OSError:
        pass
    return ""


def secret_token() -> tuple[str, str]:
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        token = UserSecretsClient().get_secret("NGROK_AUTHTOKEN")
        if token:
            return token, "kaggle secret"
    except Exception as exc:
        log("no Kaggle secret NGROK_AUTHTOKEN:", type(exc).__name__)
    return NGROK_AUTHTOKEN, "private kernel value"


def main() -> int:
    api_key = PILOT_API_KEY
    if api_key.startswith("REPLACE_WITH"):
        api_key = secrets.token_urlsafe(24)
    log("disk free GB:", round(shutil.disk_usage("/").free / 1e9, 1))
    gpus = run(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader"], capture_output=True)
    log("GPUs:", gpus.stdout.strip().replace("\n", " | "))
    gpu_count = len([line for line in gpus.stdout.splitlines() if line.strip()])

    log("STAGE pip")
    # uv resolves and installs much faster than pip. A wheel cache built by the
    # pokellmon-vllm-wheels kernel (attached as a kernel source) is preferred.
    run([sys.executable, "-m", "pip", "install", "uv"])
    uv = shutil.which("uv") or "/usr/local/bin/uv"
    wheelhouse = ""
    for path in ("/kaggle/input/pokellmon-vllm-wheels",
                 "/kaggle/input/pokellmon-vllm-wheels/wheels",
                 "/kaggle/input/pokellmon-vllm-wheels/vllm-wheels"):
        if os.path.isdir(path) and glob.glob(os.path.join(path, "*.whl")):
            wheelhouse = path
            break
    log("wheelhouse:", wheelhouse or "none")
    if os.path.exists(uv):
        cmd_pip = [uv, "pip", "install", "--system",
                   f"vllm=={VLLM_VERSION}"]
        if wheelhouse:
            cmd_pip += ["--find-links", wheelhouse]
    else:
        cmd_pip = [sys.executable, "-m", "pip", "install", "-q",
                   f"vllm=={VLLM_VERSION}"]
        if wheelhouse:
            cmd_pip += ["--find-links", wheelhouse]
    pip = run(cmd_pip)
    if pip.returncode != 0:
        log("FATAL=uv/pip vllm failed; see the streamed output above")
        return 1
    log("STAGE ngrok")
    if not os.path.exists("ngrok"):
        fetched = False
        sources = [
            ["curl", "-sSL", "--http1.1", "--retry", "3", "-o", "ngrok.tgz",
             "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz"],
            ["curl", "-sSL", "--http1.1", "--resolve",
             "bin.equinox.io:443:75.2.60.68", "-o", "ngrok.tgz",
             "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz"],
        ]
        for cmd in sources:
            result = run(cmd, capture_output=True)
            fetched = (result.returncode == 0 and os.path.exists("ngrok.tgz")
                       and os.path.getsize("ngrok.tgz") > 10_000_000)
            if fetched:
                break
        if fetched:
            run(["tar", "xzf", "ngrok.tgz", "ngrok"], check=True)
        else:
            attached = "/kaggle/input/ngrok-binary/ngrok"
            tarball = "/kaggle/input/ngrok-binary/ngrok-v3-stable-linux-amd64.tgz"
            if os.path.exists(attached):
                shutil.copy(attached, "ngrok")
            elif os.path.exists(tarball):
                run(["tar", "xzf", tarball, "ngrok"], check=True)
            else:
                log("FATAL=no ngrok binary and no attached dataset")
                return 1
        os.chmod("ngrok", 0o755)
    token, source = secret_token()
    log("ngrok token source:", source)
    if token.startswith("REPLACE_WITH"):
        log("FATAL=no ngrok authtoken")
        return 1
    run(["./ngrok", "config", "add-authtoken", token], check=True,
        capture_output=True)

    log("STAGE vllm")
    if MODEL_PATH_OVERRIDE:
        model_path = MODEL_PATH_OVERRIDE
    elif MODEL_SOURCE == "dataset":
        model_path = find_local_model() or MODEL
    else:
        model_path = MODEL
    log("model source:", model_path, f"({MODEL_SOURCE})")
    log("input dirs:", sorted(os.listdir("/kaggle/input"))[:20])
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
           "--model", model_path, "--served-model-name", MODEL,
           "--host", "127.0.0.1", "--port", str(PORT),
           "--api-key", api_key, "--dtype", "float16",
           "--max-model-len", "8192", "--gpu-memory-utilization", "0.90"]
    if gpu_count >= 2:
        cmd += ["--tensor-parallel-size", "2"]
    lora = find_lora()
    if lora:
        log("LoRA adapter:", lora, "served as", LORA_NAME)
        cmd += ["--enable-lora", "--max-loras", "1",
                "--max-lora-rank", LORA_MAX_RANK,
                "--lora-modules", f"{LORA_NAME}={lora}"]
    else:
        log("no LoRA adapter attached")
    # Text-only inference: do not profile or cache the vision encoder.
    cmd += ["--limit-mm-per-prompt", '{"image": 0, "video": 0}']
    vllm_env = dict(os.environ)
    # Keep the downloaded weights on the working disk, not the tiny home disk.
    os.makedirs(HF_CACHE, exist_ok=True)
    vllm_env.setdefault("HF_HOME", HF_CACHE)
    vllm_env.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_CACHE, "hub"))
    # flashinfer's nvcc JIT links -lcuda; the image only ships libcuda.so.1.
    found = None
    for candidate in (glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so*")
                      + glob.glob("/usr/lib64/libcuda.so*")
                      + glob.glob("/usr/local/nvidia/lib64/libcuda.so*")
                      + glob.glob("/usr/local/cuda*/compat/libcuda.so*")):
        if ".so" in candidate:
            found = candidate
            break
    if found:
        stub_dir = os.path.abspath("cuda-stub")
        os.makedirs(stub_dir, exist_ok=True)
        link = os.path.join(stub_dir, "libcuda.so")
        if os.path.lexists(link):
            os.unlink(link)
        os.symlink(found, link)
        vllm_env["LIBRARY_PATH"] = (stub_dir + ":"
                                    + vllm_env.get("LIBRARY_PATH", ""))
        vllm_env["LD_LIBRARY_PATH"] = (stub_dir + ":"
                                       + vllm_env.get("LD_LIBRARY_PATH", ""))
        log("cuda stub:", found)
    vllm_log = open(VLLM_LOG, "w")
    vllm = subprocess.Popen(cmd, stdout=vllm_log, stderr=subprocess.STDOUT,
                            env=vllm_env)
    models_url = f"http://127.0.0.1:{PORT}/v1/models"

    def models_ok() -> bool:
        request = urllib.request.Request(
            models_url, headers={"Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status == 200
        except (urllib.error.URLError, OSError):
            return False

    deadline = time.time() + 30 * 60
    while time.time() < deadline:
        if vllm.poll() is not None:
            log("FATAL=vllm exited", vllm.returncode)
            log(open(VLLM_LOG).read()[-4000:])
            return 1
        if models_ok():
            break
        time.sleep(15)
        if int(time.time()) % 60 < 15:
            tail = open(VLLM_LOG).read().splitlines()[-2:]
            log("waiting:", " / ".join(tail)[-300:])
    else:
        log("FATAL=vllm did not become ready")
        log(open(VLLM_LOG).read()[-4000:])
        return 1
    log("SERVER_READY")

    log("STAGE tunnel")
    tunnel_cmd = ["./ngrok", "http", str(PORT), "--log=stdout",
                  "--log-format=json"]
    if not STATIC_DOMAIN.startswith("REPLACE_WITH"):
        tunnel_cmd += ["--url", STATIC_DOMAIN]
    tunnel_log = open(NGROK_LOG, "w")
    tunnel = subprocess.Popen(tunnel_cmd, stdout=tunnel_log,
                              stderr=subprocess.STDOUT)
    public = ""
    deadline = time.time() + 90
    while time.time() < deadline and not public:
        if tunnel.poll() is not None:
            log("FATAL=ngrok exited", tunnel.returncode)
            log(open(NGROK_LOG).read()[-3000:])
            return 1
        try:
            with urllib.request.urlopen(
                    "http://127.0.0.1:4040/api/tunnels", timeout=3) as reply:
                data = json.loads(reply.read().decode())
            for item in data.get("tunnels", []):
                if item.get("public_url", "").startswith("https://"):
                    public = item["public_url"]
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(2)
    if not public:
        log("FATAL=no ngrok tunnel")
        log(open(NGROK_LOG).read()[-3000:])
        return 1
    log("TUNNEL_READY")
    log("MODEL_URL=" + public.rstrip("/") + "/v1")

    def external_ok() -> bool:
        request = urllib.request.Request(
            public.rstrip("/") + "/v1/models",
            headers={"Authorization": f"Bearer {api_key}",
                     "ngrok-skip-browser-warning": "true"})
        try:
            with urllib.request.urlopen(request, timeout=20) as reply:
                return reply.status == 200
        except (urllib.error.URLError, OSError) as exc:
            log("tunnel check failed:", exc)
            return False

    for _ in range(6):
        if external_ok():
            log("TUNNEL_OK")
            break
        time.sleep(5)
    else:
        log("FATAL=tunnel not reachable from inside the kernel")
        return 1

    started = time.time()
    while time.time() - started < SERVE_SECONDS:
        if vllm.poll() is not None:
            log("FATAL=vllm died during serve", vllm.returncode)
            return 1
        if tunnel.poll() is not None:
            log("FATAL=ngrok died during serve", tunnel.returncode)
            return 1
        time.sleep(30)
    log("serve window over")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
