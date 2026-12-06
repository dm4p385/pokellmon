---
name: serve-model
description: Start, check or stop the GPU model server (vLLM serving Qwen3.5) that pokellmon live runs talk to, on Kaggle (default) or Modal (backup), then hand the URL to a live run. Use whenever the user asks to start/boot/retry the kernel, spin up the GPU or model server, check if the kernel is up, switch to Modal, or start a live run that needs a server.
---

# Serve the model for a live run

Two backends serve the same vLLM settings (fp16, 8192 context, 0.90 memory,
no images, `--served-model-name` = the HF id):

| | Kaggle (default) | Modal (backup) |
|---|---|---|
| GPU | T4×2, TP=2 for the 9B | one L40S (48 GB), TP=1 |
| Cost | free, 30 GPU-h/week quota | free $30/month credit, then billed |
| Wait | Kaggle queue (no ETA or position) + boot | image build once, boot on first request |
| URL | ephemeral ngrok `*.ngrok-free.app/v1` | stable `https://<workspace>--pokellmon-vllm-serve.modal.run/v1` |
| Code | `spike/kaggle/serve_qwen.py` | `spike/modal/serve_qwen_modal.py` |

TP and GPU change fp16 outputs slightly: compare runs only within one serving
configuration and say which backend a run used in `STATUS.md` and the run notes.
Kaggle stays the default; Modal is used when the user asks for it.

## Rules

- Never print, log or commit the ngrok token or the vLLM API key. Read the key
  from a 0600 file into a header; pass `-H @file` style or `$(cat file)` inside
  the command, never echo it. Redact `ak-`/`as-` Modal tokens from any output.
- Model is the user's call (currently `Qwen/Qwen3.5-9B`). Do not change
  precision, context, the prompt or sampling without asking.
- Work in `scratch/serving/` (`$S` below; gitignored, mode 700, persists
  across sessions). It holds `ca-bundle.crt`, `kaggle_boot/` and `modal_venv/`.
  Secret files in it are 0600. Rebuild anything missing as below.
- Print progress; watchers run in the background and notify on completion.

## Shared setup: TLS behind TLS proxy

Every CLI here fails TLS until it trusts the proxy CA:

```bash
(security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain; \
 security find-certificate -a -p /Library/Keychains/System.keychain) > $S/ca-bundle.crt
```

## Kaggle

CLI: `uvx --offline --with six kaggle` (2.2.5 from the uv cache) with
`REQUESTS_CA_BUNDLE=$S/ca-bundle.crt SSL_CERT_FILE=$S/ca-bundle.crt`. Account `<kaggle-user>`.

1. **Boot folder `$S/kaggle_boot/`** (chmod 600 on secret files):
   - `serve_qwen.py`: a copy of `spike/kaggle/serve_qwen.py` with
     `REPLACE_WITH_NGROK_AUTHTOKEN` and `REPLACE_WITH_PILOT_API_KEY` filled and
     `MODEL` set. If no filled copy exists this session, pull the last private
     kernel (`kaggle kernels pull <kaggle-user>/pokellmon-qwen-liveN -p <dir> -m`)
     and check with `grep -c REPLACE_WITH_` that both are filled. Without one,
     ask the user for the secrets.
   - `pilot_api_key`: the same key, alone, for the client.
   - `kernel-metadata.json`: as `spike/kaggle/kernel-metadata.json` but id and
     title `pokellmon-qwen-liveN` with a **new N** each push (a cancelled or
     denied slug can't be reused), `machine_shape` `NvidiaTeslaT4x2`, dataset
     source `ymatsuda2025/ngrok-binary`, kernel source
     `<kaggle-user>/pokellmon-vllm-wheels`, private.
2. **Push:** `kaggle kernels push -p $S/kaggle_boot`.
3. **Watch** (background): `.claude/skills/serve-model/scripts/watch_kaggle.sh
   <kaggle-user>/pokellmon-qwen-liveN $S/kaggle_boot $S/ca-bundle.crt`. It prints status
   changes and ends with `READY <url>` (also written to `kaggle_boot/model_url`)
   or the failure. Log markers: `SERVER_READY`, `TUNNEL_READY`, `MODEL_URL=`,
   `LOCAL_OK`, `TUNNEL_OK`, `FATAL=`.
4. **Status questions:** the API gives only the status; there is no queue
   position or ETA. A `CANCEL_ACKNOWLEDGED` minutes after a push that nobody
   cancelled usually means the weekly GPU quota is used up or another GPU
   session is running (kaggle.com/settings); say so and offer a retry.
5. **Stop:** the CLI has no cancel; `kaggle kernels delete <slug> -y` stops it.

## Modal

1. **Client** in its own venv (not the project venv):
   `uv venv --python 3.12 $S/modal_venv && uv pip install --python
   $S/modal_venv/bin/python modal python-dotenv` (with `SSL_CERT_FILE`).
   Modal's gRPC ignores `SSL_CERT_FILE`: append `ca-bundle.crt` to that venv's
   `certifi.where()` bundle, or every call fails with "Could not connect".
2. **Token:** `~/.modal.toml` profile `<modal-profile>` persists across
   sessions; check with `modal profile list`. If missing, ask the user to run
   `modal token set ...` (do not ask them to paste the secret into chat).
3. **API key secret** `pokellmon-vllm-key` (variable `VLLM_API_KEY`) persists
   in Modal. To (re)create it from the key file without printing it: write a
   0600 `.env` with `VLLM_API_KEY=...`, run `modal secret create
   pokellmon-vllm-key --from-dotenv <file> --force`, delete the file.
4. **Deploy:** `modal deploy spike/modal/serve_qwen_modal.py` (first deploy
   builds the vLLM image, several minutes). `POKELLMON_MODEL` and
   `POKELLMON_GPU` env vars override the model and GPU at deploy time.
5. **Warm up:** the first request boots a container (download into the
   `pokellmon-hf-cache` volume the first time, then load). Poll
   `<url>/v1/models` with the key until it returns 200 before starting a run.
6. **Stop:** containers scale to zero after 5 idle minutes. To take it down
   fully: `modal app stop pokellmon-vllm`. Check spend at modal.com/usage.

## Verify, then start the live run

One request, key from the file, CA bundle for the TLS proxy:

```bash
curl -sS --cacert $S/ca-bundle.crt -H "Authorization: Bearer $(cat $S/kaggle_boot/pilot_api_key)" "$URL/models"
```

Expect the model id in `data[0].id`. Then (sampling is the user's call; these
are the Qwen model-card settings used so far):

```bash
POKELLMON_LLM_URL=$URL POKELLMON_LLM_KEY="$(cat $S/kaggle_boot/pilot_api_key)" \
POKELLMON_LLM_MODEL=Qwen/Qwen3.5-9B .venv/bin/python -u spike/live_llm.py \
  --tag <tag> --seed 1 --temperature 0.7 --top-p 0.8 --top-k 20 --min-p 0 \
  --presence-penalty 1.5 --repetition-penalty 1.0 \
  --max-model-calls 400 --max-steps 900 --max-seconds 1200
```

`$URL` ends in `/v1`. Add `SSL_CERT_FILE=$S/ca-bundle.crt` for an `https` Modal URL.
The live view is at http://127.0.0.1:8765; if that port is taken (for example
by an old `spike/live_server.py`), pass `--port 8766` rather than killing it.

To save Modal credits, run warm-up, the run and `modal app stop
pokellmon-vllm -y` as one background script, so the GPU never idles between
steps and stops even if the run crashes. If the run uses uncommitted code, note it in `STATUS.md` (the manifest shows HEAD only).
