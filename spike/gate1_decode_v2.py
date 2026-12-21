"""Eval-box wrapper for the decode eval v2 (held-out kinds etc.) with an
explicit model/adapter name and base URL.

Uses spike/eval_decode_v2.py's prompts, cache/resume, scorer and report, but
passes the endpoint explicitly so one server can serve several adapters (and
several epoch adapters) from one box.

    .venv/bin/python spike/gate1_decode_v2.py \\
        --model v6b-epoch1 \\
        --base-url http://127.0.0.1:8000/v1 \\
        --api-key-file scratch/serving/kaggle_boot/pilot_api_key \\
        --files heldout --out-dir states/eval/decode_v2_v6b_epoch1
    .venv/bin/python spike/gate1_decode_v2.py --report \\
        --files heldout --out-dir states/eval/decode_v2_v6b_epoch1

Emerald stays sealed unless --unseal is passed (never pass it during Gate 1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

import eval_decode_v2 as ev  # noqa: E402


def chat(base_url: str, key: str, model: str, prompt: str,
         max_tokens: int = 400, timeout: float = 300.0, retries: int = 2) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    url = base_url.rstrip("/") + "/chat/completions"
    last = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                body = json.loads(reply.read())
            text = body["choices"][0]["message"]["content"] or ""
            return text.split("</think>")[-1].strip()
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            time.sleep(min(30.0, 0.5 * (2 ** attempt)))
    raise RuntimeError(f"{model} request failed after {retries + 1} tries: "
                       f"{last}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B",
                        help="served model / adapter name")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible base URL (default env "
                             "POKELLMON_LLM_URL)")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--files", nargs="*", default=["heldout"],
                        help="decode_v2 splits to score (default: heldout)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--unseal", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir or (
        ROOT / "states/eval" / f"decode_v2_{ev.arm_slug(args.model)}")
    if args.report:
        ev.report(out_dir, files=args.files, unseal=args.unseal)
        return 0

    url = args.base_url or os.environ.get("POKELLMON_LLM_URL")
    if not url:
        raise SystemExit("need --base-url or POKELLMON_LLM_URL")
    key = args.api_key if args.api_key is not None else \
        os.environ.get("POKELLMON_LLM_KEY", "")
    if args.api_key_file:
        key = Path(args.api_key_file).read_text().strip()
    items = ev.load_items(args.files, unseal=args.unseal,
                          base_dir=ROOT / "states/eval/decode_v2")
    if args.limit is not None:
        items = items[:args.limit]
    arm = f"vllm:{args.model}"

    def reply_fn(prompt: str) -> str:
        return chat(url, key, args.model, prompt, args.max_tokens,
                    args.timeout, args.retries)

    rows, path = ev.run(items, arm, reply_fn=reply_fn, workers=args.workers,
                        out_dir=out_dir)
    print(f"ran {len(rows)} new row(s) -> {path}")
    ev.report(out_dir, files=args.files, unseal=args.unseal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
