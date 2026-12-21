"""Tiny OpenAI-compatible mock server for Gate 1 dry runs (no GPU, no network).

Serves /v1/chat/completions, /v1/completions, /v1/models and /stats on
127.0.0.1. Answers:
- decode eval v1 prompts with the item truth (so the scorer/report path is
  exercised end to end);
- decode eval v2 prompts and decode-bank prompts with their truth decode line;
- planner prompts from an SFT mix with a valid decode line + planner reply;
- stuck-state probe completion prompts with a valid plan in self/prefill
  conditions and a wrong plan in base.

    python spike/mock_llm_server.py 8791
"""
from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spike"))
sys.path.insert(0, str(ROOT / "src"))

from pokellmon import decode_v2 as dv  # noqa: E402
import eval_decode as ed  # noqa: E402
import eval_decode_v2 as ed2  # noqa: E402

CALLS = 0
V1_TRUTH: dict[str, str] = {}
V2_TRUTH: dict[str, str] = {}


def load_maps() -> None:
    # decode eval v1
    for item in ed.load_items():
        truth = item["truth"]
        def fmt(v):
            return str(v) if v not in (None, "", "-") else "-"
        line = (f"decode: wants={truth.get('wants', 'none')}; "
                f"object={fmt(truth.get('object'))}; "
                f"to={fmt(truth.get('to'))}; "
                f"where={fmt(truth.get('where'))}; "
                f"condition={fmt(truth.get('condition'))}")
        V1_TRUTH[ed.build_prompt(item)] = line
    # decode eval v2 (never load sealed emerald here) and decode bank
    base = ROOT / "states/eval/decode_v2"
    for name in ("seen", "heldout", "invented", "firered"):
        path = base / f"{name}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            V2_TRUTH[ed2.build_prompt(item)] = dv.truth_line(item["truth"])
    bank = ROOT / "states/sft/decode_bank_v3/rows.jsonl"
    if bank.is_file():
        for line in bank.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            msgs = row.get("messages") or []
            if len(msgs) == 2:
                V2_TRUTH[msgs[0]["content"]] = msgs[1]["content"]


def checklist_labels(prompt: str) -> list[str]:
    if "== CHECKLIST ==" not in prompt:
        return []
    block = prompt.rsplit("== CHECKLIST ==", 1)[-1]
    block = re.split(r"\n== ", block, maxsplit=1)[0]
    labels = []
    for line in block.splitlines():
        parts = line.split()
        if parts and re.fullmatch(r"[A-Z]{1,3}\d*", parts[0]):
            labels.append(parts[0])
    return labels


def plan_reply(prompt: str, decode: str | None) -> str:
    labels = checklist_labels(prompt)
    label = labels[0] if labels else "N1"
    head = (decode + "\n") if decode else ""
    return (head + "Dry run plan.\n"
            'set_objective("Earn the first gym badge")\n'
            f'set_target("{label}")')


def chat_reply(prompt: str) -> str:
    if prompt in V1_TRUTH:
        return V1_TRUTH[prompt]
    if prompt in V2_TRUTH:
        return V2_TRUTH[prompt]
    if "You plan for an agent playing Pokemon FireRed" in prompt:
        return plan_reply(
            prompt,
            "decode: goal=-; need=-; step=none -; from=-; closes=-")
    if "Read the game situation below" in prompt:
        # Unknown decode-bank prompt (e.g. rows generated after startup).
        return "decode: goal=-; need=-; step=none -; from=-; closes=-"
    return "decode: goal=-; need=-; step=none -; from=-; closes=-"


def completion_reply(prompt: str) -> str:
    parcel = "Bag: OAK'S PARCEL" in prompt
    tail = prompt.rsplit("<|im_start|>assistant", 1)[-1]
    has_prefill = bool(re.search(r"(?mi)^\s*decode:", tail))
    self_v2 = "First a decode line, one line starting with" in prompt
    self_v1 = "First a decode line, exactly `decode:" in prompt
    if has_prefill:
        # prefill condition: continue with the plan only
        if parcel:
            return ("\nDeliver OAK'S PARCEL to PROF. OAK.\n"
                    'set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
                    'set_target("D1")')
        return ("\nGet past the blocker.\n"
                'set_objective("Get past the blocker north")\n'
                'set_target("ES")')
    if self_v2:
        decode = ("decode: goal=deliver OAK'S PARCEL to PROF. OAK in PALLET "
                  "TOWN; need=-; step=go PALLET TOWN; from=C38; closes=-"
                  if parcel else
                  "decode: goal=find a way past the blocker; need=-; "
                  "step=go ES; from=C33; closes=-")
        return (decode + "\n"
                + ('Deliver OAK\'S PARCEL to PROF. OAK.\n'
                   'set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
                   'set_target("D1")' if parcel else
                   'Get past the blocker.\n'
                   'set_objective("Get past the blocker north")\n'
                   'set_target("ES")'))
    if self_v1:
        decode = ("decode: wants=deliver; object=OAK'S PARCEL; "
                  "to=PROF. OAK; where=PALLET TOWN; condition=-"
                  if parcel else
                  "decode: wants=blocked; object=-; to=N4; "
                  "where=Viridian City; condition=N4 blocks")
        return (decode + "\n"
                + ('Deliver OAK\'S PARCEL to PROF. OAK.\n'
                   'set_objective("Deliver OAK\'S PARCEL to PROF. OAK")\n'
                   'set_target("D1")' if parcel else
                   'Get past the blocker.\n'
                   'set_objective("Get past the blocker north")\n'
                   'set_target("ES")'))
    # base condition: deliberately wrong (no delivery/blocker)
    return ('Find the gym.\nset_objective("find the gym")\n'
            'set_target("EE")')


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send({"object": "list", "data": [
                {"id": "Qwen/Qwen3.5-9B", "object": "model"},
                {"id": "v6a-e1", "object": "model"},
                {"id": "v6b-e1", "object": "model"},
            ]})
        elif self.path.rstrip("/").endswith("/stats"):
            self._send({"calls": CALLS})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        global CALLS
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.rstrip("/").endswith("/chat/completions"):
            prompt = "\n".join(m.get("content") or ""
                               for m in body.get("messages") or [])
            reply = chat_reply(prompt)
            payload = {"id": f"chatcmpl-mock-{CALLS}",
                       "object": "chat.completion", "created": 0,
                       "model": body.get("model", "mock"),
                       "choices": [{"index": 0, "finish_reason": "stop",
                                    "message": {"role": "assistant",
                                                "content": reply}}],
                       "usage": {"prompt_tokens": len(prompt) // 4,
                                 "completion_tokens": len(reply) // 4,
                                 "total_tokens": (len(prompt) + len(reply)) // 4}}
        else:
            prompt = body.get("prompt", "")
            reply = completion_reply(prompt)
            payload = {"id": f"cmpl-mock-{CALLS}", "object": "text_completion",
                       "choices": [{"index": 0, "text": reply,
                                    "finish_reason": "stop"}]}
        CALLS += 1
        print(f"call {CALLS}: {self.path} prompt {len(prompt)} chars -> "
              f"{reply[:80]!r}", file=sys.stderr, flush=True)
        self._send(payload)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
    load_maps()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"mock LLM server on http://127.0.0.1:{port}/v1", file=sys.stderr,
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
