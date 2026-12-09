"""Local smoke test for the SFT data path and the LoRA loop (CPU/MPS).

Two proofs, on this dev machine, with no CUDA and no 9B weights:

1. Masking: the real Qwen3.5-9B tokenizer renders one real planner example
   with the same chat template and kwargs the server uses
   (``enable_thinking=False``).  The script prints the token counts and
   decodes both regions: the masked region is the prompt, and the unmasked
   region is exactly the assistant reply.
2. Training: the smallest Qwen3.5 checkpoint (0.8B) is LoRA-tuned for 5
   optimizer steps through ``train/sft_lora.py``; the loss must be finite,
   the adapter must be written, and it must reload with identical weights
   and produce a finite loss again.

    HF_HOME=$PWD/scratch/hf .venv/bin/python3.14 train/smoke_test.py

Downloads stay in the repo (``scratch/hf``): the 9B tokenizer files only,
plus the 0.8B weights (~1.6 GB).  No 9B weights are fetched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Keep every download inside the repo unless the caller says otherwise.
os.environ.setdefault("HF_HOME", str(ROOT / "scratch" / "hf"))
sys.path.insert(0, str(Path(__file__).parent))

import sft_lora  # noqa: E402


def first_example(path: Path) -> list[dict]:
    with path.open() as handle:
        return json.loads(handle.readline())["messages"]


def masking_proof(tokenizer, messages: list[dict]) -> dict:
    """Token counts and the decoded masked/unmasked regions."""
    example = sft_lora.encode_example(tokenizer, messages, max_len=10**9,
                                      enable_thinking=False)
    ids, labels = example["input_ids"], example["labels"]
    prompt_len = 0
    while prompt_len < len(labels) and labels[prompt_len] == -100:
        prompt_len += 1
    reply_ids = [token for token, label in zip(ids, labels)
                 if label != -100]
    decoded_prompt = tokenizer.decode(ids[:prompt_len],
                                      skip_special_tokens=True)
    decoded_reply = tokenizer.decode(reply_ids, skip_special_tokens=True)
    expected = messages[-1]["content"]
    assert all(label == -100 for label in labels[:prompt_len]), \
        "a prompt token is not masked"
    assert all(label != -100 for label in labels[prompt_len:]), \
        "an assistant token is masked"
    print("\n== masking proof ==")
    print(f"tokens: total {len(ids)}, prompt {prompt_len} (all masked), "
          f"reply {len(reply_ids)} (all loss)")
    print(f"masked region ends with: ...{decoded_prompt[-160:]!r}")
    print(f"unmasked region decodes to: {decoded_reply!r}")
    print(f"assistant content was:      {expected!r}")
    exact = decoded_reply.strip() == expected.strip()
    print(f"unmasked region equals the reply: {exact}")
    return {"total": len(ids), "prompt": prompt_len, "reply": len(reply_ids),
            "exact": exact}


def train_steps(tiny_model: str, data: Path, out: Path, steps: int) -> dict:
    """Run the real trainer for a few steps on a short subset of the data.

    Prompts are cut to their last 1000 characters here (the tail holds the
    checklist and the reply) only so the CPU steps are fast; the masking
    proof above uses a full, untruncated example.
    """
    subset = out / "subset.jsonl"
    with data.open() as handle, subset.open("w") as small:
        for index, line in enumerate(handle):
            if index >= 12:
                break
            messages = json.loads(line)["messages"]
            messages = [{**message,
                         "content": (message["content"][-1000:]
                                     if message["role"] == "user"
                                     else message["content"])}
                        for message in messages]
            small.write(json.dumps({"messages": messages}) + "\n")
    argv = [
        "--train", str(subset), "--model", tiny_model,
        "--max-seq-len", "512", "--max-steps", str(steps),
        "--batch-size", "1", "--grad-accum", "1", "--lr", "1e-3",
        "--lora-r", "4", "--lora-alpha", "8",
        "--target-modules", "q_proj,k_proj,v_proj,o_proj",
        "--dtype", "fp32", "--no-grad-checkpointing",
        "--logging-steps", "1", "--save-steps", str(steps),
        "--out", str(out / "run"), "--backend", "trl",
    ]
    print(f"\n== {steps} optimizer steps on {tiny_model} ==")
    code = sft_lora.main(argv)
    record = json.loads((out / "run" / "run_config.json").read_text())
    losses = [row["loss"] for row in map(json.loads,
              (out / "run" / "metrics.jsonl").read_text().splitlines())
              if "loss" in row]
    print(f"exit {code}; losses {[round(loss, 4) for loss in losses]}")
    import math
    assert code == 0 and losses and all(math.isfinite(loss) for loss in losses)
    return {"losses": losses, "train_loss_last": record["final"]
            ["train_loss_last"]}


def reload_check(tiny_model: str, adapter: Path, tokenizer) -> dict:
    """Reload the saved adapter and run one batch through it."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(tiny_model,
                                                dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    messages = first_example(ROOT / "states" / "sft" / "planner" /
                             "train.jsonl")
    example = sft_lora.encode_example(tokenizer, messages, max_len=10**9,
                                      enable_thinking=False)
    batch = {key: torch.tensor([value]) for key, value in example.items()}
    with torch.no_grad():
        loss = model(**batch).loss.item()
    # PEFT's state_dict names the adapter "default" while save_pretrained
    # strips it from the file keys, so map one to the other before comparing.
    state = model.state_dict()

    def state_key(key: str) -> str:
        for part in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
            if f".{part}.weight" in key:
                return key.replace(f".{part}.weight", f".{part}.default.weight")
        return key

    from safetensors.torch import load_file
    on_disk = load_file(str(adapter / "adapter_model.safetensors"))
    same = (bool(on_disk) and all(
        state_key(key) in state
        and torch.equal(state[state_key(key)].cpu(), value)
        for key, value in on_disk.items()))
    print(f"\n== reload ==\nreloaded adapter loss {loss:.4f} (finite: "
          f"{loss == loss}); weights equal to the saved file: {same}")
    assert loss == loss and same
    return {"loss": loss, "weights_equal": same}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen3.5-9B",
                        help="the serving model's tokenizer (small download)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B",
                        help="<1B Qwen-family model for the training steps")
    parser.add_argument("--data", default=str(ROOT / "states" / "sft" /
                                             "planner" / "train.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "scratch" / "sft-smoke"))
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model)
    messages = first_example(Path(args.data))
    mask = masking_proof(tokenizer, messages)

    train = train_steps(args.model, Path(args.data), out, args.steps)
    reloaded = reload_check(args.model, out / "run", tokenizer)
    summary = {"masking": mask, "training": train, "reload": reloaded}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSMOKE TEST PASSED", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
