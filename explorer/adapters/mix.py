"""SFT training mixes: ``sft_mix_v2`` (and v1).

Files: states/sft/mix/<v>/train.jsonl and val.jsonl (chat pairs: one user message,
one assistant message), meta.jsonl (one row per example, in file order per split:
split, index, source, origin, seed, id, step, situation, label_kind, target,
reason) and report.txt (the build's counts). Writer: spike/build_sft_mix.py.

This is training data, not an eval: nothing is scored. The page measures what is
in the mix (counts, label triviality, duplicate prompts, prompt lengths) and each
case is one training example.

Case ids: "<split>-<index>", e.g. "train-0" or "val-149" (the index in that
split's file, as meta.jsonl records it).

Links: a row's tag "open:<sid>/<case>/<arm>/<step>" points at the same example in
the source it was exported from, when the join is possible:
  planner   sft_planner_subq_*   case = the world seed, arm "subq", step = harness step
  battle    sft_battle_solver    case = the battle seed, arm "label", step = the
                                 timeline Step of that decision (= len(replies_before))
  executor  sft_executor_v1-3    case = the point id (<seed>-<nn>), arm "subq"
                                 (or "scripted" for an executor_v* origin), step 0
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .. import cache, paths
from ..paths import STATES, rel
from . import battle_stats as S
from .base import Adapter, NotFound

MIX = STATES / "sft" / "mix"

_ORIGINS: dict = {}


def _origin_adapter(sid: str):
    """The origin source's adapter, the server's instance when it has one."""
    if sid in _ORIGINS:
        return _ORIGINS[sid]
    try:
        from ..server import ADAPTERS
    except Exception:  # noqa: BLE001 - never let the join take the page down
        ADAPTERS = {}
    if sid in ADAPTERS:
        _ORIGINS[sid] = ADAPTERS[sid]
        return _ORIGINS[sid]
    from .battle import adapters as battle_adapters
    from .world import adapters as world_adapters
    found = {a.sid: a for a in [*battle_adapters(), *world_adapters()]}
    _ORIGINS.update(found)
    if sid not in _ORIGINS:
        raise NotFound(f"origin source {sid} is not in the explorer")
    return _ORIGINS[sid]


def _origin_sid(meta: dict) -> str | None:
    origin = meta.get("origin") or ""
    if origin.startswith("planner"):
        return f"sft_{origin}"
    if origin.startswith("battle"):
        return "sft_battle_solver"
    if origin.startswith("executor"):
        version = (origin.rsplit("_v", 1)[-1] if origin.startswith("executor_subq")
                   else origin.rsplit("v", 1)[-1])
        return f"sft_executor_v{version}"
    return None


def _signature(files: list[Path]) -> str:
    parts = []
    for path in files:
        try:
            st = path.stat()
        except OSError:
            parts.append(f"{path.name}:missing")
            continue
        parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def _short(text: str, n: int = 70) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


class SftMix(Adapter):
    kind = "executor_point"
    public = True

    def __init__(self, sid: str, title: str, version: str) -> None:
        self.sid, self.title, self.version = sid, title, version
        self.group = "dataset"
        self.question = "What exactly goes into fine-tuning?"
        self.dir = MIX / version
        self._data = None
        self._sig = None
        self._links: dict[int, str | None] = {}
        self._page = None

    # -- data ------------------------------------------------------------------------------------
    def _files(self) -> list[Path]:
        return [self.dir / "train.jsonl", self.dir / "val.jsonl", self.dir / "meta.jsonl"]

    def data(self) -> dict:
        sig = _signature(self._files())
        if self._data is not None and sig == self._sig:
            return self._data
        metas = S.read_jsonl(self.dir / "meta.jsonl")
        examples = []
        for split in ("train", "val"):
            rows = S.read_jsonl(self.dir / f"{split}.jsonl")
            part = [m for m in metas if m["split"] == split]
            if len(rows) != len(part):
                raise RuntimeError(f"{self.sid}: {split}.jsonl has {len(rows)} rows but meta.jsonl "
                                   f"{len(part)} for that split")
            for index, (row, meta) in enumerate(zip(rows, part)):
                if meta.get("index") != index:
                    raise RuntimeError(f"{self.sid}: meta {split} row {index} has index {meta.get('index')}")
                messages = row["messages"]
                prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "assistant")
                reply = next((m["content"] for m in messages if m["role"] == "assistant"), "")
                examples.append({"split": split, "index": index, "meta": meta,
                                 "messages": messages, "prompt": prompt, "reply": reply,
                                 "case_id": f"{split}-{index}", "line": index + 1})
        prompts = Counter(e["prompt"] for e in examples)
        replies = Counter(e["reply"] for e in examples)
        self._data = {"examples": examples, "by_case": {e["case_id"]: e for e in examples},
                      "prompt_counts": prompts, "reply_counts": replies, "sig": sig}
        self._sig = sig
        self._links = {}
        return self._data

    # -- links -----------------------------------------------------------------------------------
    def link(self, ex: dict) -> str | None:
        """The "open:..." tag for this example, or None when the join is not possible."""
        key = (ex["split"], ex["index"])
        if key in self._links:
            return self._links[key]
        meta = ex["meta"]
        sid = _origin_sid(meta)
        link = None
        if sid:
            try:
                if meta["source"] == "planner":
                    link = f"open:{sid}/{meta['seed']}/subq/{meta['step']}"
                elif meta["source"] == "battle":
                    step = self._battle_step(meta["seed"], meta["step"])
                    if step is not None:
                        link = f"open:{sid}/{meta['seed']}/label/{step}"
                else:
                    origin = _origin_adapter(sid)
                    pid = origin.find_point(meta["seed"], meta["step"], ex["prompt"])
                    if pid:
                        arm = "subq" if (meta.get("origin") or "").startswith("executor_subq") else "scripted"
                        link = f"open:{sid}/{pid}/{arm}/0"
            except Exception:  # noqa: BLE001 - a missing origin means no link, said in the title
                link = None
        self._links[key] = link
        return link

    _battle_steps: dict[int, dict[int, int]] = {}

    def _battle_step(self, seed: int, decision: int) -> int | None:
        """The timeline Step of decision ``decision`` in the SFT battle set.

        replay_sft emits one Step per harness turn, so a decision's Step is the
        number of replies fed before it (its stored ``replies_before``).
        """
        if seed not in self._battle_steps:
            mapping = {}
            path = STATES / "sft" / "battle_solver" / "scenarios" / f"{seed}.jsonl"
            if path.exists():
                for row in S.read_jsonl(path):
                    if row.get("kind") == "decision":
                        mapping[row["index"]] = len(row.get("replies_before") or [])
            self._battle_steps[seed] = mapping
        return self._battle_steps[seed].get(decision)

    # -- summary / page ----------------------------------------------------------------------------
    def summary(self) -> dict:
        d = self.data()
        return {"id": self.sid, "title": self.title, "group": self.group, "kind": self.kind,
                "question": self.question, "public": True, "n_cases": len(d["examples"]),
                "arms": [{"id": "example", "label": "Training example", "role": "label_source",
                          "gloss": "One chat pair (prompt, target reply) exactly as written to "
                                   "train.jsonl or val.jsonl.", "n": len(d["examples"])}]}

    def page(self) -> dict:
        sig = self.data()["sig"]
        if self._page is None or self._page.get("_sig") != sig:
            out = cache.cached((f"{self.sid}-page-v1", sig), self._build_page)
            self._page = dict(out, _sig=sig)
        return {k: v for k, v in self._page.items() if k != "_sig"}

    def _src(self, rows: str, note: str | None = None) -> dict:
        return S.src(self.dir / "train.jsonl", rows=rows, note=note)

    def _count(self, n: int, total: int, rows: str) -> dict:
        return S.stat(float(n), total, "count", self._src(rows))

    def _build_page(self) -> dict:
        d = self.data()
        examples = d["examples"]
        total = len(examples)
        doc = paths.ROOT / "spike" / "build_sft_mix.py"
        explain = {
            "what": ("Every example in the SFT training mix: the chat pairs written to train.jsonl "
                     "and val.jsonl, joined one to one with their meta row (source, origin, seed, "
                     "step, situation, label kind). It is the exact data a fine-tuning run sees, "
                     "nothing more: this page is for checking what went in, not for scoring. "
                     "Counts are the rows in the files (after the executor go_to cap; the build "
                     "report's 'capped' column is before it)."),
            "scoring_rule": ("None: these are training examples, not eval cases. The assistant "
                             "message is the training target. Counts are of the rows as written, "
                             "after the build's dedupe, caps and 5% split (spike/build_sft_mix.py), "
                             "so they are the mix's, not the raw sources'."),
            "rule_source": S.src(doc, "dedupe, caps, split, meta.jsonl"),
            "cannot_show": [
                "Whether training on this mix helps: that needs the SFT run and its evals.",
                "The mix's selection re-derived from the sources: the files are taken as built.",
                "Token counts: the v2 build ran with --no-tokens (its report says so).",
                "Why a particular row was picked for training (the planner's credit, the battle's "
                "strategic filter): only the meta row's reason is recorded here.",
            ],
        }
        return {"summary": self.summary(), "explain": explain, "comparisons": [],
                "breakdowns": self._breakdowns(), "cases": self._case_rows()}

    def _rows(self, counter: Counter, total: int, rows: str,
              limit: int | None = None, label=lambda k: k) -> list[dict]:
        items = counter.most_common(limit)
        return [{"key": str(k), "label": label(k),
                 "per_arm": {"example": self._count(v, total, rows)}} for k, v in items]

    def _breakdowns(self) -> list[dict]:
        d = self.data()
        examples = d["examples"]
        total = len(examples)
        out = []
        for by, field in (("source", "source"), ("origin", "origin"), ("label_kind", "label_kind"),
                          ("situation", "situation"), ("split", "split")):
            counter = Counter(e["meta"].get(field, "?") for e in examples)
            out.append({"by": by, "rows": self._rows(counter, total, f"meta.jsonl field {field}")})
        replies = d["reply_counts"]
        top = self._rows(replies, total, "assistant messages, exact text",
                         limit=20, label=lambda k: _short(k, 80))
        top.append({"key": "__distinct__", "label": "distinct assistant replies",
                    "per_arm": {"example": self._count(len(replies), total, "distinct replies")}})
        repeated = sum(c for c in replies.values() if c > 1)
        top.append({"key": "__repeated__",
                    "label": "examples whose reply occurs more than once (the triviality share)",
                    "per_arm": {"example": self._count(repeated, total, "repeated replies")}})
        top.append({"key": "__repeat_share__",
                    "label": "share of examples whose reply occurs more than once",
                    "per_arm": {"example": S.stat(repeated / total, total, "fraction",
                                                 self._src("repeated replies"))}})
        out.append({"by": "assistant reply (top 20)", "rows": top})
        prompts = d["prompt_counts"]
        dup = {p: c for p, c in prompts.items() if c > 1}
        rows = [{"key": "__groups__", "label": "distinct prompts that occur more than once",
                 "per_arm": {"example": self._count(len(dup), total, "duplicate prompt groups")}},
                {"key": "__extra__", "label": "examples that repeat an earlier prompt (beyond the first copy)",
                 "per_arm": {"example": self._count(sum(c - 1 for c in dup.values()), total,
                                                    "duplicate prompt copies")}}]
        for prompt, count in sorted(dup.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
            rows.append({"key": hashlib.sha1(prompt.encode()).hexdigest()[:10],
                         "label": f"{count}x {_short(prompt, 70)}",
                         "per_arm": {"example": self._count(count, total, "exact prompt text")}})
        out.append({"by": "duplicate prompts", "rows": rows})
        lengths = sorted(len(e["prompt"]) for e in examples)
        edges = (1000, 2000, 3000, 4000, 6000, 8000, 10000)
        buckets = Counter()
        for n in lengths:
            label = next((f"< {edge} chars" for edge in edges if n < edge), None) or f">= {edges[-1]} chars"
            buckets[label] += 1
        order = [f"< {edge} chars" for edge in edges] + [f">= {edges[-1]} chars"]
        rows = [{"key": label, "label": label,
                 "per_arm": {"example": self._count(buckets.get(label, 0), total, "prompt length in chars")}}
                for label in order if buckets.get(label)]
        for name, value in (("min", lengths[0]), ("median", lengths[len(lengths) // 2]),
                            ("p95", lengths[int(0.95 * (len(lengths) - 1))]), ("max", lengths[-1])):
            rows.append({"key": name, "label": f"{name} prompt length (chars)",
                         "per_arm": {"example": S.stat(float(value), total, "count", self._src("prompt chars"))}})
        out.append({"by": "prompt length (chars)", "rows": rows})
        return out

    def arm_case(self, ex: dict) -> dict:
        d = self.data()
        flags = []
        n_prompt = d["prompt_counts"][ex["prompt"]]
        n_reply = d["reply_counts"][ex["reply"]]
        if n_prompt > 1:
            flags.append(f"prompt shared with {n_prompt - 1} other example(s)")
        if n_reply > 1:
            flags.append(f"reply shared with {n_reply - 1} other example(s)")
        link = self.link(ex)
        if link:
            flags.append(link)
        return {"outcome": "training example", "ok": None, "steps": 1, "bad_steps": 0,
                "flags": flags}

    def _case_rows(self) -> list[dict]:
        d = self.data()
        out = []
        for ex in d["examples"]:
            meta = ex["meta"]
            tags = [meta.get("source", "?"), meta.get("origin", "?"), meta.get("label_kind", "?")]
            link = self.link(ex)
            if link:
                tags.append(link)
            out.append({"case_id": ex["case_id"], "title": self._title(ex), "tags": tags,
                        "situation": meta.get("situation", "?"),
                        "per_arm": {"example": self.arm_case(ex)}})
        return out

    def _title(self, ex: dict) -> str:
        meta = ex["meta"]
        return (f"{meta.get('source', '?')}: {meta.get('label_kind', '?')} in "
                f"{meta.get('situation', '?')} ({_short(ex['reply'], 30)})")

    # -- one case ----------------------------------------------------------------------------------
    def _example(self, case_id: str) -> dict:
        ex = self.data()["by_case"].get(case_id)
        if ex is None:
            raise NotFound(f"no example {case_id} in {self.sid} (expected <split>-<index>)")
        return ex

    def case(self, case_id: str) -> dict:
        ex = self._example(case_id)
        meta = ex["meta"]
        link = self.link(ex)
        note = (f"{meta.get('source', '?')} example from {meta.get('origin', '?')}, world or "
                f"battle seed {meta.get('seed')}, step {meta.get('step')}, situation "
                f"{meta.get('situation')}, label {meta.get('label_kind')}"
                + (f"; origin {link}" if link else "; no origin link"))
        return {"sid": self.sid, "case_id": case_id, "title": self._title(ex),
                "setup": {"kind": "point", "seed": int(meta.get("seed") or 0), "note": note},
                "arms": ["example"]}

    # -- timeline ---------------------------------------------------------------------------------
    def timeline(self, case_id: str, arm: str) -> dict:
        if arm != "example":
            raise NotFound(f"unknown arm {arm}")
        return cache.cached((f"{self.sid}-timeline-v1", case_id),
                            lambda: self._build_timeline(self._example(case_id)))

    def _origin_step(self, ex: dict) -> tuple[dict | None, str, str]:
        """(origin Step, origin description, failure reason)."""
        link = self.link(ex)
        if not link:
            return None, "no origin link", "the join to the origin source is not possible"
        _, rest = link.split(":", 1)
        sid, case, arm, step = rest.split("/")
        try:
            origin = _origin_adapter(sid)
            timeline = origin.timeline(case, arm)
        except Exception as exc:  # noqa: BLE001 - the origin timeline is a join, not the point
            return None, link, f"{type(exc).__name__}: {exc}"
        steps = timeline.get("steps") or []
        found = next((s for s in steps if (s.get("seen") or {}).get("prompt") == ex["prompt"]), None)
        if found is None:
            index = int(step)
            found = steps[index] if 0 <= index < len(steps) else None
        if found is None:
            return None, link, f"{sid} has no step for this example"
        return found, f"{sid} step {found.get('i')} ({found.get('t_label')})", ""

    def _build_timeline(self, ex: dict) -> dict:
        meta = ex["meta"]
        origin_step, origin_text, failure = self._origin_step(ex)
        checks = [
            {"name": "meta row matches the chat example", "recorded": f"{ex['split']}-{ex['index']}",
             "replayed": f"{meta.get('split')}-{meta.get('index')}", "ok":
                 meta.get("split") == ex["split"] and meta.get("index") == ex["index"]},
            {"name": "origin step joined", "recorded": origin_text,
             "replayed": "found" if origin_step is not None else failure,
             "ok": origin_step is not None},
        ]
        state = origin_step["state"] if origin_step is not None else None
        if state is None:
            raise NotFound(f"{self.sid}/{ex['case_id']}: the origin state is unavailable ({failure})")
        link = self.link(ex)
        role = {"planner": "planner", "battle": "battle"}.get(meta.get("source"), "executor")
        step = {
            "i": 0, "t_label": f"example {ex['case_id']}", "role": role, "decision": True,
            "seen": {"prompt": ex["prompt"]},
            "reply": {"raw": ex["reply"] or None, "reasoning": None,
                      "reasoning_missing": "training target: no reasoning",
                      "parsed": ex["reply"] or None, "valid": True},
            "result": {"text": "training example; see origin " + (link or "(no link)"),
                       "events": [{"type": "link", "text": link}] if link else []},
            "state": state, "hidden": [],
            "source": S.src(self.dir / f"{ex['split']}.jsonl",
                            f"line {ex['line']}, split {ex['split']}, index {ex['index']}"),
        }
        notes = ["This is one training example as written by spike/build_sft_mix.py: the user "
                 "message is the prompt, the assistant message is the training target. No model "
                 "was run on it here. Every mix row has exactly one user message, so the prompt "
                 "is that message byte for byte (several would be joined with a blank line).",
                 "The state is the origin source's Step state (joined by exact prompt text), not "
                 "a replay of its own.",
                 f"Origin: {origin_text}." if origin_step is not None else f"Origin unavailable: {failure}.",
                 "The mix files record no commit; the build report is "
                 f"{rel(self.dir / 'report.txt')}."]
        return {"sid": self.sid, "case_id": ex["case_id"], "arm": "example",
                "verified": {"ok": all(c["ok"] for c in checks), "checks": checks},
                "commit": None, "recorded": self.arm_case(ex), "steps": [step], "notes": notes}


def adapters() -> list:
    return [SftMix("sft_mix_v2", "SFT training mix (v2)", "v2"),
            SftMix("sft_mix_v1", "SFT training mix (v1)", "v1")]
