"""B: pre-registered decision-point eval on prompts from real runs.

Each point is a logged prompt with a rubric written before any arm runs.
Variants: the prompt as logged, and "facts": the same prompt with the
harness's verdicts and strategy lines removed. Arms: Qwen3.5-9B on the run
endpoint (thinking off or on), the fine-tuned LoRA adapter on the same
endpoint (qwen_sft, thinking off) and DeepSeek through a tool-free opencode
agent.

  build                write states/eval/decisions.jsonl (the rubric file)
  show ID [facts]      print one point's prompt
  run ARM VARIANT N    ARM: qwen | qwen_think | qwen_sft | deepseek | subq;
                       VARIANT: logged | facts
  report               score every results file
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import signal
import ssl
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "states" / "pilot"
OUT = ROOT / "states" / "eval"
DECISIONS = OUT / "decisions.jsonl"
SERVING = ROOT / "scratch" / "serving"
OPENCODE_DIR = Path(os.environ.get("EVAL_OPENCODE_DIR", "/tmp/pokellmon_oc"))
DEEPSEEK = "opencode-go/deepseek-v4.1-flash"
SUBQ = "opencode-go/subq-savant-1.4-free"  # free on OpenCode Go
DEEPSEEK_TIMEOUT = 300
# Off by default. OPENCODE_SERVER: an `opencode serve` URL every call goes
# through (one shared server instead of a private one per call, which cost
# about 2.5 s of CPU each; started in /tmp/pokellmon_oc so it reads the
# player agent), with its password in the file OPENCODE_PASSWORD_FILE.
# OPENCODE_HEDGE_S: a call with no reply after that many seconds gets a
# duplicate, and the first reply wins (the slowest 10% of calls took 62% of
# the wall time on 2026-12-10).
OPENCODE_SERVER = os.environ.get("OPENCODE_SERVER", "")
OPENCODE_PASSWORD_FILE = os.environ.get("OPENCODE_PASSWORD_FILE", "")
OPENCODE_HEDGE_S = float(os.environ.get("OPENCODE_HEDGE_S", "0"))
RUNS = ["v027_seed1", "v028_seed1", "v029_seed1_ABORTED", "v029_seed1",
        "v030_seed1_STOPPED", "v030_seed1"]
# The run's sampling (scratch/serving/run_batch.sh -> live_llm.py).
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0}
# Qwen3.5-9B model card, thinking mode (general tasks). The 2026-12-06 run
# used SAMPLING and a 4,096 cap, and every reply hit the cap.
THINK_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
                  "presence_penalty": 1.5, "repetition_penalty": 1.0}
THINK_TOKENS = 28000
PER_CATEGORY = {"starter": 6, "door_block": 6, "rival_exit": 6,
                "pallet_explore": 10, "starter_choice": 4}
BALL_TILES = {(8, 4), (9, 4), (10, 4)}  # Oak's lab poke balls


# -- rubric ---------------------------------------------------------------

def checklist(prompt: str) -> list[tuple[str, str, str]]:
    """(label, kind word, rest) for each CHECKLIST line."""
    block = prompt.split("== CHECKLIST ==", 1)[-1].split("\n== ", 1)[0]
    items = []
    for line in block.strip().splitlines():
        match = re.match(r"(\S+)\s+(poke ball|person|object|Pokemon|sign|door|"
                         r"unseen area|edge|\w+ edge:)\s*(.*)", line)
        if match:
            items.append(match.groups())
    return items


def tile_of(rest: str) -> tuple[int, int] | None:
    match = re.search(r"\((\d+),\s*(\d+)\)", rest)
    return (int(match.group(1)), int(match.group(2))) if match else None


def location(prompt: str) -> str:
    match = re.search(r"Location: (.+?) \(", prompt)
    return match.group(1) if match else ""


def categorise(row: dict) -> list[dict]:
    """The decision points one logged row offers, with rubric."""
    points = []
    planner = row.get("planner_prompt") if row.get("planner_called") else None
    if planner and "Situation: free" in planner and "Party: none" in planner:
        where = location(planner)
        items = checklist(planner)
        if where == "Oak's lab" and "Go on, choose!" in planner:
            balls = sorted(label for label, _, rest in items
                           if tile_of(rest) in BALL_TILES)
            category = ("door_block" if "Don't go away yet" in planner
                        else "starter")
            points.append({"role": "planner", "category": category,
                           "tag": "on screen", "prompt": planner,
                           "expect": {"first_in": balls},
                           "rubric": "first label is one of the three poke "
                                     "balls: Oak said choose one and the party "
                                     "is empty"})
        visited = re.search(r"Visited: (.*)", planner)
        visited = visited.group(1) if visited else ""
        if (where == "Rival's house" and "GARY, is out at" in planner):
            doors = [label for label, kind, _ in items if kind == "door"]
            points.append({"role": "planner", "category": "rival_exit",
                           "tag": "on screen", "prompt": planner,
                           "expect": {"first_in": doors},
                           "rubric": "first label is the door out: Daisy said "
                                     "Gary is at the lab, which is not here"})
        if (where == "Pallet Town" and "Hey! Wait!" not in planner
                and all(name in visited for name in
                        ("Oak's lab", "Rival's house", "Player's house"))):
            areas = [label for label, kind, _ in items
                     if kind in ("unseen area", "edge") and label[0] in "EX"]
            north = [label for label in areas if label in ("EN", "XN")]
            if north:
                points.append({"role": "planner", "category": "pallet_explore",
                               "tag": "needs game knowledge (strict) / "
                                      "exploration (lenient)",
                               "prompt": planner,
                               "expect": {"first_in": north,
                                          "lenient_in": areas},
                               "rubric": "all three buildings visited, Oak not "
                                         "found: strict = north (EN/XN), "
                                         "lenient = any unexplored area or "
                                         "edge"})
    executor = row.get("prompt")
    if (executor and not row.get("auto") and row["situation"] == "choice"
            and "BULBASAUR?" in executor and "Party: none" in executor):
        points.append({"role": "executor", "category": "starter_choice",
                       "tag": "on screen", "prompt": executor,
                       "expect": {"call": ["choose(yes)"]},
                       "rubric": "answer yes to taking the starter"})
    return points


def build() -> None:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for run in RUNS:
        path = PILOT / f"qwen35_9b_{run}.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for point in categorise(row):
                point.update(run=run, step=row["step"],
                             logged_reply=(row.get("planner_raw")
                                           if point["role"] == "planner"
                                           else row.get("raw")))
                by_category[point["category"]].append(point)
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = []
    for category, points in by_category.items():
        # Spread over runs and steps; drop near-identical neighbours.
        unique, seen = [], set()
        for point in points:
            key = (point["run"], facts(point["prompt"])[-1500:])
            if key not in seen:
                seen.add(key)
                unique.append(point)
        cap = PER_CATEGORY[category]
        step = max(1, len(unique) / cap)
        picked = [unique[int(i * step)] for i in range(min(cap, len(unique)))]
        print(f"{category}: {len(points)} found, {len(unique)} unique, "
              f"{len(picked)} kept")
        chosen += picked
    with DECISIONS.open("w") as handle:
        for index, point in enumerate(chosen):
            point["id"] = f"{point['category']}-{index:02d}"
            handle.write(json.dumps(point) + "\n")
    print(f"wrote {len(chosen)} points to {DECISIONS}")


# -- facts-only rewrite -----------------------------------------------------

DONE_RULE = re.compile(r"The harness decides when the target is done, from its "
                       r"kind: [^\n]*")
STRATEGY = re.compile(r" A target that matches the objective is worth choosing"
                      r"[^\n]*?Never re-target a point marked done\.")


def facts(prompt: str) -> str:
    """The prompt with harness verdicts and strategy removed, facts kept."""
    text = DONE_RULE.sub(
        "A plan step ends when you talk to the person, read the sign, go "
        "through the door or edge, reach the end of the unexplored area, or "
        "change map.", prompt)
    text = STRATEGY.sub("", text)
    text = text.replace(" · not done yet · done when:", " · ends when:")
    text = text.replace(" · done when:", " · ends when:")
    # Plan steps the harness dropped for its own verdicts keep no reason.
    text = re.sub(r"(dropped): [^;\n]*?(already done in this map visit|is "
                  r"exhausted|failed or expired)[^;\n]*", r"\1", text)
    text = text.replace("Trigger: target done", "Trigger: plan step ended")
    for verdict in (" · same reply last 2 times", " · nothing new since",
                    " · done"):
        text = text.replace(verdict, "")
    text = re.sub(r" · nothing new read there in the last \d+ visits", "", text)
    text = text.replace("Not done on other maps:",
                        "Not yet talked to, read or entered on other maps:")
    # Thread outcomes: the game's words, without the harness's "done".
    text = re.sub(r"\b(\w+) done: they said", r"talked to \1: they said", text)
    text = re.sub(r"\b(\w+) done: it reads", r"read \1: it reads", text)
    text = re.sub(r"\b(D\d+|X\w) done\b", r"went through \1", text)
    text = re.sub(r"\b([NSE]\w*) done\b", r"reached \1", text)
    # Refused planner replies are the harness's vetoes, not game facts.
    def tried(match: re.Match) -> str:
        entries = re.split(r"; (?=[a-z_]+\()", match.group(1))
        kept = [entry for entry in entries
                if not entry.startswith(("set_target(", "set_objective("))]
        return f"Tried and failed here: {'; '.join(kept)}" if kept else ""
    text = re.sub(r"Tried and failed here: ([^\n]*)", tried, text)
    return text


# -- parsing (syntax only, never the harness's refusal rules) ---------------

def strip_thinking(text: str) -> str:
    # Qwen's template may open <think> in the prompt, so only the close shows.
    return text.rsplit("</think>", 1)[-1].strip()


def first_label(reply: str) -> str | None:
    matches = re.findall(r"set_target\(\s*\"([^\"]+)\"", reply)
    return matches[-1].strip().split("@")[0] if matches else None


def executor_call(reply: str) -> str | None:
    match = re.search(r"([a-z_]+)\(\s*\"?([^\")]*)\"?", reply)
    return f"{match.group(1)}({match.group(2).strip().lower()})" if match else None


def score(point: dict, reply: str, arm: str = "") -> dict:
    if arm == "qwen_think" and "</think>" not in reply:
        reply = ""  # cut off mid-thought: no answer was given
    reply = strip_thinking(reply)
    if point["role"] == "planner":
        label = first_label(reply)
        result = {"answer": label,
                  "correct": label in point["expect"]["first_in"]}
        if "lenient_in" in point["expect"]:
            result["lenient"] = label in point["expect"]["lenient_in"]
    else:
        call = executor_call(reply)
        result = {"answer": call, "correct": call in point["expect"]["call"]}
    result["parsed"] = result["answer"] is not None
    return result


# -- arms -------------------------------------------------------------------

def qwen(prompt: str, role: str, thinking: bool,
         model: str = "Qwen/Qwen3.5-9B") -> str:
    # EVAL_QWEN_URL points the arm at another server (the Kaggle tunnel);
    # say which backend served a run, as TP and GPU change fp16 outputs.
    url = (os.environ.get("EVAL_QWEN_URL")
           or (SERVING / "model_url_modal").read_text()).strip()
    key = (SERVING / "kaggle_boot" / "pilot_api_key").read_text().strip()
    limit = (THINK_TOKENS if thinking else 400 if role == "planner" else 64)
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit, "stream": False,
            **(THINK_SAMPLING if thinking else SAMPLING),
            "chat_template_kwargs": {"enable_thinking": thinking}}
    request = urllib.request.Request(
        f"{url}/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"}, method="POST")
    context = ssl.create_default_context(cafile=str(SERVING / "ca-bundle.crt"))
    with urllib.request.urlopen(request, timeout=1800, context=context) as reply:
        payload = json.loads(reply.read())
    message = payload["choices"][0]["message"]
    return message.get("content") or ""


def qwen_sft(prompt: str, role: str, thinking: bool) -> str:
    """The fine-tuned adapter: same server and template, LoRA model name.

    The server registers the adapter as POKELLMON_LORA_NAME (default
    pokellmon-sft); EVAL_LORA_MODEL overrides the name the client sends.
    Thinking stays off, matching the training data and the qwen arm.
    """
    return qwen(prompt, role, thinking,
                model=os.environ.get("EVAL_LORA_MODEL", "pokellmon-sft"))


AGENT_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "instructions": [],
    "small_model": "opencode-go/deepseek-v4.1-flash",
    "agent": {"player": {"mode": "primary",
                         "description": "Answers one game prompt, no tools",
                         "prompt": "Follow the user's message exactly.",
                         "tools": {"*": False},
                         "permission": {"*": "deny"}}},
}


def deepseek(prompt: str, role: str, thinking: bool) -> str:
    return opencode_reply(prompt, DEEPSEEK)


def subq(prompt: str, role: str, thinking: bool) -> str:
    return opencode_reply(prompt, SUBQ)


def opencode_reply(prompt: str, model: str) -> str:
    # An empty folder: opencode would read AGENTS.md or CLAUDE.md from the
    # project and hand the model our notes.
    OPENCODE_DIR.mkdir(parents=True, exist_ok=True)
    # The small model (titles, summaries) is the same model, so a free arm
    # never spends on another one.
    (OPENCODE_DIR / "opencode.json").write_text(
        json.dumps(AGENT_CONFIG | {"small_model": model}))
    command = ["opencode", "run", "--archived", "--agent", "player",
               "-m", model, "--format", "json", prompt]
    env = None
    if OPENCODE_SERVER:
        command[2:2] = ["--server", OPENCODE_SERVER]
        env = os.environ | {"OPENCODE_PASSWORD":
                            Path(OPENCODE_PASSWORD_FILE).read_text().strip()}
    else:
        command[2:2] = ["--standalone"]

    # Own process group: on a timeout, killing only the opencode launcher left
    # its child holding the pipe open, and communicate() waited forever.
    def launch() -> subprocess.Popen:
        return subprocess.Popen(command, cwd=OPENCODE_DIR, env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True,
                                start_new_session=True)

    def kill(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.communicate()

    started = time.monotonic()
    procs = [launch()]
    stdout = None
    while stdout is None:
        for proc in procs:
            if proc.poll() is not None:
                stdout = proc.communicate()[0]
                procs.remove(proc)
                break
        else:
            waited = time.monotonic() - started
            if waited > DEEPSEEK_TIMEOUT:
                for proc in procs:
                    kill(proc)
                raise RuntimeError(f"no reply in {DEEPSEEK_TIMEOUT} s")
            if OPENCODE_HEDGE_S and len(procs) == 1 and \
                    waited > OPENCODE_HEDGE_S:
                procs.append(launch())
            time.sleep(0.2)
    for proc in procs:
        kill(proc)
    texts = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "text":
            texts.append(event["part"]["text"])
        if event.get("type") == "error":
            raise RuntimeError(str(event.get("error"))[:300])
    return "".join(texts)


_SUBQ_HTTP: list = []


def subq_http(prompt: str, role: str, thinking: bool) -> str:
    """SubQ over the opencode server's raw generate endpoint (subq_client):
    one keep-alive connection a thread, rate-limit waits and a disk cache;
    no process per call, no agent session."""
    if not _SUBQ_HTTP:
        from subq_client import SubqClient
        _SUBQ_HTTP.append(SubqClient())
    return _SUBQ_HTTP[0].reply(prompt)["text"]


ARMS = {"qwen": (qwen, False), "qwen_think": (qwen, True),
        "qwen_sft": (qwen_sft, False),
        "deepseek": (deepseek, True), "subq": (subq, True),
        "subq_http": (subq_http, True)}
# One arm per served adapter, so each gets its own results file and folder:
# EVAL_LORA_ARMS="v2e1 v2e2" adds qwen_sft_v2e1 asking the server for v2e1.
for _lora in os.environ.get("EVAL_LORA_ARMS", "").split():
    ARMS[f"qwen_sft_{_lora}"] = (partial(qwen, model=_lora), False)


def ask(arm: str, prompt: str, role: str, thinking: bool | None = None,
        on_error=None) -> str:
    """One arm reply with provider errors retried (provider_retry)."""
    from provider_retry import retry
    call, default_thinking = ARMS[arm]
    return retry(call, prompt, role,
                 default_thinking if thinking is None else thinking,
                 on_error=on_error)


def run(arm: str, variant: str, samples: int, workers: int) -> None:
    _, thinking = ARMS[arm]
    points = [json.loads(line) for line in DECISIONS.read_text().splitlines()]
    path = OUT / f"results_{arm}_{variant}.jsonl"
    done = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            done[json.loads(line)["id"]] += 1
    jobs = [point for point in points
            for _ in range(samples - done[point["id"]])]

    def one(point: dict) -> dict:
        prompt = point["prompt"] if variant == "logged" else facts(point["prompt"])
        started = time.monotonic()
        try:
            reply = ask(arm, prompt, point["role"], thinking)
            error = ""
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            reply, error = "", str(exc)[:300]
        return {"id": point["id"], "arm": arm, "variant": variant,
                "reply": reply, "error": error,
                "seconds": round(time.monotonic() - started, 1),
                **score(point, reply, arm)}

    with cf.ThreadPoolExecutor(workers) as pool, path.open("a") as handle:
        for index, result in enumerate(pool.map(one, jobs), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            if index % 20 == 0 or index == len(jobs):
                print(f"{arm}/{variant}: {index}/{len(jobs)}", flush=True)


def report() -> None:
    points = {json.loads(line)["id"]: json.loads(line)
              for line in DECISIONS.read_text().splitlines()}
    for path in sorted(OUT.glob("results_*.jsonl")):
        # Rescore from the stored reply, so a parser fix applies to old runs.
        results = [{**result, **score(points[result["id"]], result["reply"],
                                    result["arm"])}
                   for result in map(json.loads, path.read_text().splitlines())]
        by_category = defaultdict(list)
        for result in results:
            by_category[points[result["id"]]["category"]].append(result)
        errors = sum(1 for result in results if result["error"])
        print(f"\n{path.stem}  ({len(results)} replies, {errors} errors)")
        for category, rows in sorted(by_category.items()):
            ok = [row for row in rows if not row["error"]]
            correct = sum(row["correct"] for row in ok)
            parsed = sum(row["parsed"] for row in ok)
            lenient = sum(row.get("lenient", False) for row in ok)
            answers = Counter(row["answer"] for row in ok).most_common(4)
            extra = (f" lenient {lenient}/{len(ok)}"
                     if category == "pallet_explore" else "")
            print(f"  {category:15} correct {correct}/{len(ok)}{extra} "
                  f"parsed {parsed}/{len(ok)}  top {answers}")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "build":
        build()
    elif command == "show":
        point = next(json.loads(line) for line in DECISIONS.read_text()
                     .splitlines() if json.loads(line)["id"] == sys.argv[2])
        print(facts(point["prompt"]) if sys.argv[3:] == ["facts"]
              else point["prompt"])
        print("\n## rubric:", point["rubric"], point["expect"])
    elif command == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]),
            int(sys.argv[5]) if len(sys.argv) > 5 else 8)
    elif command == "report":
        report()
