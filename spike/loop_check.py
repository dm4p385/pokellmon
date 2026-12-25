"""RunConfig.own_plan: the player's own plan, thinking turns and tile targets.

    .venv/bin/python spike/loop_check.py          # logic, no emulator
    .venv/bin/python spike/loop_check.py --rom    # a scripted player in the game
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from pokellmon import loop  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.observation import Observation  # noqa: E402
from pokellmon.output import resolve_target  # noqa: E402

RESULTS: list[tuple[str, bool]] = []


def add(name: str, ok) -> None:
    RESULTS.append((name, bool(ok)))


class Canned(LLMPolicy):
    """LLMPolicy whose server gives the replies in turn."""

    def __init__(self, *replies: str) -> None:
        super().__init__("http://none", "", "m")
        self.replies, self.bodies = list(replies), []
        self.own_plan = True

    def _post(self, body: dict) -> dict:
        self.bodies.append(body)
        return {"choices": [{"message": {"content": self.replies.pop(0)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def logic() -> None:
    for text, goals in {
        "Oak wants it.\nPLAN:\n1. Go - done when there\n2. Next\n\nset_target(\"D1\")": 2,
        "**PLAN:**\n1. **Go** - done when there\nnote(\"x\")\nset_target(\"D1\")": 1,
        "## YOUR PLAN\n- Go\n- Next\n- Third\nset_target(\"D1\")": 3,
        "No change.\nset_target(\"D1\")": 0,
        "PLAN:\n1) " + "x" * 900 + "\nset_target(\"D1\")": 1,
    }.items():
        got, rest = loop.split_plan(text)
        add(f"plan read: {text[:24]!r}", len(got) == goals
            and "set_target" in rest and all(len(g) <= 200 for g in got))
    add("THINK is a request", loop.wants_to_think(" THINK.\n")
        and not loop.wants_to_think('I think so\nset_target("D1")'))
    thought = loop.split_thought('hm\nset_target("X")</think>\n\nset_target("D1")')
    add("a thought is not the answer", thought[1] == 'set_target("D1")')

    door = {"label": "D1", "kind": "door", "tile": (5, 5), "text": "door"}

    def ask(label, tiles={(1, 1), (12, 8)}):
        return resolve_target(label, points=[door], current_map="A", tiles=tiles)
    add("a seen tile is a target", ask("(12, 8)")[0]["tile"] == (12, 8)
        and ask("12,8")[0]["kind"] == "tile")
    add("an unseen tile is refused", "not a seen tile" in ask("(9, 9)")[1])
    add("a door's tile is that door", ask("(5, 5)")[0]["label"] == "D1")
    for text in ('Note("a; b"); set_target("N1", "D2")',
                 'Go. set_target("N1", "D2")',
                 'maybe set_target("X")\nnote("a")\n`set_target("N1", "D2")`'):
        tidy = loop.tidy_calls(text).splitlines()
        add(f"one call a line: {text[:20]!r}", tidy[-1].strip("`")
            == 'set_target("N1", "D2")' and sum(
                line.startswith("set_target") for line in tidy) == 1)
    add("off: no tile targets", ask("(12, 8)", None)[1].startswith("error"))

    obs = Observation.__new__(Observation)
    obs.point_items, obs.named = [door], []
    page = "page\n" + loop.QUICK_TURN
    quick = Canned('ok\nPLAN:\n1. Go\nset_target("(12, 8)")')
    quick.planner_prompt, quick.walk_tiles = page, {(12, 8)}
    quick.current_plan = ["Go"]
    spec = quick.plan(obs)
    add("a quick turn does not think", quick.bodies[0]["chat_template_kwargs"]
        == {"enable_thinking": False} and quick.plan_lines == ["Go"]
        and quick.turn == "quick"
        and spec["target"]["kind"] == "tile")
    drops = Canned('Done.\nPLAN:\n1. Next\nset_target("D1")',
                   'x</think>Not yet.\nset_target("D1")')
    drops.planner_prompt, drops.current_plan = page, ["Go", "Next"]
    drops.plan(obs)
    add("a quick turn cannot change the plan", drops.turn == "new plan"
        and drops.plan_lines == [] and len(drops.bodies) == 2)
    asks = Canned("THINK", 'long\n</think>\nset_target("D1")')
    asks.planner_prompt = page
    spec = asks.plan(obs)
    add("THINK gives a thinking turn", len(asks.bodies) == 2
        and asks.bodies[1]["chat_template_kwargs"]["enable_thinking"]
        and asks.bodies[1]["temperature"] == 1.0
        and asks.bodies[0]["temperature"] == 0.0
        and loop.THINK_TURN in asks.bodies[1]["messages"][0]["content"]
        and asks.thought == "long" and spec["target"]["label"] == "D1"
        and not asks.think and asks.turn == "asked" and asks.last_tokens_out == 10)
    fixes = Canned('x</think>PLAN:\n1. Kept\nset_target("D9")', 'set_target("D1")')
    fixes.planner_prompt, fixes.think = page, True
    spec = fixes.plan(obs)
    add("a refused reply is repaired without thinking again",
        spec["target"]["label"] == "D1" and fixes.turn == "forced"
        and fixes.plan_lines == ["Kept"] and not fixes.bodies[1][
            "chat_template_kwargs"].get("enable_thinking")
        and 'set_target("D9")' in fixes.bodies[1]["messages"][0]["content"])


    add("the page names no old command", "set_objective" not in "\n".join(
        loop.system(True)))


def in_game() -> None:
    from pokellmon.emu import Emu
    from pokellmon.output import ToolCall
    from pokellmon.runner import RunConfig, Runner
    from live_llm import ROM, STATES

    class Script(Canned):
        """Always goes back to the lab; paces in Route 1's grass first."""

        def __init__(self) -> None:
            super().__init__()
            self.turns = []

        def _chat(self, prompt, *, max_new_tokens=None):
            self.turns.append((self.planner_trigger, self.think))
            self.pages = [*getattr(self, "pages", []), prompt]
            if len(self.turns) == 1:
                return ('Out.\nPLAN:\n1. Train - done when level 7\n'
                        'set_target("Route 1")')
            if "Location: Route 1 " in prompt and len(self.turns) < 8:
                grass = sorted(tile for tile in self.walk_tiles
                               if self.grid[tile[1]][tile[0]] == "G")
                return ('Training.\nPLAN:\n1. Train - done when level 7\n'
                        f'set_target("{grass[0]}", "{grass[-1]}")')
            if "Location: Oak's lab" in prompt:
                self.lab_turns = getattr(self, "lab_turns", 0) + 1
                return f'Ask.\nset_target("N{self.lab_turns}")'
            return ("Back.\nPLAN:\n1. Bring it to Oak - done when he takes it\n"
                    "2. Go north\nset_target(\"Oak's lab\")")

        def act(self, obs):
            return {"battle_menu": ToolCall("run", []),
                    "choice": ToolCall("choose", ["no"])}.get(
                        obs.situation, ToolCall("advance", []))

    from pokellmon.state import read_state
    from pokellmon.world import MAPS
    out = ROOT / "scratch/loop_check"
    out.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    policy = Script()
    policy.grid = MAPS[(3, 19)]["terrain"]

    def runner_for(stem, name):
        config = RunConfig(
            own_plan=True, travel=True, target_fixes=True,
            facts_not_verdicts=True, talk_fixes=True, loop_guard=True,
            lift_on_party=True, show_status=True, field_items=True,
            max_model_calls=10**6, max_tokens=10**9, autosave_steps=5,
            autosave=str(out / "auto"))
        runner = Runner(emu, policy, config, log_path=out / f"{name}.jsonl",
                        manifest_path=out / f"{name}_m.json")
        runner.load_memory(stem)
        runner.config.max_steps = runner.step + 60
        return runner

    first = runner_for(STATES / "resume/live1222_v6b_s1_parcel", "run")
    first.run()
    rows = [json.loads(line) for line in (out / "run.jsonl").open()]
    calls = [row["call"] for row in rows]
    print("   turns:", policy.turns)
    print("   calls:", calls[:40])
    (out / "page.txt").write_text(policy.pages[-1])
    add("in game: reached the lab", any(row["map"] == "Oak's lab" for row in rows))
    add("in game: walked to tiles", any(c.startswith("walk_to(") for c in calls))
    add("in game: the plan is on the page", "1. Bring it to Oak - done when he "
        "takes it\n2. Go north" in policy.pages[-1])
    talks = [c for c in calls if c.startswith("talk_to(")]
    print("   talks:", talks)
    add("in game: one talk ends the target", talks[:2]
        == ['talk_to("N1")', 'talk_to("N2")'])
    add("in game: the talk is the person's", any(
        re.search(r"^N1  .*talked 2x", c, re.M)
        for c in policy.pages))
    add("in game: thinking and quick turns", {think for _, think in policy.turns}
        == {True, False})
    # loop1225d_plan_p3 step 908: at 7/30 HP the Center's door was refused
    # because nothing new had been read there.
    again = runner_for(out / "auto", "resumed")
    add("in game: autosave goes on", again.own_plan == first.own_plan
        and again.step > rows[0]["step"])
    emu.load_state("route_11_healed")  # Viridian City: several doors
    town = read_state(emu)
    again.world.update(town)
    again.world.door_exhausted = lambda *_: 2
    again._refusal_context(town)
    add("in game: going back in is never refused",
        len([p for p in again.world.points(town) if p["kind"] == "door"]) > 1
        and not policy.exhausted_targets)


def main() -> int:
    logic()
    if "--rom" in sys.argv:
        in_game()
    for name, ok in RESULTS:
        print("PASS" if ok else "FAIL", name)
    return 0 if all(ok for _, ok in RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
