"""RunConfig.shop in the real game: the runner offers buy, sell and leave_shop
at a Poke Mart, and a scripted player shops through it.

    .venv/bin/python spike/shop_loop_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

from live_llm import ROM, STATES  # noqa: E402
from loop_check import Canned  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.output import validate_tool_call  # noqa: E402
from pokellmon.runner import RunConfig, Runner  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402


class Shopper(Canned):
    """Walks to the mart, then buys, asks for too much, sells and leaves."""

    calls = ['buy("POTION", 2)', 'buy("ULTRA BALL", 1)', 'sell("POTION", 1)',
             'leave_shop()']

    def __init__(self) -> None:
        super().__init__()
        self.pages, self.shop_pages = [], []

    def _chat(self, prompt, *, max_new_tokens=None):
        self.pages.append(prompt)
        import re
        clerk = re.findall(r"^(N\d+)  shop clerk", prompt, re.M)
        here = re.search(r"^Location: (.*) \(", prompt, re.M).group(1)
        if "Mart" in here and not clerk:
            return 'Look.\nPLAN:\n1. Shop\nset_target("EN")'
        if "Mart" in here:
            return f'Shop.\nPLAN:\n1. Shop\nset_target("{clerk[len(self.pages) % len(clerk)]}")'
        doors = re.findall(r"^(D\d+)  door", prompt, re.M)
        return f'Look.\nPLAN:\n1. Shop\nset_target("{doors[len(self.pages) % len(doors)]}")'

    def act(self, obs):
        if obs.situation == "shop":
            self.shop_pages.append(obs.render().text)
            text = self.calls[min(len(self.shop_pages), 4) - 1]
        else:
            text = {"battle_menu": "run()", "choice": 'choose("no")'}.get(
                obs.situation, "advance()")
        call, error = validate_tool_call(text, situation=obs.situation,
                                         offered=obs.tools)
        assert error is None, error
        return call


def main() -> int:
    out = ROOT / "scratch/loop_check"
    out.mkdir(parents=True, exist_ok=True)
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    config = RunConfig(own_plan=True, travel=True, shop=True, target_fixes=True,
                       facts_not_verdicts=True, talk_fixes=True, max_steps=60,
                       loop_guard=True, max_model_calls=10**6,
                       max_tokens=10**9)
    policy = Shopper()
    runner = Runner(emu, policy, config, log_path=out / "shop.jsonl",
                    manifest_path=out / "shop_m.json")
    runner.load_start("route_16_pewter_healed")
    # Pewter's Pokemon Center: walk to the mart by code.
    nav = Navigator(emu, world=WorldMemory(), enforce_seen=False)
    print("  ", nav.walk_to_map("Pewter City Mart"))
    runner.run()
    rows = [json.loads(line) for line in (out / "shop.jsonl").open()]
    shop = [row for row in rows if row["situation"] == "shop"]
    for row in shop[:6]:
        print("  ", row["call"], "->", row["result"])
    after = rows[rows.index(shop[3]) + 1] if len(shop) > 3 else {}
    checks = {
        "the page lists the stock and money": policy.shop_pages
        and "Shop sells: POKé BALL 200" in policy.shop_pages[0]
        and "Money: " in policy.shop_pages[0],
        "bought": shop[0]["result"].startswith("ok: bought 2 POTION"),
        "not sold is refused": shop[1]["result"].startswith("error:"),
        "sold": shop[2]["result"].startswith("ok: sold 1 POTION"),
        "left": shop[3]["result"].startswith("ok: left the shop")
        and after["situation"] in ("free", "dialogue"),
        "the plan page shows money": "Money: " in policy.pages[-1],
    }
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
