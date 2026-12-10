"""Battle sources: e5, e5h, e2, sft_battle_solver, sft_battle_solver_hard.

The solver audit (``solver_audit``) is in audit.py and shares the SFT adapters
created here.

Case ids
  e5 / e5h                  the seed, "910001"; arms random, rule, heal, solver, qwen, subq
  e2                        the point id with ":" -> "-", "900012-3"; arms qwen, subq,
                            rule, always_fight1, random
  sft_battle_solver[_hard]  the seed, "20000"; arm label
  solver_audit              "<sft sid>:<seed>:<decision index>", e.g. "sft_battle_solver:20000:3"
"""
from __future__ import annotations

from ..paths import STATES
from .battle_e5 import E5Adapter
from .battle_e2 import E2Adapter
from .battle_sft import SftAdapter

import eval_battle_whole as EBW  # noqa: E402

_SINGLETONS: dict = {}


def sft_adapters() -> dict[str, SftAdapter]:
    if "sft" not in _SINGLETONS:
        _SINGLETONS["sft"] = {
            "sft_battle_solver": SftAdapter(
                "sft_battle_solver", "Battle labels from the solver",
                "Are the search solver's action labels, the SFT targets for battles, trustworthy?",
                "battle_solver", hard=False),
            "sft_battle_solver_hard": SftAdapter(
                "sft_battle_solver_hard", "Battle labels from the solver (hard battles)",
                "The same labels on strategy-rich battles: are they trustworthy where the plan matters?",
                "battle_solver_hard", hard=True),
        }
    return _SINGLETONS["sft"]


def adapters() -> list:
    e5 = E5Adapter("e5", "Whole battles (E5)",
                   "When a model plays a whole battle, how often does it win, compared with simple rules, a "
                   "search solver and chance?",
                   EBW.OUT, EBW.SEED_RANGE)
    e5h = E5Adapter("e5h", "Whole battles, hard set (E5-hard)",
                    "The same question on strategy-rich battles. Only the reference arms have played so far.",
                    STATES / "eval" / "battle_whole_hard", (920000, 920299), hard=True)
    return [e5, e5h, E2Adapter(), *sft_adapters().values()]
