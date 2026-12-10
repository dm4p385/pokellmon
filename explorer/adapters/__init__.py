"""Adapter registry. Each module exports ``adapters() -> list[Adapter]``.

battle.py: e5, e5h, e2, sft_battle_solver, sft_battle_solver_hard (and audits)
world.py:  e3, e7, sft_planner_*, sft_executor_*
firered.py: e6, e1, e4 (real-game sources; private, never in a public export)
mix.py:    sft_mix_v2, sft_mix_v1 (the SFT training mixes)
"""
from __future__ import annotations

import importlib
import traceback

from .base import Adapter, NotFound  # noqa: F401

MODULES = ("battle", "world", "audit", "firered", "mix")


def load() -> dict[str, Adapter]:
    found: dict[str, Adapter] = {}
    for name in MODULES:
        try:
            module = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name == f"{__name__}.{name}":
                continue
            raise
        except Exception:  # an adapter bug must not take the server down
            traceback.print_exc()
            continue
        for adapter in module.adapters():
            found[adapter.sid] = adapter
    return found
