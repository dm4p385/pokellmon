"""World backend: e3, e7, sft_planner_*, sft_executor_*.

    adapters() -> [Adapter]

Replays run through the existing spike/ code (never regenerating data); see
explorer/world_replay.py for the hooks and the traps they handle.
"""
from __future__ import annotations

from .. import paths
from ..world_common import doc_section, ref
from .world_executor import ExecutorPoints
from .world_planner import PlannerWorlds

STATES = paths.STATES


def e3_explain(adapter: PlannerWorlds) -> dict:
    rule = doc_section("- **Worlds:** seeds 900000-900039",
                       "- **Calibration arms:** random over the CHECKLIST")
    amend = doc_section("- **E3** changes: **100 worlds**", "- **E3-full**")
    return {
        "what": ("Each arm plays the same 100 generated worlds it has never seen, "
                 "as the planner: at each decision it names a target (a label from "
                 "the CHECKLIST in its prompt) and a scripted executor walks, talks "
                 "and fights its way there. The goal of every world is a gym badge, "
                 "reached through a chain of quest steps (a clue, a gate, a fetch, "
                 "a gift, a trainer). The score is how far along that chain the arm "
                 "got. Battles are played by the simulator's battle solver for "
                 "every arm, so this eval isolates planning."),
        "scoring_rule": rule + "\n\n" + amend,
        "rule_source": ref("docs/eval-v3.md",
                           rows="section E3 and Amendment 1 (100 worlds), 2 and 4",
                           rule="primary metric: quest progress fraction at the end, "
                                "mean over worlds with paired bootstrap CI"),
        "cannot_show": [
            "How the model plays when it is also the executor (E3-full was never run).",
            "Whether a better score would carry to real FireRed: these are simulated worlds.",
            "Why an arm stopped exploring: the replies show what it chose, not what it noticed.",
            "One episode per arm per world: a model arm's luck within a world is not averaged out.",
            "The SubQ arm covers only the worlds it has finished; the comparisons use the shared worlds only.",
        ],
    }


def sft_planner_explain(label: str, teacher: str, note: str):
    def explain(adapter: PlannerWorlds) -> dict:
        return {
            "what": (f"Training worlds where the teacher ({teacher}) played the planner "
                     "and a scripted executor carried out its targets. Each decision "
                     "stores the exact prompt, the reply, the harness verdict and the "
                     "quest oracle's score of every label. These episodes are the raw "
                     "material the planner SFT examples are filtered from. " + note),
            "scoring_rule": ("These are training data, not an eval: nothing here is a "
                             "held-out score. A decision is KEPT for training when the "
                             "first reply passed the harness (no repair), every label "
                             "has a key value, the prompt re-renders equal and the "
                             "label passes the key's veto (spike/gen_sft_planner.py "
                             "is_kept); it is CREDITED when quest progress rose within "
                             "8 decisions. The progress shown here is the same quest "
                             "fraction E3 uses."),
            "rule_source": ref("spike/gen_sft_planner.py", rows="is_kept, credit, OUTCOME_WINDOW"),
            "cannot_show": [
                "Whether the training examples filtered from these decisions help: that needs the SFT run.",
                "Anything about held-out worlds (these seeds are below 900000 on purpose).",
                "Executor behaviour: the executor is scripted code here.",
            ],
        }
    return explain


def adapters() -> list:
    out = []
    for sid, folder, arms, title in (
        ("e3", "episodes_v6", ("oracle", "explorer", "random", "qwen", "qwen_sft", "subq_http"),
         "Planner episodes (E3, final harness)"),
        ("e3_v4", "episodes_v4", ("oracle", "explorer", "random", "qwen", "subq"),
         "Planner episodes (E3 v4, before the target fixes)"),
    ):
        out.append(PlannerWorlds({
            "sid": sid, "title": title, "group": "eval",
            "question": "Can a planner get further through a quest in a world it has never seen?",
            "layout": "e3", "root": STATES / "eval" / folder,
            "arms": [{"id": a, "dir": a} for a in arms],
            "defaults": {"worldgen_version": 2, "first_stage_starter": True,
                         "battle_name": "solver_fast"},
            "explain": e3_explain}))
    sft = STATES / "sft"
    for sid, folder, arm, title, version, fss, battle, note in (
        ("sft_planner_subq_v4", "planner_subq_v4", "subq", "Planner training worlds (SubQ HTTP, v4, final harness)", 2, True, "solver_fast",
         "Version 2 worlds, fast battle solver, target fixes on; battle calls are replayed from the logged ones."),
        ("sft_planner_subq_v3", "planner_subq_v3", "subq", "Planner training worlds (SubQ, v3)", 2, True, "solver_fast",
         "Version 2 worlds, fast battle solver."),
        ("sft_planner_subq_v2", "planner_subq_v2", "subq", "Planner training worlds (SubQ, v2)", 1, True, "rule_battle",
         "Version 1 worlds; battles by the heal rule (rule_battle) unless a line says otherwise."),
        ("sft_planner_subq_v1", "planner_subq_v1", "subq", "Planner training worlds (SubQ, v1)", 1, True, "rule_battle",
         "Version 1 worlds; the prompt template has changed since, so re-rendered prompts differ from the recorded ones (the recorded text is shown)."),
    ):
        out.append(PlannerWorlds({
            "sid": sid, "title": title, "group": "dataset",
            "question": "What did the teacher do in the worlds the planner training data comes from?",
            "layout": "sft", "root": sft / folder,
            "arms": [{"id": arm, "dir": None}],
            "defaults": {"worldgen_version": version, "first_stage_starter": fss,
                         "battle_name": battle},
            "explain": sft_planner_explain(title, "SubQ" if arm == "subq" else "DeepSeek", note)}))
    out += ExecutorPoints.make_all()
    return out
