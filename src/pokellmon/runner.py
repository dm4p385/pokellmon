"""H5 runner: loop, step log, manifest, memory save/load and replay support.

The loop follows harness-spec section 1. Policies supply every decision that
is not auto text. Runs are buttons-only: tools press buttons, and ``Emu`` is
used with ``strict=True``; the runner never writes memory, snapshots or
restores mid-run. Save/load exists for setup and checks only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .checkpoints import observe_checkpoints
from .journal import Journal
from .maps import MAPS
from .monitor import RunMonitor
from .names import dialogue_name_from_pages, trainer_battle_name
from .navigation import Navigator
from .observation import Observation, estimate_tokens
from .output import resolve_target
from .plan import CheckContext, Plan, Subgoal
from .target import (FailureCounter, Objective, Target, TargetHistory,
                     target_done)
from .policy import Policy
from .progress import progress_events
from .prompts import PROMPT_VERSION, TOOL_SETS
from .state import (NEW_GAME, intro_menu, read_naming, read_state)
from . import loop, shop
from .tools import Tools
from .travel import trips
from .triggers import (LOOP_TILES, LOOP_WINDOW, TALK_REPEAT, StallGuard,
                       Trigger, action_signature, choose_primary, failed_twice,
                       loop_trigger, party_wiped, progress_triggers,
                       round_trip_trigger, stall_trigger, target_key, whiteout_trigger)
from .target import (QUIET_VISITS_SHOWN, TARGET_EXPIRY, TARGET_EXPIRY_PLACE,
                     TARGET_HISTORY)
from .world import WorldMemory

ROOT = Path(__file__).resolve().parents[2]
AUTO_SITUATIONS = {"dialogue", "battle"}
# loop_guard: auto A presses on out-of-battle text with nothing new before
# the harness presses B instead (sft_v3e2_primer5: A on the Viridian school
# blackboard's topic list read the same topics for 536 steps).
STALE_TEXT_LIMIT = 20
# The intro's animations and fades take no input; wait them out in slices.
INTRO_WAIT_FRAMES = 600
INTRO_WAIT_SLICE = 10
MODEL_TOOLS = {"buy", "sell", "leave_shop", "walk_to", "walk_to_map", "go_to", "talk_to", "explore",
               "interact", "fight", "switch", "use_item", "run", "choose",
               "close_menu", "step_blocked", "target_blocked"}
RAW_ACTIONS = {"wait", "hold_step", "press_a"}
# Each planner call already includes one repair retry, so three rejected calls
# in a row are six bad replies: stop and keep the evidence.
# After a door or stairs warp the text byte flickers on for up to ~17 frames
# with no box on screen (measured on house and Pallet Town doors). A real box
# stays up until A is pressed, so text that lasts REAL_TEXT_FRAMES is real.
WARP_SETTLE_FRAMES = 120
REAL_TEXT_FRAMES = 30
# Manifest tag for this settle. Logs without it used the old settle (stop at
# the first text frame within 12 frames) and replay with that one.
WARP_SETTLE = "text-30"
OLD_WARP_SETTLE_FRAMES = 12


def settle_after_warp(emu, mode: str = WARP_SETTLE) -> dict:
    """Let a new map settle; stop at a battle or a text box that stays."""
    if mode != WARP_SETTLE:
        for _ in range(OLD_WARP_SETTLE_FRAMES):
            emu.step(1)
            if read_state(emu)["situation"] in ("dialogue", "choice",
                                                "battle"):
                break
        return read_state(emu)
    text_frames = 0
    for _ in range(WARP_SETTLE_FRAMES):
        probe = read_state(emu)
        if probe["situation"] == "battle":
            return probe
        if probe["situation"] in ("dialogue", "choice"):
            text_frames += 1
            if text_frames >= REAL_TEXT_FRAMES:
                return probe
        else:
            text_frames = 0
        emu.step(1)
    return read_state(emu)


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10)
        return proc.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"

NOTES_KEPT = 10
# Planner turns shown back to the planner, newest last.
THREAD_KEPT = 6
THREAD_EVENTS_SHOWN = 6
OUTCOME_CHARS = 90  # of a reply or sign quoted in the thread
# The executor carries out the planner's target; calls that serve something
# else are refused with this prefix (they never count against the target).
OFF_PLAN = "error: the target is "
# facts_not_verdicts: refusals of the harness's own rules say nothing about
# the point, so they are not "Tried and failed here" (sft_v2e1_live1 step 125).
HARNESS_REFUSALS = (OFF_PLAN, "error: unknown label", "error: unknown direction")
# A plan step ends this way and the next step is taken without a call.
PLAN_CONTINUES = ("target done", "ended by map change")
# RunConfig.fast_actions: the live view gets every Nth unpaced frame.
FAST_FRAME_EVERY = 4


def npc_names_enabled() -> bool:
    """The POKELLMON_NPC_NAMES env gate (off by default)."""
    return os.environ.get("POKELLMON_NPC_NAMES") == "1"


def _aim(line: str) -> str:
    """The forward-looking part of a planner line: what it means to do next,
    without its own claim about what the last plan achieved."""
    match = re.search(r"(?i)\b(i will|i'll|i need to|i must|next,|now)\b", line)
    return line[match.start():].strip() if match else line


@dataclass
class RunConfig:
    max_model_calls: int = 500
    max_tokens: int = 200_000
    max_steps: int | None = None
    auto: bool = True
    store_prompts: bool = True
    seed: int = 0
    model: str = "scripted"
    adapter_hash: str | None = None
    policy_name: str = "scripted"
    sampling: dict = field(default_factory=lambda: {
        "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256})
    real_time: bool = False
    # How a new map settles after a warp; a replay passes its log's value
    # (empty for logs recorded before the field existed).
    warp_settle: str = WARP_SETTLE
    fps: int = 60
    game_clock: str = "run"
    # Live runs only: frames outside model thinking (walking, text) run as
    # fast as the emulator goes instead of at fps; frames stepped while the
    # model thinks keep the fps clock, so the game moves exactly as much per
    # second of thinking as before. The live view shows every 4th of those
    # frames and no audio. Off: every frame paced at fps, as before.
    fast_actions: bool = False
    # Safety cap for a run; D11 has no formal budget yet.
    max_seconds: float | None = None
    endpoint: str = ""
    refuse_done_targets: bool = True
    # Off: the model makes every free-movement call. On: the harness executes
    # the target itself and the model gets no free tools (0.10 section E).
    harness_walks: bool = False
    # On: battle moves count toward the repeated-signature stall, so four
    # uses of one move in a battle ask the planner. Off: only decisions out of
    # battle count (E5 Amendment 5: a whole-battle eval must not end on it).
    battle_stall: bool = True
    # On: the target bookkeeping fixes of 2026-12-10 (an area finished at
    # step start once its tiles are seen; a door with no seen route says so
    # instead of "did not fire"; repeated errors count only since the target
    # was set; the run stops as "no targets left" when every CHECKLIST label
    # is refused; a call after prose on one line is named in the planner's
    # refusal instead of "empty reply"). Off: the old behaviour, so recorded
    # runs replay unchanged.
    target_fixes: bool = False
    # Facts, not verdicts (sft_v2e1_live1: the balls talked to before Oak's
    # scene stayed "done" and were refused): a person is never "done"; the
    # prompt says when it was talked to, harness order refusals are not
    # failures, and a person target is done when talked to after it was set.
    # Off: the old behaviour, so recorded runs replay unchanged.
    facts_not_verdicts: bool = False
    # Show status conditions (PSN, PAR, SLP, BRN, FRZ) and fainted mons on the
    # party and enemy lines, with a one-line key in the system prompt. Off:
    # the old prompts byte for byte, so recorded runs replay unchanged.
    show_status: bool = False
    # On: the planner may write one use_item("<ITEM>", <slot>) line before
    # set_target, and the runner uses the item on the field right after the
    # planner call. Off: the line is ordinary prose and nothing changes.
    field_items: bool = False
    # Show each move's type after its PP on the party lines, as the game's
    # FIGHT menu does. Off: the old prompts byte for byte.
    show_move_types: bool = False
    # The general goal (GAME_GOAL) and the HOW THE GAME WORKS block in the
    # planner prompt. Off: the old prompts byte for byte.
    game_primer: bool = False
    # On: Tools.use_item throws Poke/Great/Ultra Balls in wild battles
    # (pocket-aware bag, post-catch nickname/dex/PC screens, trainer refusal).
    # Off: the old item path and refusals byte for byte.
    battle_balls: bool = False
    # Add wild/trainer, enemy HP/status, balls, party size and dex caught
    # lines to the battle prompt, plus the catch tool note. Off: old prompts.
    show_catch_info: bool = False
    # Show names the game has already shown for a person (their own dialogue
    # page prefix or trainer battle intro) next to their label; off: the old
    # prompts byte for byte.
    npc_names: bool = False
    # facts_not_verdicts: the party gaining a POKeMON lifts earlier target
    # failures on that map, like a battle or a new scene (sft_v6b_primer1: D2
    # failed twice while Oak's script held the player, the starter came from
    # a ball talk, and D2 stayed refused). Off: the old runs byte for byte.
    lift_on_party: bool = False
    # The planner prompt lists the map joins the player has walked, so a map
    # further back than the five-change Trail can still be found again
    # (live1222: nobody could see the way back to an earlier town).
    # Off: the old prompts byte for byte.
    travel_memory: bool = False
    # A visited place can be a target: the harness walks the way the player
    # knows, one door or edge per step without a model call, and asks the
    # planner again when a battle or a text stops the trip. The planner prompt
    # lists those places (and the walked joins, as travel_memory does).
    # Off: the old prompts and refusals byte for byte.
    travel: bool = False
    # One player with its own written plan (loop.py): code walks to every
    # target (the model gets no walking tools), any seen tile can be a target,
    # a battle on the way hands the turn back, and turns with real news are
    # thinking turns. Use with ``travel``. Off: nothing changes.
    own_plan: bool = False
    # Poke Marts: the BUY/SELL menu is its own situation with buy, sell and
    # leave_shop, and pages show the player's money. Real game only (the
    # synthetic worlds have no shops). Off: nothing changes.
    shop: bool = False
    # Save game and harness memory to this stem every autosave_steps steps,
    # so a stopped run can go on (Runner.load_memory).
    autosave: str = ""
    autosave_steps: int = 10
    # A finished talk ends its target before the model is asked again, and
    # talk_to follows a person who walked away (live-run audit, 2026-12-22).
    talk_fixes: bool = False
    # On: stale out-of-battle text gets B instead of A (STALE_TEXT_LIMIT).
    # Off: the old behaviour, so recorded runs replay unchanged.
    loop_guard: bool = False
    # Stop when no checkpoint, new text, new map or new tile for this many
    # steps. None: no such stop.
    max_stale_steps: int | None = None
    price_in_per_million: float = 0.0
    price_out_per_million: float = 0.0


@dataclass
class RunCounters:
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    rendered_prompts: int = 0
    rendered_prompt_tokens: int = 0
    auto_steps: int = 0
    errors: int = 0
    battles_won: int = 0
    latency_ms: float = 0.0
    replans: int = 0
    stall_replans: int = 0
    whiteouts: int = 0
    interrupted: int = 0
    drift_errors: int = 0
    plan_steps_done: int = 0
    step_blocked: int = 0
    target_blocked: int = 0
    harness_exec_calls: int = 0
    harness_exec_errors: int = 0
    off_target: int = 0
    planner_rejects: int = 0


class Pacer:
    """Wall-clock pacing that never changes how many frames are stepped."""

    def __init__(self, fps: int = 60) -> None:
        self.fps = fps
        self.start = time.perf_counter()
        self.frames = 0
        self.late = 0

    def wait(self) -> None:
        self.frames += 1
        target = self.start + self.frames / self.fps
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)
        else:
            self.late += 1


def speaker_for(call, result: str, points: list[dict], after: dict) -> str:
    """Who opened the text a free-movement call ended in."""
    if "stopped at" in result and "a text opened" in result:
        # The walk was cut short: the text is not the label's (seen: go_to
        # N2 ran into the lab sign, qwen35_9b_v030 step 226).
        if after.get("text_source") != "sign":
            return "no speaker"
        signs = [item["label"] for item in points if item["kind"] == "sign"
                 and item.get("tile") and abs(item["tile"][0] - after["x"])
                 + abs(item["tile"][1] - after["y"]) == 1]
        return f"sign {signs[0]}" if len(signs) == 1 else "no speaker"
    label = (str(call.args[0])
             if call.name in ("talk_to", "go_to") and call.args else "")
    kind = next((item["kind"] for item in points if item["label"] == label),
                "")
    return {"npc": f"person {label}", "sign": f"sign {label}"}.get(
        kind, "no speaker")


def blocked_walk_result(call, result: str, points: list[dict],
                        same_map: bool) -> str:
    """facts_not_verdicts: a go_to or talk_to that a text stopped short, on
    the same map, did not get there: say so as an error, so it counts as
    tried and failed (sft_v3e2_live1 and sft_v3e2_primer3: OAK's "Don't go
    away yet!" stopped go_to("D2") 40 times, each reported as ok;
    sft_v3e2_primer5_r300c: the Viridian old man's scene stopped go_to("EE")
    and talk_to("S4") about 50 times, each ok, so neither was ever refused)."""
    if not (call is not None and call.name in ("go_to", "talk_to")
            and call.args and same_map and result.startswith("ok: stopped at")
            and "a text opened" in result):
        return result
    label = str(call.args[0])
    point = next((item for item in points if item["label"] == label), {})
    stop = re.match(r"ok: stopped at \((\d+), (\d+)\)", result)
    if point.get("kind") == "sign" and point.get("tile") and stop and \
            abs(int(stop[1]) - point["tile"][0]) \
            + abs(int(stop[2]) - point["tile"][1]) == 1:
        return result  # a sign opens as the player walks up to it: reached
    return f"error: did not reach {label}; " + result.removeprefix("ok: ")


# Errors that mean "no route over the tiles seen so far" (seen-only walking).
ROUTE_UNKNOWN = ("no known path", "no way to stand next to")


class Runner:
    # True while _policy_call steps frames for a thinking model.
    _model_thinking = False

    def __init__(self, emu, policy: Policy, config: RunConfig | None = None,
                 log_path: str | Path | None = None,
                 manifest_path: str | Path | None = None,
                 events_path: str | Path | None = None,
                 initial_plan: Plan | None = None,
                 live=None, frame_hook=None) -> None:
        self.emu = emu
        self.policy = policy
        self.config = config or RunConfig(policy_name=policy.name)
        self.tools = Tools(emu, battle_balls=self.config.battle_balls)
        self.world = WorldMemory()
        self.nav = Navigator(emu, self.world,
                             enforce_seen=policy.is_model,
                             hand_over=policy.is_model,
                             follow_people=self.config.talk_fixes)
        self.nav.report_no_route = self.config.target_fixes
        self.nav.head_there = self.config.own_plan
        self.world.facts = self.config.facts_not_verdicts
        self.world.npc_names_on = self.config.npc_names
        self.world.remember_people = self.config.own_plan
        self.world.person_words = self.config.own_plan
        self.world.ledges = self.config.own_plan
        self.world.building_signs = self.config.own_plan
        policy.call_line_hint = self.config.target_fixes
        policy.field_items = self.config.field_items
        self.journal = Journal()
        self.initial_plan = (Plan.from_dict(initial_plan.to_dict())
                             if initial_plan is not None else None)
        self.plan = (Plan.from_dict(initial_plan.to_dict())
                     if initial_plan is not None else None)
        self.history: list[str] = []
        self.failures: dict[str, list[str]] = {}
        self.talked_to: set[str] = set()
        self.counters = RunCounters()
        self.step = 0
        self.model_calls_needed = 0
        self.ready = False
        self.stop_reason = ""
        self.rows: list[dict] = []
        self.log_path = Path(log_path) if log_path else None
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.events_path = Path(events_path) if events_path else None
        self.start_state: str | None = None
        self.start_state_sha = ""
        self.start_ram_hash = ""
        self.memory_sha = ""
        self.resumed_from: str | None = None
        self.harness_commit = _git_commit()
        self.pending_planner: dict | None = None
        self._log_file = None
        self._events_file = None
        self.live = live
        # What the watching person sees; display only.
        self.monitor = RunMonitor()
        self.extra_frame_hook = frame_hook
        self.pacer = Pacer(self.config.fps)
        self.checkpoint_hit: set[str] = set()
        self.recent_calls: list[dict] = []
        self.triggers: list[str] = []
        self.last_planner_trigger = ""
        self.pending_triggers: list[Trigger] = []
        self.pending_trigger_step: int | None = None
        self.decision_history: list[dict] = []
        self.attempts: list[dict] = []
        self.stall_guard = StallGuard()
        self.stalled = False
        self.replans = 0
        self.whiteouts = 0
        self.planner_suppressed = ""
        self.new_tiles = 0
        self.stale_text = 0
        self.last_progress_step = 0
        self.party_fainted = False
        self.failed_plans: list[dict] = []
        self.loop_history: list[dict] = []
        self.stall_counts = {"signature": 0, "movement": 0, "talk": 0}
        self.stall_steps: list[int] = []
        self.stall_recovered = 0
        self.step_blocked_reason = ""
        self.plan_done_fired = False
        self.planner_stall = False
        self.planner_first_ok = 0
        self.planner_first_total = 0
        self.target: Target | None = None
        self.objective: Objective | None = None
        self.objective_history: list[dict] = []
        # The planner's own notes, newest last, shown in every planner prompt.
        self.notes: list[dict] = []
        # The planner's turns: what it planned, said, and what came of it.
        self.thread: list[dict] = []
        # Labels of the current plan after the target, taken in order.
        self.plan_queue: list[str] = []
        # The plan label taken this step without a planner call, for the log.
        self.plan_step_taken = ""
        self.new_text_pending = False
        self.targets_since_progress = 0
        self.done_places: set[str] = set()
        self._start_trip()
        self._reset_own_plan()
        self.last_speaker = "no speaker"
        self.started = False
        self.off_target = False
        self.target_history = TargetHistory()
        self.target_failures = FailureCounter()
        # target_fixes: failures that only said "no route over seen tiles"
        # (lifted when new ground on that map is seen), and the map whose
        # visit the failure counts belong to.
        self.route_failures: dict[tuple[tuple[int, int], str], int] = {}
        self.failure_map: tuple[int, int] | None = None
        self.target_trigger = ""

    # -- setup ------------------------------------------------------------

    def load_start(self, name: str) -> None:
        """Load a named state and apply the idle-frame seed (setup only)."""
        self.emu.load_state(name)
        if self.config.seed:
            self.emu.step(self.config.seed)
        self.start_state = str(self.emu.states_dir / f"{name}.state")
        self.start_state_sha = _sha256(self.start_state)
        self.start_ram_hash = self.emu.ram_hash()
        self._reset_memory()
        state = read_state(self.emu)
        if state["map_name"] != NEW_GAME:
            self.world.update(state)
        self.checkpoint_hit = set()
        observe_checkpoints(state, self.checkpoint_hit)
        if self.plan is not None and not self.plan.maps_at_plan:
            self.plan.maps_at_plan = {
                MAPS[key]["name"] for key in self.world.visited if key in MAPS}
        if self.plan is not None:
            # Keep a start snapshot so the manifest records the plan as it was
            # adopted, not its statuses after the run.
            self.initial_plan = Plan.from_dict(self.plan.to_dict())
        self.ready = True

    def load_memory(self, stem: str | Path) -> dict:
        """Load a saved game state plus harness memory (setup only)."""
        stem = Path(stem)
        state_path = stem.with_suffix(".state")
        memory_path = stem.with_suffix(".json")
        data = json.loads(memory_path.read_text())
        self.emu.load_state_from(state_path)
        self.world = WorldMemory.from_dict(data["world"])
        self.world.facts = self.config.facts_not_verdicts
        self.world.npc_names_on = self.config.npc_names
        self.world.remember_people = self.config.own_plan
        self.world.person_words = self.config.own_plan
        self.world.ledges = self.config.own_plan
        self.world.building_signs = self.config.own_plan
        self.nav.world = self.world
        self.journal = Journal.from_dict(data["journal"])
        self.plan = Plan.from_dict(data["plan"]) if data.get("plan") else None
        self.initial_plan = (Plan.from_dict(data["plan"])
                             if data.get("plan") else None)
        self.failures = {key: list(value)
                         for key, value in data.get("failures", {}).items()}
        self.talked_to = set(data.get("talked_to", []))
        self.history = list(data.get("recent", []))
        self.counters = RunCounters(**data.get("counters", {}))
        self.step = int(data.get("step", 0))
        self.last_progress_step = self.step
        self.checkpoint_hit = set(data.get("checkpoints", []))
        self.recent_calls = list(data.get("recent_calls", []))
        self.triggers = list(data.get("triggers", []))
        self.last_planner_trigger = data.get("last_planner_trigger", "")
        self.loop_history = list(data.get("loop_history", []))
        self.target = (Target.from_dict(data["target"])
                       if data.get("target") else None)
        self.objective = Objective.from_dict(data.get("objective"))
        self.objective_history = list(data.get("objective_history", []))
        self.notes = list(data.get("notes", []))
        self.thread = list(data.get("thread", []))
        self.plan_queue = list(data.get("plan_queue", []))
        self.own_plan = list(data.get("own_plan", []))
        self.own_plan_written = data.get("own_plan_written", "")
        self.saved_step = int(data.get("step", 0))
        self.targets_since_progress = int(data.get("targets_since_progress", 0))
        self.target_history = TargetHistory.from_dict(
            data.get("target_history"))
        self.target_failures = FailureCounter.from_dict(
            data.get("target_failures") or {})
        self.route_failures = dict(FailureCounter.from_dict(
            data.get("route_failures") or {}).counts)
        self.failure_map = (tuple(data["failure_map"])
                            if data.get("failure_map") else None)
        self.no_target_fired = bool(data.get("no_target_fired", False))
        self.failed_plans = list(data.get("failed_plans", []))
        self.planner_stall = bool(data.get("planner_stall", False))
        self.stall_counts = dict(data.get("stall_counts")
                                 or {"signature": 0, "movement": 0,
                                     "talk": 0})
        self.stall_steps = list(data.get("stall_steps", []))
        self.stall_recovered = int(data.get("stall_recovered", 0))
        self.party_fainted = bool(data.get("party_fainted", False))
        first = data.get("planner_first") or [0, 0]
        self.planner_first_ok, self.planner_first_total = int(first[0]), int(first[1])
        trigger_state = data.get("trigger_state", {})
        self.decision_history = list(trigger_state.get("decision_history", []))
        self.attempts = list(trigger_state.get("attempts", []))
        self.stall_guard.stall_replans = int(
            trigger_state.get("stall_replans", self.counters.stall_replans))
        self.stall_guard.progress_since_stall = bool(
            trigger_state.get("progress_since_stall", True))
        self.stall_guard.stalled = bool(
            trigger_state.get("stalled", self.stall_guard.stall_replans >= 2))
        self.stalled = self.stall_guard.stalled
        self.replans = int(trigger_state.get("replans", self.counters.replans))
        self.whiteouts = int(trigger_state.get("whiteouts", self.counters.whiteouts))
        self.pending_triggers = [
            Trigger(item["kind"], item["reason"], item["planner_value"],
                    item.get("detail", {}))
            for item in trigger_state.get("pending_triggers", [])]
        self.pending_trigger_step = trigger_state.get("pending_trigger_step")
        cursor = data.get("policy_cursor")
        if cursor is not None and hasattr(self.policy, "cursor"):
            self.policy.cursor = int(cursor)
        self.start_state = str(state_path)
        self.start_state_sha = _sha256(state_path)
        self.start_ram_hash = self.emu.ram_hash()
        self.memory_sha = _sha256(memory_path)
        self.resumed_from = str(stem)
        self.ready = True
        return data

    def save_memory(self, stem: str | Path) -> dict:
        """Save the game state plus harness memory. Setup only, never mid-run."""
        stem = Path(stem)
        state_path = self.emu.save_state_to(stem.with_suffix(".state"))
        data = {
            "format": "pokellmon-run-memory-v1",
            "prompt_version": PROMPT_VERSION,
            "step": self.step,
            "frame": self.emu.frame_counter,
            "counters": asdict(self.counters),
            "policy_cursor": getattr(self.policy, "cursor", None),
            "recent": list(self.history[-6:]),
            "failures": self.failures,
            "talked_to": sorted(self.talked_to),
            "world": self.world.to_dict(),
            "journal": self.journal.to_dict(),
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "checkpoints": sorted(self.checkpoint_hit),
            "recent_calls": list(self.recent_calls),
            "triggers": list(self.triggers),
            "last_planner_trigger": self.last_planner_trigger,
            "target": self.target.to_dict() if self.target is not None else None,
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
            "notes": list(self.notes),
            "thread": list(self.thread),
            "plan_queue": list(self.plan_queue),
            **({"own_plan": self.own_plan,
                "own_plan_written": self.own_plan_written}
               if self.own_plan else {}),
            "targets_since_progress": self.targets_since_progress,
            "target_history": self.target_history.to_dict(),
            "target_failures": self.target_failures.to_dict(),
            **({"route_failures": self._route_failures_dict(),
                "failure_map": (list(self.failure_map)
                                if self.failure_map else None)}
               if self.config.target_fixes else {}),
            "no_target_fired": getattr(self, "no_target_fired", False),
            "loop_history": list(self.loop_history),
            "failed_plans": list(self.failed_plans),
            "planner_stall": self.planner_stall,
            "stall_counts": dict(self.stall_counts),
            "stall_steps": list(self.stall_steps),
            "stall_recovered": self.stall_recovered,
            "party_fainted": self.party_fainted,
            "planner_first": [self.planner_first_ok,
                              self.planner_first_total],
            "trigger_state": {
                "decision_history": list(self.decision_history),
                "attempts": list(self.attempts),
                "stall_replans": self.stall_guard.stall_replans,
                "progress_since_stall": self.stall_guard.progress_since_stall,
                "stalled": self.stall_guard.stalled,
                "replans": self.replans,
                "whiteouts": self.whiteouts,
                "pending_triggers": [
                    {"kind": trigger.kind, "reason": trigger.reason,
                     "planner_value": trigger.planner_value,
                     "detail": trigger.detail}
                    for trigger in self.pending_triggers],
                "pending_trigger_step": self.pending_trigger_step,
            },
        }
        memory_path = stem.with_suffix(".json")
        memory_path.write_text(json.dumps(data, indent=2, sort_keys=True))
        return {"state": str(state_path), "memory": str(memory_path),
                "memory_sha256": _sha256(memory_path)}

    def _reset_memory(self) -> None:
        self.journal = Journal()
        self.history = []
        self.failures = {}
        self.talked_to = set()
        self.counters = RunCounters()
        self.step = 0
        self.model_calls_needed = 0
        self.stop_reason = ""
        self.rows = []
        self.pending_planner = None
        self.plan = self.initial_plan
        self.target = None
        self._start_trip()
        self._reset_own_plan()
        self.started = False
        self.checkpoint_hit = set()
        self.recent_calls = []
        self.triggers = []
        self.last_planner_trigger = ""
        self.decision_history = []
        self.attempts = []
        self.stall_guard = StallGuard()
        self.stalled = False
        self.replans = 0
        self.whiteouts = 0
        self.pending_triggers = []
        self.pending_trigger_step = None
        self.planner_suppressed = ""
        self.new_tiles = 0
        self.party_fainted = False
        self.failed_plans = []
        self.loop_history = []
        self.stall_counts = {"signature": 0, "movement": 0, "talk": 0}
        self.stall_steps = []
        self.stall_recovered = 0
        self.step_blocked_reason = ""
        self.plan_done_fired = False

    # -- loop -------------------------------------------------------------

    def run(self) -> dict:
        if not self.ready:
            raise RuntimeError("load_start or load_memory before run")
        if self.live is not None:
            self.config.real_time = True
            self.emu.enable_audio(48000)
            self.emu.frame_hook = self._live_frame
            self.pacer = Pacer(self.config.fps)
            self.live.set_meta({
                "model": self.config.model,
                "policy": self.config.policy_name,
                "adapter_hash": self.config.adapter_hash,
                "seed": self.config.seed,
                "prompt_version": PROMPT_VERSION,
                "game_clock": self.config.game_clock,
                "fps": self.config.fps,
            })
            self.live.set_status(state="running")
        else:
            self.emu.frame_hook = self.extra_frame_hook
        self.run_started = time.time()
        self._open_outputs()
        self._write_manifest()
        try:
            while not self._should_stop():
                self._step_once()
                self._autosave()
        except StopIteration:
            self.stop_reason = self.stop_reason or "policy exhausted"
        except Exception as exc:  # keep the evidence and stop cleanly
            self.stop_reason = f"runner error: {exc}"
            raise
        finally:
            self.emu.frame_hook = None
            self._write_manifest(final=True)
            self._close_outputs()
            if self.live is not None:
                self.live.set_status(state="finished",
                                     summary=self.summary())
        return self.summary()

    def _autosave(self) -> None:
        if (not self.config.autosave
                or self.step - self.saved_step < self.config.autosave_steps
                or read_state(self.emu)["situation"] != "free"):
            return
        self.saved_step = self.step
        stem = Path(self.config.autosave)
        # Written beside the last one and swapped in, so a kill while saving
        # never leaves a state and a memory from different steps.
        self.save_memory(stem.with_name(stem.name + "_new"))
        for suffix in (".state", ".json"):
            stem.with_name(stem.name + "_new" + suffix).replace(
                stem.with_name(stem.name + suffix))

    def _should_stop(self) -> bool:
        if self.config.max_stale_steps is not None and \
                self.step - self.last_progress_step >= self.config.max_stale_steps:
            self.stop_reason = "no progress"
            return True
        if self.config.max_steps is not None and self.step >= self.config.max_steps:
            self.stop_reason = "max steps"
            return True
        if self.config.max_seconds is not None \
                and time.time() - self.run_started >= self.config.max_seconds:
            self.stop_reason = "safety wall clock"
            return True
        if self.counters.model_calls >= self.config.max_model_calls:
            self.stop_reason = "budget: model calls"
            return True
        if self.counters.tokens_in + self.counters.tokens_out >= self.config.max_tokens:
            self.stop_reason = "budget: tokens"
            return True
        return False

    def _budget_left(self) -> bool:
        if self.counters.model_calls >= self.config.max_model_calls:
            self.stop_reason = "budget: model calls"
            return False
        if self.counters.tokens_in + self.counters.tokens_out >= self.config.max_tokens:
            self.stop_reason = "budget: tokens"
            return False
        return True

    # -- live view and model clock ---------------------------------------

    def _live_frame(self, frame: int) -> None:
        """Read-only per-frame hook: encode the screen and drain audio."""
        if self.live is None:
            return
        fast = self.config.fast_actions and not self._model_thinking
        try:
            if not fast or frame % FAST_FRAME_EVERY == 0:
                self.live.push_frame(frame, self.emu.png_bytes())
            pcm = self.emu.read_audio()
            if pcm and not fast:
                self.live.push_audio(frame, pcm, self.emu.audio_rate)
        except Exception:
            self.live.stats["frame_errors"] = \
                self.live.stats.get("frame_errors", 0) + 1
        # fast_actions: thinking frames are paced by _policy_call's clock.
        if self.config.real_time and not self.config.fast_actions:
            self.pacer.wait()
            self.live.stats["late_frames"] = self.pacer.late

    def _policy_call(self, fn, obs):
        """Call a policy; with the run clock, step frames while it thinks."""
        if not self.policy.is_model:
            return fn(obs), 0
        if self.config.game_clock == "pause":
            if self.live is not None:
                self.live.set_thinking(True)
            try:
                # A replayed policy steps its recorded think frames itself
                # and reports them, so the runner re-reads the screen as live.
                value = fn(obs)
                return value, int(getattr(self.policy, "think_frames", 0) or 0)
            finally:
                if self.live is not None:
                    self.live.set_thinking(False)
        if self.live is not None:
            self.live.set_thinking(True)
        result = {"value": None, "error": None}

        def worker():
            try:
                result["value"] = fn(obs)
            except BaseException as exc:  # propagate on the runner thread
                result["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        clock = Pacer(self.config.fps)
        frames = 0
        self._model_thinking = True
        try:
            while thread.is_alive():
                self.emu.step(1)
                clock.wait()
                frames += 1
        finally:
            self._model_thinking = False
        thread.join()
        if self.live is not None:
            self.live.set_thinking(False)
        if result["error"] is not None:
            raise result["error"]
        return result["value"], frames

    def _step_once(self) -> None:
        step = self.step
        before = read_state(self.emu)
        frame = self.emu.frame_counter
        if (self.config.shop and not before["in_battle"]
                and shop.at_menu(self.emu)):
            before["situation"] = "shop"
        visited_before = set(self.world.visited)
        if not self.journal.conversation:
            self.journal.conversation_speaker = self.last_speaker
        self.off_target = False
        entry = self.journal.add(before, step)
        self._bind_battle_intro(entry, before)
        self._credit_conversations(before)
        new_entries = [{"map": entry.map, "text": entry.text}] if entry else []
        if entry:
            self.world.note_new_text(before, self.step)
        seen_before = sum(len(tiles) for tiles in self.world.seen.values())
        if before["map_name"] != NEW_GAME:
            self.world.update(before, step)
        self.new_tiles = (sum(len(tiles) for tiles in self.world.seen.values())
                          - seen_before)
        if self.config.target_fixes:
            self._visit_failures(before)
        target = self.target
        if (target is not None and self.trip_stopped
                and before["situation"] == "free"):
            # What stopped the trip is over: the planner says what comes next.
            self.pending_triggers.append(self._finish_target(
                f"ended: {self.trip_stopped}", before,
                Trigger("no target", f"{target.label} stopped: "
                        f"{self.trip_stopped}", "no target",
                        {"label": target.label})))
            self.pending_trigger_step = self.pending_trigger_step or step
            target = None
        if (self.config.target_fixes and target is not None
                and (target.kind == "region"
                     and target_done(target, before, self.world)
                     or target.kind == "npc" and self._talked_and_gone(
                         target, before)
                     or self.config.talk_fixes and target.exec_calls
                     and target.kind in ("npc", "sign")
                     and before["situation"] == "free"
                     and target_done(target, before, self.world))):
            # The area's last unseen tiles came into view on the last step,
            # after its done check ran on the old seen tiles (or the person
            # left as the talk ended): finish it now, before the executor is
            # asked to go to a label that is gone.
            self.pending_triggers.append(self._finish_target(
                "done", before,
                Trigger("target done", f"target done: {target.label}",
                        "target done", {"label": target.label})))
            self.pending_trigger_step = self.pending_trigger_step or step
            self.targets_since_progress += 1
        situation = before["situation"]
        if situation == "non_gameplay" and before["map_name"] == NEW_GAME:
            # Nothing on screen takes input: let it play out, ask no one.
            waited = 0
            while (waited < INTRO_WAIT_FRAMES and read_state(self.emu)[
                    "situation"] == "non_gameplay"):
                self.emu.step(INTRO_WAIT_SLICE)
                waited += INTRO_WAIT_SLICE
            self._record(step, frame, situation, True, "wait",
                         f"ok: waited {waited} frames", 0, 0, None, "", [],
                         planner_called=False)
            self.step += 1
            return

        planner_called = False
        planner_idle = 0
        planner_trigger = ""
        planner_reasons: list[str] = []
        planner_trigger_step = None
        if (self.plan is None and self.target is None
                and not self.pending_triggers and not self.started
                and before["map_name"] != NEW_GAME):
            self.pending_triggers = [Trigger("start", "start", "start")]
            self.pending_trigger_step = step
        if before["map_name"] == NEW_GAME:
            # No target or plan exists before the bedroom: the intro is
            # answered by the executor alone, and planning starts there.
            self.pending_triggers = []
        if self.pending_triggers and not (self.config.target_fixes
                                          and before.get("in_battle")):
            # target_fixes: a trigger raised in a battle (a gym leader's
            # talk is done once the battle starts) waits for the battle to
            # end; before, the planner was asked at every battle step and
            # named the leader again each time.
            pending = self.pending_triggers
            self.pending_triggers = []
            planner_trigger_step = self.pending_trigger_step
            self.pending_trigger_step = None
            primary = choose_primary(pending)
            planner_trigger = primary.planner_value
            planner_reasons = [trigger.reason for trigger in pending]
            if self.plan_queue and primary.planner_value not in PLAN_CONTINUES:
                self._thread_event(f"rest of plan dropped ({primary.reason})")
                self.plan_queue = []
            if self.plan_queue and self._next_plan_step(step, before):
                pass
            elif self._budget_left():
                planner_called, planner_idle = self._replan_step(
                    step, before, primary, planner_reasons, planner_trigger_step)
            else:
                self.planner_suppressed = "budget"
            if planner_idle:
                # The game clock ran while the planner thought: act on what
                # is on screen now, not on the state read before the call,
                # and read the page that finished printing meanwhile before
                # anything presses A on it.
                seen = before
                before = read_state(self.emu)
                situation = before["situation"]
                if ((seen["map_group"], seen["map_num"])
                        != (before["map_group"], before["map_num"])):
                    # A warp or a blackout happened while it thought: the
                    # plan was made for a map the player has left, so end
                    # it and plan again here (deepseek_flash_v030 step 295).
                    before = settle_after_warp(self.emu,
                                               self.config.warp_settle)
                    self._moved_while_planning(step, frame, seen, before,
                                               planner_called, planner_idle,
                                               planner_trigger, planner_reasons,
                                               planner_trigger_step)
                    return
                entry = self.journal.add(before, step)
                if entry:
                    new_entries.append({"map": entry.map, "text": entry.text})
                    self.world.note_new_text(before, self.step)

        obs = self._observation(before)
        rendered = obs.render()
        peek = self.policy.peek()

        if self.config.auto and situation in AUTO_SITUATIONS \
                and peek in (None, "advance", "press_a"):
            if before["map_name"] == NEW_GAME and not before["text_ready"]:
                # The intro types slowly and some pages clear themselves:
                # read each page once complete, before any A can skip it.
                for _ in range(INTRO_WAIT_FRAMES):
                    self.emu.step(1)
                    before = read_state(self.emu)
                    if before["text_ready"] or before["situation"] != situation:
                        break
                entry = self.journal.add(before, step)
                if entry:
                    new_entries.append({"map": entry.map, "text": entry.text})
                if before["situation"] != situation:
                    self._record(step, frame, situation, True, "wait",
                                 "ok: waited for the page", 0, 0, None, "",
                                 [], planner_called=False)
                    self.step += 1
                    return
            call = self.policy.act(obs) if peek is not None else None
            rendered_call = call.render() if call is not None else "advance()"
            started = time.perf_counter()
            if (self.config.loop_guard and situation == "dialogue"
                    and self.stale_text >= STALE_TEXT_LIMIT):
                self.stale_text = 0
                rendered_call = "press_b()"
                # B leaves a list (a text page needs one more to reach it).
                for _ in range(8):
                    self.tools._tap("b", 90)
                    if read_state(self.emu)["situation"] != "dialogue":
                        break
                result = (f"ok: pressed B; {STALE_TEXT_LIMIT} pages with "
                          f"nothing new -> {read_state(self.emu)['situation']}")
            else:
                result = self.tools.advance()
            latency = time.perf_counter() - started
            after = read_state(self.emu)
            self._lift_on_party_change(before, after)
            progress = progress_events(
                before, after, new_entries=new_entries,
                visited_before=visited_before,
                visited_after=set(self.world.visited))
            newly = self._refresh_plan(after)
            progress += self._subgoal_progress(newly)
            self._detect_triggers(step, before, after, progress, newly,
                                  None, None, True)
            self.counters.auto_steps += 1
            stale = situation == "dialogue" and not progress
            self.stale_text = self.stale_text + 1 if stale else 0
            self._record(step, frame, situation, True, rendered_call, result,
                         latency, 0, None, None, progress,
                         planner_called=planner_called, idle_frames=0,
                         planner_idle_frames=planner_idle,
                         planner_trigger=planner_trigger,
                         planner_reasons=planner_reasons,
                         planner_trigger_step=planner_trigger_step)
            self.step += 1
            return

        if not self._budget_left():
            raise StopIteration
        if (situation == "free" and self.policy.is_model
                and (self.config.harness_walks or self.config.own_plan
                     or self._travelling())):
            started = time.perf_counter()
            if self.target is None:
                if not self.pending_triggers:
                    self.pending_triggers = [Trigger(
                        "no target", "no target", "no target", {})]
                    self.pending_trigger_step = step
                result = "ok: waiting for the planner"
                call_text = "no target"
                self._record(step, frame, situation, True, call_text, result,
                             time.perf_counter() - started, 0, rendered, "",
                             [], planner_called=planner_called,
                             planner_idle_frames=planner_idle,
                             planner_trigger=planner_trigger,
                             planner_reasons=planner_reasons,
                             planner_trigger_step=planner_trigger_step)
                self.step += 1
                return
            call_text, result = self._execute_target(before)
            after = read_state(self.emu)
            if (after["map_group"], after["map_num"]) != \
                    (before["map_group"], before["map_num"]):
                after = settle_after_warp(self.emu, self.config.warp_settle)
            walked = self._target_call(call_text)
            # A trip handles a text on the way itself (_advance_trip).
            if self.config.facts_not_verdicts and not self._travelling():
                result = blocked_walk_result(
                    walked, result, self.world.points(before),
                    (after["map_group"], after["map_num"])
                    == (before["map_group"], before["map_num"]))
            # A conversation belongs to the walk that opened it, as it does
            # for a call the model made.
            self.last_speaker = speaker_for(walked, result,
                                            self.world.points(before), after)
            self._lift_on_party_change(before, after)
            target_trigger = self._advance_target(before, after, walked,
                                                  result)
            if self.config.own_plan:
                self._note_walk(before, after, call_text, result)
            progress = progress_events(before, after, new_entries=[],
                                       visited_before=visited_before,
                                       visited_after=set(self.world.visited))
            self.counters.harness_exec_calls += 1
            if result.startswith("error:"):
                self.counters.harness_exec_errors += 1
            self._detect_triggers(step, before, after, progress, [],
                                  walked, result,
                                  not self.config.own_plan,
                                  target_trigger=target_trigger)
            self._record(step, frame, situation, True, call_text, result,
                         time.perf_counter() - started, 0, rendered, "",
                         progress, planner_called=planner_called,
                         planner_idle_frames=planner_idle,
                         planner_trigger=planner_trigger,
                         planner_reasons=planner_reasons,
                         planner_trigger_step=planner_trigger_step)
            self.step += 1
            return
        started = time.perf_counter()
        call, idle_frames = self._policy_call(self.policy.act, obs)
        latency = time.perf_counter() - started
        self.off_target = self._off_target(call, situation)
        if self.off_target:
            self.counters.off_target += 1
        self.counters.latency_ms += latency * 1000
        if call is None:
            self.stop_reason = "policy returned no call"
            raise StopIteration
        replay_idle = int(getattr(self.policy, "next_idle_frames", 0) or 0)
        if not self.policy.is_model and replay_idle:
            self.emu.step(replay_idle)
            idle_frames = replay_idle
        tokens_out = int(getattr(self.policy, "last_tokens_out", 0) or 0)
        tokens_in = int(getattr(self.policy, "last_tokens_in", 0) or 0)
        if not tokens_in:
            tokens_in = rendered.total_tokens
        if self.policy.is_model:
            self.counters.model_calls += 1
            self.counters.tokens_in += tokens_in
            self.counters.tokens_out += tokens_out
        self.counters.rendered_prompts += 1
        self.counters.rendered_prompt_tokens += rendered.total_tokens
        if call.name in MODEL_TOOLS:
            self.model_calls_needed += 1
        rejected = (getattr(self.policy, "rejected", "")
                    if self.policy.is_model else "")
        observed_map = before["map_name"]
        observed_position = [before["x"], before["y"]]
        observed_target = (self.target.to_dict()
                           if self.target is not None else None)
        executed = read_state(self.emu)
        executed_map = executed["map_name"]
        executed_position = [executed["x"], executed["y"]]
        drift = ((executed["map_group"], executed["map_num"])
                 != (before["map_group"], before["map_num"]))
        if drift:
            result = (f"interrupted: map changed while thinking "
                      f"(now {executed['map_name']})")
            self.counters.interrupted += 1
        else:
            result = (rejected or self._off_plan(call, executed, situation)
                      or self._execute(call, situation))
        if (call.name == "choose" and result.startswith("ok")
                and str(call.args[0]).lower() == "no"):
            self.journal.declined()
        after = read_state(self.emu)
        if (after["map_group"], after["map_num"]) != \
                (executed["map_group"], executed["map_num"]):
            after = settle_after_warp(self.emu, self.config.warp_settle)
        if self.config.facts_not_verdicts:
            result = blocked_walk_result(
                call, result, self.world.points(before),
                (after["map_group"], after["map_num"])
                == (executed["map_group"], executed["map_num"]))
        if situation == "free":
            # A conversation belongs to the free-movement call that opened it,
            # including a go_to that walks into a sign.
            self.last_speaker = speaker_for(call, result,
                                            self.world.points(before), after)
        self.history.append(f"{call.render()} -> {result}")
        self.history = self.history[-6:]
        if result.startswith("error:"):
            self.counters.errors += 1
        if result.startswith("error:") and not (
                self.config.facts_not_verdicts
                and result.startswith(HARNESS_REFUSALS)):
            failed = self.failures.setdefault(before["map_name"], [])
            if call.render() not in failed:
                failed.append(call.render())
        progress = progress_events(
            before, after, new_entries=new_entries,
            visited_before=visited_before, visited_after=set(self.world.visited))
        target_trigger = self._advance_target(before, after, call, result)
        newly = []
        for event in progress:
            if event["type"] == "battle_result" and event["result"] == "won":
                self.counters.battles_won += 1
            if event["type"] == "battle_result":
                self._lift_failures_after_event(
                    (after["map_group"], after["map_num"]), "a battle")
        self._lift_on_party_change(before, after)
        self._detect_triggers(step, before, after, progress, newly,
                              call, result, False, drift=drift,
                              target_trigger=target_trigger)
        raw = getattr(self.policy, "last_raw", "") or call.render()
        self._record(step, frame, situation, False, call.render(), result,
                     latency, tokens_out, rendered, raw, progress,
                     planner_called=planner_called, idle_frames=idle_frames,
                     planner_idle_frames=planner_idle,
                     planner_trigger=planner_trigger,
                     planner_reasons=planner_reasons,
                     planner_trigger_step=planner_trigger_step,
                     tokens_in=tokens_in, observed_map=observed_map,
                     observed_target=observed_target,
                     observed_position=observed_position,
                     executed_map=executed_map,
                     executed_position=executed_position,
                     thinking_frames=max(
                         0, executed["frame"] - before["frame"])
                     if "frame" in executed and "frame" in before else 0)
        self.step += 1

    def _moved_while_planning(self, step: int, frame: int, seen: dict,
                              now: dict, planner_called: bool,
                              planner_idle: int, planner_trigger: str,
                              planner_reasons: list[str],
                              planner_trigger_step: int | None) -> None:
        self._thread_event(f"entered {now['map_name']}")
        self.world.set_arrival(seen, now, "", step)
        whiteout = whiteout_trigger(seen, now, None,
                                    self.party_fainted or party_wiped(seen))
        self.party_fainted = False
        if whiteout is not None:
            self.whiteouts += 1
            self.counters.whiteouts += 1
            if self.plan_queue:
                self._thread_event(f"rest of plan dropped ({whiteout.reason})")
                self.plan_queue = []
        trigger = whiteout or Trigger(
            "ended by map change", f"map changed to {now['map_name']} "
            "while planning", "ended by map change", {"map": now["map_name"]})
        self._finish_target("ended: left map", now, trigger)
        self.pending_triggers = [trigger]
        self.pending_trigger_step = step
        self._record(step, frame, now["situation"], True, "wait",
                     f"ok: the map changed to {now['map_name']} while the "
                     "planner thought", 0, 0, None, "", [],
                     planner_called=planner_called,
                     planner_idle_frames=planner_idle,
                     planner_trigger=planner_trigger,
                     planner_reasons=planner_reasons,
                     planner_trigger_step=planner_trigger_step)
        self.step += 1

    def _replan_step(self, step: int, state: dict, primary: Trigger,
                     reasons: list[str], trigger_step: int | None):
        """Call the planner once for the current state; return (called, idle)."""
        self.plan_done_fired = False
        self.planner_stall = primary.planner_value == "stall"
        self.policy.previous_targets = set()
        key = (state["map_group"], state["map_num"])
        self._refusal_context(state)
        objective_context = self._objective_context(state)
        self.policy.objective_context = objective_context
        planner_obs = self._observation(state)
        if self.config.target_fixes and not self._targets_left(planner_obs):
            # Every CHECKLIST label is done, exhausted or failed twice in
            # this map visit, so any reply is refused and the visit can
            # never end (E6 oaks_lab_masked_off97: 24 of 40 decisions).
            self.stop_reason = "no targets left"
            raise StopIteration(self.stop_reason)
        if self.config.own_plan:
            planner_obs.think = self.policy.think = self._thinks(primary)
            self.policy.own_plan = True
            self.policy.current_plan = list(self.own_plan)
        rendered = planner_obs.render_planner(primary.planner_value)
        self.policy.planner_prompt = rendered.text
        self.policy.planner_names_shown = planner_obs.names_shown
        self.policy.planner_trigger = primary.planner_value
        started = time.perf_counter()
        spec, idle = self._policy_call(self.policy.plan, planner_obs)
        latency = time.perf_counter() - started
        self.policy.planner_trigger = ""
        self.counters.latency_ms += latency * 1000
        return self._planner_reply(step, state, key, spec, idle, latency,
                                   rendered, primary, reasons, trigger_step)

    def _note_route_failure(self, map_key, label: str, reason: str) -> None:
        """target_fixes: count a failure that only said no route over seen
        tiles, so new ground on that map can lift it."""
        if self.config.target_fixes and any(
                words in reason for words in ROUTE_UNKNOWN):
            key = (tuple(map_key), label)
            self.route_failures[key] = self.route_failures.get(key, 0) + 1

    def _visit_failures(self, state: dict) -> None:
        """target_fixes: failure counts are per map visit, as the planner is
        told ("failed twice in this map visit"); before, they were never
        reset. A failure for want of a seen route is lifted once new tiles
        on that map are seen, or a talk there is done (_finish_target): a
        door that had no known path may have one."""
        key = (state["map_group"], state["map_num"])
        if self.failure_map is not None and key != self.failure_map:
            self.target_failures = FailureCounter()
            self.route_failures = {}
        self.failure_map = key
        if self.new_tiles:
            self._lift_route_failures(key)

    def _talked_and_gone(self, target, state: dict) -> bool:
        """An npc target talked to in this scene whose person has left."""
        key = (state["map_group"], state["map_num"])
        talked = (self.world.talked_since(key, target.label, target.set_step)
                  if self.config.facts_not_verdicts
                  else self.world.talk_done(key, target.label))
        return (key == tuple(target.map_key) and bool(target.object_id)
                and self.world.npc_object(key, target.object_id) is None
                and talked)

    def _lift_failures_after_event(self, key, what: str) -> None:
        """facts_not_verdicts: a battle or a new scene changes the game, so a
        failure on map ``key`` from before it no longer refuses the target,
        and KNOWN says it came before (sft_v3e2_primer2: D2 failed twice
        while Oak's and the rival's scripts held the player, was refused for
        the rest of the visit and the run ended with no targets left)."""
        if not self.config.facts_not_verdicts:
            return
        counts = self.target_failures.counts
        for failure in [f for f in counts if f[0] == key]:
            del counts[failure]
        for failure in [f for f in self.route_failures if f[0] == key]:
            del self.route_failures[failure]
        name = MAPS.get(key, {}).get("name")
        mark = f" (before {what} at step {self.step})"
        if name in self.failures:
            self.failures[name] = [entry if entry.endswith(")") and " (before "
                                   in entry else entry + mark
                                   for entry in self.failures[name]]

    def _lift_on_party_change(self, before: dict, after: dict) -> None:
        """lift_on_party: a new POKeMON in the party is a game change."""
        if (self.config.lift_on_party
                and len(after.get("party") or []) > len(before.get("party") or [])):
            self._lift_failures_after_event(
                (after["map_group"], after["map_num"]), "a new POKéMON")

    def _lift_route_failures(self, key) -> None:
        """Undo the failures on map ``key`` that only said no route."""
        counts = self.target_failures.counts
        for failure in [f for f in self.route_failures if f[0] == key]:
            left = counts.get(failure, 0) - self.route_failures.pop(failure)
            if left > 0:
                counts[failure] = left
            else:
                counts.pop(failure, None)

    def _route_failures_dict(self) -> dict:
        counter = FailureCounter()
        counter.counts = dict(self.route_failures)
        return counter.to_dict()

    def _targets_left(self, obs) -> bool:
        """A CHECKLIST label the planner could still set (as resolve_target
        refuses done, exhausted and failed labels; blocked edges are never
        targets)."""
        refused = (set(self.policy.failed_targets)
                   | set(self.policy.done_labels)
                   | set(self.policy.exhausted_targets))
        return (any(item["kind"] != "edge" and item["label"] not in refused
                    for item in obs.point_items or [])
                or any(name not in refused
                       for name in self.policy.travel_places or ()))

    def _refusal_context(self, state: dict) -> None:
        """Set what the planner may not target now on the policy."""
        key = (state["map_group"], state["map_num"])
        self.policy.failed_targets = self.target_failures.blocked_targets(key)
        exhausted = {}
        # facts_not_verdicts: a map's only way out is never refused as
        # exhausted (sft_v3e2_primer4: after a blackout the stairs were
        # 2F's only exit, were refused, and the run ended with no targets).
        ways_out = [item["label"] for item in self.world.points(state)
                    if item["kind"] in ("door", "exit")]
        only_exit = (ways_out[0] if self.config.facts_not_verdicts
                     and len(ways_out) == 1 else None)
        for item in self.world.points(state):
            label, kind = item["label"], item["kind"]
            if label == only_exit:
                continue
            if kind == "npc" and self.world.same_reply(state, label) \
                    and self.world.nothing_new(state, label):
                exhausted[label] = ("the last two replies were the same and "
                                    "nothing changed since")
            elif kind == "sign" and self.world.read_same2(state, label) \
                    and self.world.read_nothing_new(state, label):
                exhausted[label] = ("the last two reads were the same text "
                                    "and nothing changed since")
            elif kind == "door":
                quiet = self.world.door_exhausted(state, label,
                                                  QUIET_VISITS_SHOWN)
                if quiet:
                    exhausted[label] = (f"nothing new was read there in the "
                                        f"last {quiet} visits and nothing "
                                        "new anywhere since")
        # own_plan: the page says so on that line, and the model decides.
        self.policy.exhausted_targets = ({} if self.config.own_plan
                                         else exhausted)
        done = {}
        for item in self.world.points(state):
            label, kind = item["label"], item["kind"]
            if (kind == "npc" and not self.config.facts_not_verdicts
                    and self.world.talk_done(key, label)):
                done[label] = "talked to"
            elif kind == "sign" and self.world.read_count(state, label):
                done[label] = "read"
            # Doors, edges and regions are not one-time points: a listed
            # region still has unseen ground beside the player's path.
        self.policy.done_labels = (done if self.config.refuse_done_targets
                                   else {})
        self.policy.done_places = set(self.done_places)
        self.policy.travel_places = self._travel_places(state)
        # world.points() above has just measured what can be walked to.
        self.policy.walk_tiles = (set(self.world.reach)
                                  if self.config.own_plan else None)

    def _planner_reply(self, step: int, state: dict, key, spec, idle: int,
                       latency: float, rendered, primary: Trigger,
                       reasons: list[str], trigger_step: int | None):
        if self.config.own_plan:
            quick = getattr(self.policy, "turn", "") == "quick"
            self.quick_turns = self.quick_turns + 1 if quick else 0
            self.reply_refused = spec is None
            goals = getattr(self.policy, "plan_lines", [])
            if goals:
                self.own_plan = goals
                self.own_plan_written = f"step {step}, {state['map_name']}"
                # The first goal is the why the executor pages show.
                self._adopt_objective({"text": goals[0]}, state,
                                      primary.planner_value)
        if spec is None:
            # A rejected reply is still a model call: count it, log it on this
            # step's row, and ask again next step.
            rejected = getattr(self.policy, "rejected", "") or "error: no reply"
            print(f"planner rejected: {rejected!r} "
                  f"raw={(getattr(self.policy, 'last_raw', '') or '')[:400]!r}",
                  flush=True)
            self._count_planner_call(rendered)
            self.counters.planner_rejects += 1
            self._remember_refusal(state, rejected)
            self.planner_first_total += 1
            self.pending_planner = self._planner_record(
                rendered, latency, primary, reasons, trigger_step, None)
            self.planner_stall = False
            self.pending_triggers = [Trigger("no target", "no target",
                                             "no target", {})]
            self.pending_trigger_step = step
            return True, idle
        objective_spec = (spec.get("objective")
                          if isinstance(spec, dict) else None)
        field_item = (spec.get("field_item")
                      if isinstance(spec, dict) else None)
        if isinstance(spec, dict) and spec.get("note"):
            self.notes.append({"step": step, "map": state["map_name"],
                               "text": spec["note"]})
            self.notes = self.notes[-NOTES_KEPT:]
        if objective_spec:
            self._adopt_objective(objective_spec, state,
                                  primary.planner_value)
        elif isinstance(spec, dict) and spec.get("objective_error"):
            reason = spec["objective_error"].removeprefix("error: ")
            failed = self.failures.setdefault(state["map_name"], [])
            entry = f"set_objective refused: {reason}"
            if entry not in failed:
                failed.append(entry)
        if isinstance(spec, dict) and "target" in spec:
            self.plan_queue = list(spec.get("queued", []))
            self.thread.append({
                "step": step, "map": state["map_name"],
                "planned": [spec["target"]["label"], *self.plan_queue],
                "said": _aim(spec.get("said") or spec.get("note") or ""),
                "events": [], "texts": 0})
            self.thread = self.thread[-THREAD_KEPT:]
            spec = spec.get("target")
        if field_item:
            # The planner may ask for one bag item on the field; its result is
            # the next planner turn's "Since then" line.
            result = self.tools.use_field_item(field_item["item"],
                                               field_item["slot"])
            self._thread_event(
                f'use_item("{field_item["item"]}", {field_item["slot"]}): '
                f"{result}")
        if isinstance(spec, Plan):  # old scripted/replay plans stay readable
            self.plan = spec
            self.planner_stall = False
            return True, idle

        target = self._adopt_target(spec, state, step)
        self.plan = None
        self.no_target_fired = False
        self._count_planner_call(rendered)
        self.replans += 1
        self.counters.replans += 1
        self.planner_first_total += 1
        if not getattr(self.policy, "last_repaired", False) \
                and not getattr(self.policy, "rejected", ""):
            self.planner_first_ok += 1
        self.pending_planner = self._planner_record(
            rendered, latency, primary, reasons, trigger_step, target)
        self.last_planner_trigger = primary.planner_value
        self.started = True
        self.triggers.extend(reasons)
        self.triggers = self.triggers[-20:]
        if primary.planner_value == "start":
            self._write_manifest()
        if primary.planner_value == "stall":
            self.attempts = []
            self.decision_history = []
            self.loop_history = []
        self.planner_stall = False
        return True, idle

    def _adopt_target(self, spec: dict, state: dict, step: int) -> Target:
        """Make the resolved target current; a place already reached is done."""
        key = (state["map_group"], state["map_num"])
        target = Target(label=spec["label"], intent=spec.get("intent", ""),
                        map_key=key, kind=spec["kind"],
                        source_map_key=key,
                        source_map_name=state["map_name"],
                        tile=tuple(spec["tile"]) if spec.get("tile") else None,
                        direction=spec.get("direction"),
                        place=spec.get("place"),
                        frontier=[list(tile) for tile in spec.get("frontier", [])],
                        object_id=spec.get("object_id"),
                        set_step=step)
        if target.kind == "place" and target_done(target, state, self.world):
            target.state = "done"
            target.outcome = "done"
            self.target_history.add(
                target, state["map_name"],
                step=self.step if self.config.facts_not_verdicts else None)
            if target.kind == "place" and target.place:
                self.done_places.add(target.place)
            self.target = None
            self.pending_triggers = [Trigger(
                "target done", f"target done: {target.label}", "target done",
                {"label": target.label})]
            self.pending_trigger_step = step
        else:
            self.target = target
            self._start_trip()
        return target

    # -- the player's own plan (RunConfig.own_plan) ------------------------

    def _reset_own_plan(self) -> None:
        self.own_plan: list[str] = []
        self.own_plan_written = ""
        self.quick_turns = 0  # planner turns since the last thinking turn
        self.reply_refused = False
        self.saved_step = 0

    def _thinks(self, primary: Trigger) -> bool:
        """A thinking turn: real news, no plan yet, a refused reply, or the
        plan has not had a look for a while."""
        return (primary.planner_value in loop.THINK_TRIGGERS
                or not self.own_plan or self.reply_refused
                or self.quick_turns >= loop.THINK_EVERY)

    def _note_walk(self, before: dict, after: dict, call_text: str,
                   result: str) -> None:
        """What the planner page shows of a walk the code made, as it does
        for a call the model made."""
        self.history = [*self.history, f"{call_text} -> {result}"][-6:]
        if result.startswith("error:"):
            failed = self.failures.setdefault(before["map_name"], [])
            if call_text not in failed:
                failed.append(call_text)
        if (self.target is not None and not self._travelling()
                and result.startswith("ok: stopped at")
                and after["in_battle"]):
            self.trip_stopped = f"a battle started, in {after['map_name']}"

    # -- travel to a visited place (RunConfig.travel) ----------------------

    def _start_trip(self) -> None:
        # (map key, label) pairs that failed on this trip, the last error, and
        # what stopped it (a battle or a text) once something has.
        self.trip_avoid: set[tuple[tuple[int, int], str]] = set()
        self.trip_error = ""
        self.trip_stopped = ""

    def _travelling(self) -> bool:
        return (self.config.travel and self.target is not None
                and self.target.kind == "place"
                and self.target.state == "open")

    def _travel_places(self, state: dict) -> list[str] | None:
        """Visited places that can be walked to from here, nearest first."""
        if not self.config.travel:
            return None
        return [MAPS[key]["name"] for key in trips(self.world, state)]

    def _travel_leg(self, before: dict) -> tuple[str, str]:
        """Go through the next door or edge on the known way to the target."""
        target = self.target
        path = next((path for key, path in trips(
            self.world, before, self.trip_avoid).items()
            if MAPS[key]["name"] == target.place), None)
        if path is None:
            why = f"; {self.trip_error}" if self.trip_error else ""
            return (f'go_to("{target.label}")',
                    f"error: no known way left to {target.label}{why}")
        label = path[0][1]
        return f'go_to("{label}")', self.nav.go_to(label)

    def _advance_trip(self, before: dict, after: dict, call,
                      result: str) -> Trigger | None:
        """Update a trip after one leg, or after a call made while something
        had stopped it."""
        target = self.target
        done = {"label": target.label}
        source = (before["map_group"], before["map_num"])
        here = (after["map_group"], after["map_num"])
        leg = (before["situation"] == "free" and call is not None
               and call.name == "go_to")
        if leg and here != source:
            self.world.set_arrival(before, after, str(call.args[0]), self.step)
            # Failures belong to the map the trip has got to.
            target.map_key = here
        if target_done(target, after, self.world):
            return self._finish_target(
                "done", after, Trigger("target done",
                                       f"target done: {target.label}",
                                       "target done", done))
        if not leg:
            return None
        if result.startswith("ok: stopped at"):
            what = result.split("; ", 1)[-1].split(" (situation")[0]
            self.trip_stopped = f"{what} on the way, in {after['map_name']}"
            return None
        if here != source:
            return None
        if result.startswith("error: no known way left"):
            return self._finish_target(
                f"blocked: {result.removeprefix('error: ')[:120]}", after,
                Trigger("target_blocked", f"target blocked: {target.label}",
                        "target_blocked", {**done, "reason": result[:120]}))
        # This door or edge did not work: look for another known way.
        self.trip_error = result.removeprefix("error: ")[:80]
        self.trip_avoid.add((source, str(call.args[0])))
        return None

    def _next_plan_step(self, step: int, state: dict) -> bool:
        """Take the plan's next label on this map, without a planner call.

        Refused for the same reasons a planner reply is; then the rest of the
        plan is dropped and the planner is called with the reason shown.
        """
        label = self.plan_queue.pop(0)
        self._refusal_context(state)
        obs = self._observation(state)
        spec, error = resolve_target(
            label, points=list(obs.point_items or []), named=set(obs.named),
            failed=self.policy.failed_targets,
            done=self.policy.done_labels,
            exhausted=self.policy.exhausted_targets,
            current_map=state["map_name"], done_places=set(self.done_places),
            travel=self.policy.travel_places,
            tiles=self.policy.walk_tiles)
        if error is not None:
            dropped = " and the rest" if self.plan_queue else ""
            self._thread_event(f"next step {label}{dropped} dropped: "
                               f"{error.removeprefix('error: ')[:100]}")
            self.plan_queue = []
            return False
        spec["intent"] = self.objective.text if self.objective else ""
        self._thread_event(f"next step {label} started in {state['map_name']}")
        self.plan_step_taken = label
        self._adopt_target(spec, state, step)
        self.plan = None
        self.no_target_fired = False
        self.plan_done_fired = False
        return True

    def _outcome_words(self, target: Target, state: dict) -> str:
        """What a person said or a sign read, in the game's words."""
        if target.kind == "npc":
            text = self.world.talk_info(state, target.label).get("last", "")
            verb = "they said"
        elif target.kind == "sign":
            text = (self.world.read_marks.get(self.world.key(state), {})
                    .get(target.label, {}).get("last", ""))
            verb = "it reads"
        else:
            return ""
        text = " ".join(str(text).split())
        if not text:
            return ""
        if len(text) > OUTCOME_CHARS:
            text = text[:OUTCOME_CHARS - 3].rstrip() + "..."
        return f': {verb} "{text}"'

    def _off_plan(self, call, state: dict, situation: str) -> str:
        """Refuse a movement call that serves something other than the target,
        in any situation (a go_to sent while a text box closes still walks).
        The planner chose the target; the executor carries it out or says it
        is blocked. Dialogue, battle and menu calls are never refused."""
        target = self.target
        if (call is None or target is None or target.state != "open"
                or call.name not in ("go_to", "talk_to", "walk_to",
                                     "walk_to_map")
                or target.kind == "place" or not self.policy.is_model
                # A target left behind on another map cannot be worked toward
                # here (deepseek_flash_v030 step 296: the house door refused).
                or tuple(target.map_key) != (state["map_group"],
                                             state["map_num"])):
            return ""
        label = target.label
        way = ("talk_to" if target.kind in ("npc", "sign") else "go_to")
        refusal = (f'{OFF_PLAN}{label}; work toward it, for example '
                   f'{way}("{label}"), or call target_blocked(reason)')
        if call.name in ("go_to", "talk_to") and call.args \
                and str(call.args[0]) != label:
            return refusal
        if call.name == "walk_to_map":
            return refusal
        if call.name == "walk_to" and len(call.args) == 2:
            tile = (int(call.args[0]), int(call.args[1]))
            doors = {tuple(item["tile"]) for item in self.world.points(state)
                     if item["kind"] == "door" and item.get("tile")}
            if tile in doors and tile != target.tile:
                return refusal
        return ""

    def _thread_event(self, text: str) -> None:
        if self.thread:
            self.thread[-1]["events"].append(text)

    def _thread_lines(self) -> list[str]:
        lines = []
        for turn in self.thread:
            events = turn["events"][-THREAD_EVENTS_SHOWN:]
            if len(turn["events"]) > THREAD_EVENTS_SHOWN:
                events = ["..."] + events
            texts = turn["texts"]
            events.append(f"{texts} new text{'s' if texts > 1 else ''} read"
                          if texts else "no new text read")
            said = f' You aimed to: "{turn["said"]}".' if turn["said"] else ""
            lines.append(f"[step {turn['step']}, {turn['map']}] You planned: "
                         f"{', '.join(turn['planned'])}.{said} Since then: "
                         + "; ".join(events))
        return lines

    def _count_planner_call(self, rendered) -> None:
        """Count one planner call, plus its repair retry, in the budget."""
        if self.policy.is_model:
            repaired = bool(getattr(self.policy, "last_repaired", False))
            tokens_in = int(getattr(self.policy, "last_tokens_in", 0) or 0)
            self.counters.model_calls += 2 if repaired else 1
            self.counters.tokens_in += tokens_in or rendered.total_tokens
            self.counters.tokens_out += int(
                getattr(self.policy, "last_tokens_out", 0) or 0)
        self.counters.rendered_prompts += 1
        self.counters.rendered_prompt_tokens += rendered.total_tokens
        self.model_calls_needed += 1

    def _remember_refusal(self, state: dict, rejected: str) -> None:
        """Keep a refused planner target in this map's tried-and-failed list,
        so the next planner turn sees it too."""
        raw = getattr(self.policy, "last_raw", "") or ""
        labels = re.findall(r'set_target\(\s*"([^"]*)"', raw)
        if not labels:
            return
        reason = rejected.removeprefix("error: ")
        reason = re.split(r"; |\. Valid targets", reason)[0][:70]
        entry = f'set_target("{labels[-1]}") refused: {reason}'
        failed = self.failures.setdefault(state["map_name"], [])
        if entry not in failed:
            failed.append(entry)

    def _bind_battle_intro(self, entry, state: dict) -> None:
        """POKELLMON_NPC_NAMES: a trainer battle intro names the person the
        player just talked to; bind only that person's own entry."""
        if not (self.config.npc_names and entry is not None
                and entry.source == "battle"
                and self.last_speaker.startswith("person ")):
            return
        name = trainer_battle_name(entry.text)
        if name:
            self.world.note_npc_name(
                self.world.key(state), self.last_speaker.split(" ", 1)[1], name)

    def _credit_conversations(self, state: dict) -> None:
        """Credit each finished conversation to the person or sign that
        opened it, with its whole text."""
        for conversation in self.journal.finished:
            kind, _, label = conversation["speaker"].partition(" ")
            if kind == "person" and label and self.config.npc_names:
                name = dialogue_name_from_pages(
                    conversation.get("pages")
                    or [conversation.get("text", "")])
                if name:
                    key = (tuple(conversation["key"])
                           if conversation.get("key") else
                           self.world.key(state))
                    self.world.note_npc_name(key, label, name)
            if (kind not in ("person", "sign") and conversation.get("new")
                    and conversation["key"]):
                self.world.note_scene(tuple(conversation["key"]))
                self._lift_failures_after_event(tuple(conversation["key"]),
                                                "a new scene")
            if (kind not in ("person", "sign") or not label
                    or conversation.get("declined")):
                continue
            where = dict(state)
            if conversation["key"]:
                where["map_group"], where["map_num"] = conversation["key"]
            if kind == "sign":
                self.world.record_read(where, label, conversation["text"])
            else:
                self.world.record_talk(where, label, conversation["text"],
                                       step=self.step)
        self.journal.finished = []

    def _planner_record(self, rendered, latency: float, primary: Trigger,
                        reasons: list[str], trigger_step: int | None,
                        target: Target | None) -> dict:
        """What the step row logs about this planner call, accepted or not."""
        return {
            "prompt": rendered.text,
            "tokens": rendered.total_tokens,
            "dropped": rendered.dropped,
            "tokens_in": int(getattr(self.policy, "last_tokens_in", 0) or 0)
            or rendered.total_tokens,
            "tokens_out": int(getattr(self.policy, "last_tokens_out", 0) or 0),
            "latency_ms": round(latency * 1000, 3),
            "raw": getattr(self.policy, "last_raw", ""),
            "thought": getattr(self.policy, "thought", ""),
            "turn": getattr(self.policy, "turn", ""),
            "rejected": getattr(self.policy, "rejected", ""),
            "repaired": bool(getattr(self.policy, "last_repaired", False)),
            "first_raw": getattr(self.policy, "first_raw", ""),
            "first_rejected": getattr(self.policy, "first_rejected", ""),
            "target": target.to_dict() if target is not None else None,
            "trigger": primary.planner_value,
            "reasons": reasons,
            "trigger_step": trigger_step,
        }

    def _finish_target(self, outcome: str, state: dict,
                       trigger: Trigger | None) -> Trigger | None:
        target = self.target
        if target is None:
            return trigger
        target.state = (outcome.split(":")[0] if outcome.startswith(
            ("done", "expired", "ended", "blocked")) else "ended")
        target.outcome = outcome
        self.target_history.add(
            target, state["map_name"],
            step=self.step if self.config.facts_not_verdicts else None)
        # Quote the game's words only for a done step: a blocked person's
        # last reply is from an earlier talk.
        self._thread_event(f"{target.label} {outcome}"
                           + (self._outcome_words(target, state)
                              if outcome == "done" else ""))
        # A target the executor never went for has not failed: its expiry
        # must not lock the point (seen: the lab's only door locked).
        if outcome.startswith(("blocked", "failed")) or (
                outcome.startswith("expired") and target.attempts):
            self.target_failures.bump(target.map_key, target.label)
            self._note_route_failure(target.map_key, target.label, outcome)
        if (self.config.target_fixes and outcome == "done"
                and target.kind == "npc"):
            # Talking can move people (a gate steps aside): a way that had
            # no route may have one now.
            self._lift_route_failures(tuple(target.map_key))
        self.target = None
        return trigger

    def _objective_context(self, state: dict) -> dict:
        return {"done_places": set(self.done_places),
                "objective_text": (self.objective.text
                                   if self.objective else ""),
                "clues": list(self.journal.clues),
                "texts": [entry.text for entry in self.journal.entries],
                "visited_maps": [MAPS[key]["name"] for key in self.world.visited
                                 if key in MAPS],
                "current_map": state["map_name"]}

    def _adopt_objective(self, spec: dict, state: dict, trigger: str) -> None:
        objective = Objective(text=spec["text"],
                              clue_id=spec.get("clue_id", ""),
                              set_step=self.step, trigger=trigger,
                              source_map=state["map_name"])
        self.objective = objective
        self.objective_history.append(objective.to_dict())
        self.targets_since_progress = 0

    def _off_target(self, call, situation: str) -> bool:
        """True when a free-movement call names something other than the open
        target. Only go_to, talk_to and explore can be told apart; place
        targets have no label to compare with."""
        target = self.target
        if (call is None or target is None or target.state != "open"
                or situation != "free" or not call.args):
            return False
        first = str(call.args[0])
        if call.name in ("go_to", "talk_to") and target.kind != "place":
            return first != target.label
        if call.name == "explore" and target.kind == "region":
            word = {"N": "up", "S": "down", "E": "right",
                    "W": "left"}.get(target.label[1:2], "")
            return first != word
        return False

    @staticmethod
    def _target_call(text: str):
        try:
            from .output import parse_tool_call
            return parse_tool_call(text)
        except Exception:
            return None

    def _execute_target(self, before: dict) -> tuple[str, str]:
        target = self.target
        label = target.label
        if self._travelling():
            return self._travel_leg(before)
        if target.kind == "tile":
            x, y = target.tile
            return f"walk_to({x}, {y})", self.nav.walk_to(x, y)
        if target.kind == "region" and self.config.own_plan:
            return f'go_to("{label}")', self.nav.go_to(label)
        if target.kind in ("npc", "sign"):
            text = f'talk_to("{label}")'
            return text, self.nav.talk_to(label)
        if target.kind in ("door", "exit"):
            text = f'go_to("{label}")'
            return text, self.nav.go_to(label)
        if target.kind == "region":
            word = {"N": "up", "S": "down", "E": "right",
                    "W": "left"}.get(label[1:2], "up")
            text = f'explore("{word}")'
            return text, self.nav.explore(word)
        return f'go_to("{label}")', f"error: cannot execute {target.kind} target"

    def _advance_target(self, before: dict, after: dict, call,
                        result: str) -> Trigger | None:
        """Update the target after one executed call; return a trigger."""
        target = self.target
        if target is None:
            return None
        key = (after["map_group"], after["map_num"])
        map_changed = ((before["map_group"], before["map_num"])
                       != key)
        if call is not None and before.get("situation") == "free" \
                and not getattr(call, "name", "").startswith("invalid"):
            target.calls += 1
            target.exec_calls += 1
            if not self.off_target:
                target.attempts += 1
        if self._travelling() and target.calls < target.expired_after:
            return self._advance_trip(before, after, call, result)
        if (target.kind == "npc" and target.object_id
                and self.world.npc_object(key, target.object_id) is None):
            if (self.config.target_fixes
                    and self._talked_and_gone(target, after)):
                # Talked to in this scene, then the person left (a gate
                # person stepping aside): done, as target_done counts a
                # talk, not "blocked: object gone".
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            return self._finish_target(
                "blocked: object gone", after,
                Trigger("target_blocked",
                        f"target blocked: {target.label} disappeared",
                        "target_blocked", {"label": target.label,
                                           "reason": "object gone"}))
        if call is not None and call.name == "target_blocked":
            reason = str(call.args[0]) if call.args else "not stated"
            return self._finish_target(
                f"blocked: {reason}", after,
                Trigger("target_blocked", f"target blocked: {reason}",
                        "target_blocked", {"reason": reason, "label": target.label}))

        finished = None
        through = False
        if call is not None:
            if call.name == "go_to" and call.args \
                    and str(call.args[0]) == target.label:
                through = True
            elif call.name == "walk_to" and call.args and target.tile \
                    and (int(call.args[0]), int(call.args[1])) == target.tile:
                through = True

        if result.startswith("error:") and not result.startswith(OFF_PLAN):
            label = target.label
            related = False
            if call is not None and call.args:
                first = str(call.args[0])
                if call.name in ("talk_to", "go_to") and first == label:
                    related = True
                if call.name == "walk_to" and target.tile and len(call.args) == 2:
                    related = ((int(call.args[0]), int(call.args[1]))
                               == target.tile)
                # Only the error's own words: its "valid labels now" list
                # names every point, the target among them.
                said = result.split("valid labels now")[0]
                if f"occupied by {label}" in said or label in said:
                    related = True
            if call is not None and call.name == "interact" \
                    and target.kind in ("npc", "sign"):
                related = True
            if related:
                self.target_failures.bump(target.map_key, label)
                self._note_route_failure(target.map_key, label, result)
                if self.target_failures.count(target.map_key, label) >= 2:
                    return self._finish_target(
                        f"blocked: {result.split(':', 1)[-1].strip()[:60]}",
                        after,
                        Trigger("target_blocked",
                                f"target blocked: {label} failed twice",
                                "target_blocked",
                                {"label": label, "reason": result[:80]}))

        if target.kind == "place":
            if target_done(target, after, self.world):
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            if target.calls >= target.expired_after:
                return self._finish_target(
                    "expired", after,
                    Trigger("expired", f"target expired: {target.label}",
                            "expired", {"label": target.label}))
            return None

        if target.kind == "region":
            word = {"N": "north", "S": "south", "E": "east",
                    "W": "west"}.get(target.label[1:2], "")
            if not map_changed:
                # The area moves on as it is seen: follow the label's
                # current tile, so the target shows where it now is.
                now = next((item for item in self.world.points(after)
                            if item["kind"] == "region"
                            and item["label"] == target.label), None)
                if now is not None:
                    target.tile = tuple(now["tile"])
                    target.frontier = [list(tile) for tile in
                                       now.get("frontier", [])]
            if map_changed:
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            if call is not None and call.name == "explore" \
                    and ("stopped at a wall" in result
                         or "stopped at a door or warp" in result
                         or result.startswith("error:")):
                return self._finish_target(
                    "blocked", after,
                    Trigger("target_blocked",
                            f"target blocked: {target.label} (way blocked)",
                            "target_blocked",
                            {"label": target.label, "reason": result[:80]}))
            if target_done(target, after, self.world):
                return self._finish_target(
                    "done", after,
                    Trigger("target done", f"target done: {target.label}",
                            "target done", {"label": target.label}))
            if target.calls >= target.expired_after:
                return self._finish_target(
                    "expired", after,
                    Trigger("expired", f"target expired: {target.label}",
                            "expired", {"label": target.label}))
            return None

        if map_changed:
            via = target.label if through else ""
            self.world.set_arrival(before, after, via, self.step)
            if target.kind == "door" and through:
                self.world.mark_entered(before, target.label)
                finished = Trigger("target done", f"target done: {target.label}",
                                   "target done", {"label": target.label})
                return self._finish_target("done", after, finished)
            if target.kind == "exit" and through:
                self.world.mark_crossed(before, target.label)
                finished = Trigger("target done", f"target done: {target.label}",
                                   "target done", {"label": target.label})
                return self._finish_target("done", after, finished)
            return self._finish_target(
                "ended: left map", after,
                Trigger("ended by map change",
                        f"target ended by map change: {target.label}",
                        "ended by map change", {"label": target.label}))
        if (target_done(target, after, self.world)
                or target.kind == "tile"
                and (after["x"], after["y"]) == tuple(target.tile)):
            return self._finish_target(
                "done", after,
                Trigger("target done", f"target done: {target.label}",
                        "target done", {"label": target.label}))
        if target.calls >= target.expired_after:
            return self._finish_target(
                "expired", after,
                Trigger("expired", f"target expired: {target.label} "
                        f"after {target.calls} calls",
                        "expired", {"label": target.label}))
        return None

    def _subgoal_progress(self, newly: list[Subgoal]) -> list[dict]:
        return [{"type": "subgoal_done", "text": subgoal.text,
                 "check": subgoal.check} for subgoal in newly]

    def _detect_triggers(self, step: int, before: dict, after: dict,
                         progress: list[dict], newly: list,
                         call, result: str | None, auto: bool,
                         drift: bool = False,
                         target_trigger: Trigger | None = None) -> None:
        triggers: list[Trigger] = []
        map_changed = ((after["map_group"], after["map_num"])
                       != (before["map_group"], before["map_num"]))
        if map_changed:
            self._thread_event(f"entered {after['map_name']}")
        new_mons = ([mon["name"] for mon in after.get("party", [])][
            len(before.get("party", [])):])
        for name in new_mons:
            self._thread_event(f"got Pokemon {name}")
        for event in progress:
            if event["type"] == "new_item":
                self._thread_event(f"got item {event['item']}")
            elif event["type"] == "new_badge":
                self._thread_event("got a badge")
        if self.thread:
            self.thread[-1]["texts"] += sum(
                len(event.get("entries", [])) for event in progress
                if event["type"] == "new_journal")
        fainted_now = party_wiped(after)
        if fainted_now:
            self.party_fainted = True
        whiteout = whiteout_trigger(
            before, after, None if auto else call, self.party_fainted)
        if whiteout is not None:
            self.party_fainted = False
        elif map_changed:
            # The whiteout moment has passed; do not carry the flag forever.
            self.party_fainted = fainted_now
        if whiteout:
            triggers.append(whiteout)
            self.whiteouts += 1
            self.counters.whiteouts += 1

        if not auto and call is not None and call.name in MODEL_TOOLS:
            signature = action_signature(before)
            talk = None
            if call.name in ("talk_to", "interact") and call.args:
                label = str(call.args[0]) if call.name == "talk_to" else ""
                if label:
                    info = self.world.talk_info(before, label)
                    talk = (label, str(info.get("last", "")))
            decision = {"step": step, "signature": signature,
                        "target": target_key(call, before),
                        "result": result or "", "drift": drift,
                        "map_key": f"{before['map_group']},{before['map_num']}",
                        "x": before["x"], "y": before["y"],
                        "overworld": before["situation"] == "free",
                        "talk": talk}
            if (self.config.battle_stall and not self.config.own_plan
                    or not before["in_battle"]):
                self.decision_history.append(decision)
                self.decision_history = self.decision_history[-12:]
            self.loop_history.append({
                "step": step,
                "first_visit": self.world.first_visit.get(
                    (before["map_group"], before["map_num"])) == step,
                "map_key": decision["map_key"],
                "x": decision["x"], "y": decision["y"],
                "overworld": decision["overworld"],
                "talk": talk,
                "seen": sum(len(tiles) for tiles in self.world.seen.values()),
                "visited": len(self.world.visited),
                "flags": action_signature(before),
                "bag": str(sorted(
                    (slot["name"], slot["quantity"])
                    for slots in before.get("bag", {}).values()
                    for slot in slots if slot.get("quantity", 0) > 0)),
                "party": str([(mon["name"], mon["hp"], mon["level"])
                              for mon in before.get("party", [])]),
            })
            self.loop_history = self.loop_history[-LOOP_WINDOW * 2:]
            self.attempts.append(decision)
            self.attempts = self.attempts[-2:]
            stall = stall_trigger(self.decision_history, step)
            if stall:
                triggers.append(stall)
            loop = (loop_trigger(self.loop_history, step)
                    or round_trip_trigger(self.world, step))
            if loop:
                triggers.append(loop)
            if call.name == "target_blocked":
                triggers.append(Trigger(
                    "target_blocked", f"target blocked: {result}",
                    "target_blocked", {"reason": str(result)}))

        # New text read in a conversation asks the planner again once the
        # player can move: a plan made before a scene must not run through it
        # unexamined (v028: Oak's starter offer, then 12 tries at the exit).
        if any(event["type"] == "new_journal" for event in progress):
            self.new_text_pending = True
        if self.new_text_pending and after["situation"] == "free":
            self.new_text_pending = False
            triggers.append(Trigger("new text", "new text read", "new text"))

        progress_events_found = progress_triggers(progress, after)
        progress_seen = bool(newly or progress_events_found or whiteout)
        if progress_seen:
            self.targets_since_progress = 0
            self.stall_guard.on_progress()
            self.failed_plans.clear()
            if self.stall_steps and step - self.stall_steps[-1] <= 30:
                self.stall_recovered += 1
            self.stall_steps.clear()
        if map_changed:
            self.failed_plans.clear()

        for trigger in triggers:
            if trigger.kind == "stall":
                condition = trigger.detail.get("condition", "signature")
                self.stall_counts[condition] = (
                    self.stall_counts.get(condition, 0) + 1)
                self.stall_steps.append(step)
                self.decision_history = []
                self.attempts = []
                if self.stall_guard.on_stall():
                    self.stalled = True
                self.counters.stall_replans = self.stall_guard.stall_replans
        if target_trigger is not None:
            triggers.append(target_trigger)
            if not progress_seen:
                self.targets_since_progress += 1
        if (self.target is None and not triggers
                and not getattr(self, "no_target_fired", False)):
            triggers.append(Trigger("no target", "no target", "no target", {}))
            self.no_target_fired = True
        if triggers:
            self.pending_triggers = triggers
            self.pending_trigger_step = step

    def _refresh_plan(self, state: dict) -> list[Subgoal]:
        if self.plan is None:
            return []
        ctx = CheckContext(state, self.world, talked_to=self.talked_to,
                           battles_won=self.counters.battles_won,
                           maps_at_plan=self.plan.maps_at_plan)
        newly = self.plan.refresh(ctx)
        steps = self.plan.refresh_steps(ctx)
        if steps:
            self.counters.plan_steps_done += len(steps)
        return newly

    def _progress_line(self, state: dict) -> str:
        key = (state["map_group"], state["map_num"])
        first = self.world.first_visit.get(key, self.step)
        badges = sum(1 for flag in state["badges"] if flag)
        return (f"Progress: first visit {state['map_name']} (step {first}) · "
                f"maps visited {len(self.world.visited)} · "
                f"new tiles this step {self.new_tiles} · badges {badges}")

    def _target_view(self) -> dict | None:
        target = self.target
        if target is None:
            return None
        status = "not done yet"
        done = {"npc": "you talk to them", "sign": "you read it",
                "door": "you go through it", "exit": "you cross it",
                "region": "nothing unseen is left in that direction",
                "place": "you arrive there"}.get(target.kind, "")
        if target.state != "open":
            status = target.state
        elif target.kind == "door":
            status = "not entered yet"
        elif target.kind == "exit" and target.state == "open":
            status = "not crossed"
        elif target.kind == "region" and target.state == "open":
            status = "not reached"
        return {"label": target.label, "kind": target.kind,
                "tile": target.tile, "status": status, "done": done,
                "then": list(self.plan_queue)}

    def _loop_line(self) -> str:
        window = [item for item in self.loop_history
                  if item.get("overworld")][-LOOP_WINDOW:]
        if len(window) < 2:
            return ""
        tiles = {(item["map_key"], item["x"], item["y"]) for item in window}
        new = window[-1]["seen"] - window[0]["seen"]
        return f"Last {len(window)} calls: {len(tiles)} tiles, {new} new tiles"

    def _observation(self, state: dict) -> Observation:
        self.world.names_rendered = 0
        obs = Observation.from_state(
            state, self.world, self.journal, self.step,
            recent=list(self.history), failures=self.failures,
            plan_obj=None if self.target is not None else self.plan,
            progress=self._progress_line(state),
            target=self._target_view(),
            objective=(self.objective.text if self.objective is not None
                       else ""),
            notes=[f"[step {note['step']}, {note['map']}] {note['text']}"
                   for note in self.notes],
            thread=self._thread_lines(),
            objective_clue=(self.objective.clue_id
                            if self.objective is not None else ""),
            intent=self.target.intent if self.target is not None else "",
            history=self.target_history.lines(self.world),
            loop_line=self._loop_line(),
            show_status=self.config.show_status,
            field_items=self.config.field_items,
            show_move_types=self.config.show_move_types,
            game_primer=self.config.game_primer,
            show_catch_info=self.config.show_catch_info,
            travel_memory=self.config.travel_memory or self.config.travel,
            travel=self._travel_places(state))
        if self.config.own_plan:
            obs.own_plan = list(self.own_plan)
            obs.own_plan_written = self.own_plan_written
        obs.names_shown = (self.world.names_rendered
                           if self.config.npc_names else 0)
        if ((self.config.harness_walks or self.config.own_plan)
                and obs.situation == "free"):
            obs.tools = []
        if self.config.shop and state["map_name"] != NEW_GAME:
            obs.money = shop.read_money(self.emu)
        if obs.situation == "shop":
            obs.screen = shop.screen_line(self.emu)
        if obs.situation == "intro_menu":
            obs.screen = "Menu options: " + ", ".join(intro_menu(self.emu))
        elif obs.situation == "naming":
            keyboard = read_naming(self.emu)
            obs.screen = (f"Naming keyboard: {keyboard['title']} (up to "
                          f"{keyboard['max_chars']} letters)")
        return obs

    def _execute(self, call, situation: str) -> str:
        try:
            if call.name == "wait":
                frames = int(call.args[0])
                self.emu.step(frames)
                return f"ok: waited {frames} frames"
            if call.name == "hold_step":
                direction, frames = call.args[0], int(call.args[1])
                self.emu.hold(direction)
                try:
                    self.emu.step(frames)
                finally:
                    self.emu.release(direction)
                return f"ok: held {direction} for {frames} frames"
            if call.name == "press_a":
                self.emu.press("a")
                self.emu.step(90)
                return "ok: pressed A"
            if call.name in ("target_blocked", "step_blocked"):
                reason = str(call.args[0]) if call.args else "not stated"
                self.step_blocked_reason = reason
                self.counters.step_blocked += 1
                self.counters.target_blocked += 1
                return f"ok: target blocked recorded: {reason}"
            if call.name in ("walk_to", "walk_to_map", "go_to", "talk_to",
                             "explore", "interact", "face"):
                return getattr(self.nav, call.name)(*call.args)
            if call.name in ("buy", "sell", "leave_shop"):
                return getattr(shop, call.name)(self.emu, *call.args)
            if call.name in ("fight", "switch", "use_item", "run", "advance",
                             "choose", "close_menu", "pick", "type_name"):
                return getattr(self.tools, call.name)(*call.args)
            return f"error: unknown tool {call.name}"
        except Exception as exc:  # a tool bug must not lose the log
            return f"error: runner exception: {exc}"

    # -- log, manifest and events ----------------------------------------

    def _plan_hash(self) -> str:
        if self.plan is None:
            return ""
        return _digest(json.dumps(self.plan.to_dict(), sort_keys=True))

    def _record(self, step: int, frame: int, situation: str, auto: bool,
                call: str, result: str, latency: float, tokens_out: int,
                rendered, raw, progress: list[dict], planner_called: bool,
                idle_frames: int = 0, planner_idle_frames: int = 0,
                planner_trigger: str = "",
                planner_reasons: list[str] | None = None,
                planner_trigger_step: int | None = None,
                tokens_in: int = 0, observed_map: str = "",
                observed_position: list[int] | None = None,
                thinking_frames: int = 0,
                observed_target: dict | None = None,
                executed_map: str = "",
                executed_position: list[int] | None = None) -> None:
        if progress or self.new_tiles:
            self.last_progress_step = step
        plan_hash = self._plan_hash()
        prompt = rendered.text if rendered is not None else ""
        state = read_state(self.emu)
        checkpoints = observe_checkpoints(state, self.checkpoint_hit)
        row = {
            "step": step,
            "off_target": self.off_target,
            "harness": bool(self.config.policy_name != "scripted" and auto
                            and situation == "free"),
            "frame": frame,
            "situation": situation,
            "auto": auto,
            "policy": self.config.policy_name,
            "prompt_version": PROMPT_VERSION,
            "prompt_tokens": rendered.total_tokens if rendered is not None else 0,
            "tokens_in": tokens_in,
            "obs_hash": _digest(prompt) if prompt else "",
            "call": call,
            "result": result,
            "latency_ms": round(latency * 1000, 3),
            "tokens_out": tokens_out,
            "planner_called": planner_called,
            "plan_step": self.plan_step_taken,
            "planner_trigger": planner_trigger,
            "planner_reasons": planner_reasons or [],
            "planner_trigger_step": planner_trigger_step,
            "stalled": self.stalled,
            "planner_suppressed": self.planner_suppressed,
            "oracle_rule": getattr(self.policy, "last_rule", ""),
            "oracle_fields": list(getattr(self.policy, "last_fields", ())),
            "oracle_scripted": bool(getattr(self.policy, "last_scripted", False)),
            "oracle_no_cue": bool(getattr(self.policy, "last_no_cue", False)),
            "plan_hash": plan_hash,
            "map": state["map_name"],
            "position": [state["x"], state["y"]],
            "idle_frames": idle_frames,
            "observed_map": observed_map or state["map_name"],
            "observed_position": observed_position or [state["x"], state["y"]],
            "executed_map": executed_map or state["map_name"],
            "executed_position": executed_position or [state["x"], state["y"]],
            "thinking_frames": thinking_frames,
            "step_index": 0,
            "step_target": "",
            "step_blocked": self.step_blocked_reason,
            "target": (observed_target
                       or (self.target.to_dict()
                           if self.target is not None else None)),
            "checkpoints": checkpoints,
            "progress": progress,
        }
        self.plan_step_taken = ""
        self.step_blocked_reason = ""
        if self.config.store_prompts and prompt:
            row["prompt"] = prompt
        if rendered is not None and rendered.dropped:
            row["prompt_dropped"] = rendered.dropped
        if raw:
            row["raw"] = raw
        if planner_called and self.pending_planner is not None:
            row["planner_prompt"] = self.pending_planner["prompt"]
            row["planner_tokens"] = self.pending_planner["tokens"]
            if self.pending_planner["dropped"]:
                row["planner_prompt_dropped"] = self.pending_planner["dropped"]
            row["planner_tokens_in"] = self.pending_planner.get("tokens_in", 0)
            row["planner_tokens_out"] = self.pending_planner.get("tokens_out", 0)
            row["planner_latency_ms"] = self.pending_planner["latency_ms"]
            row["planner_raw"] = self.pending_planner["raw"]
            if self.config.own_plan:
                row["planner_turn"] = self.pending_planner["turn"]
            if self.pending_planner["thought"]:
                row["planner_thought"] = self.pending_planner["thought"]
            row["planner_rejected"] = self.pending_planner.get("rejected", "")
            row["planner_repaired"] = self.pending_planner.get("repaired", False)
            if self.pending_planner.get("first_rejected"):
                row["planner_first_raw"] = self.pending_planner["first_raw"]
                row["planner_first_rejected"] = (
                    self.pending_planner["first_rejected"])
            row["planner_idle_frames"] = planner_idle_frames
            row["planner_plan"] = self.pending_planner.get("target")
        self.recent_calls.append({"step": step, "call": call,
                                  "result": result, "auto": auto})
        self.recent_calls = self.recent_calls[-10:]
        self.rows.append(row)
        self.monitor.update(row)
        if self._log_file is not None:
            self._log_file.write(json.dumps(row) + "\n")
            self._log_file.flush()
        if self._events_file is not None:
            self._events_file.write(json.dumps(
                self._event(row, rendered, raw)) + "\n")
            self._events_file.flush()
        if self.live is not None:
            self.live.push_event(self._event(row, rendered, raw))
        self.pending_planner = None
        self.planner_suppressed = ""

    def _meta(self) -> dict:
        return {
            "model": self.config.model,
            "policy": self.config.policy_name,
            "adapter_hash": self.config.adapter_hash,
            "seed": self.config.seed,
            "prompt_version": PROMPT_VERSION,
            "refuse_done_targets": self.config.refuse_done_targets,
            "loop_check": {"window": LOOP_WINDOW, "tiles": LOOP_TILES,
                           "talk_repeat": TALK_REPEAT},
            "game_clock": self.config.game_clock,
            "fps": self.config.fps,
        }

    def _event(self, row: dict, rendered, raw) -> dict:
        state = read_state(self.emu)
        obs = self._observation(state)
        subgoals = []
        party = []
        for mon in state.get("party", []):
            party.append({
                "name": mon.get("name"),
                "nickname": mon.get("nickname"),
                "level": mon["level"],
                "hp": mon["hp"],
                "max_hp": mon["max_hp"],
                "status": mon.get("status"),
                "moves": [{"name": move["name"], "pp": move["pp"],
                           "max_pp": move["max_pp"]}
                          for move in mon.get("moves", [])],
            })
        battle = state.get("battle") or {}
        enemy = battle.get("enemy")
        latest = self.journal.entries[-1] if self.journal.entries else None
        counters = asdict(self.counters)
        counters["cost"] = (
            self.counters.tokens_in / 1_000_000
            * self.config.price_in_per_million
            + self.counters.tokens_out / 1_000_000
            * self.config.price_out_per_million)
        counters["avg_think_ms"] = (
            self.counters.latency_ms / self.counters.model_calls
            if self.counters.model_calls else 0)
        debug = {
            "map_group": state["map_group"],
            "map_num": state["map_num"],
            "frame": state["frame"] if "frame" in state else self.emu.frame_counter,
            "exact_party": [{"name": mon["name"], "hp": mon["hp"],
                             "max_hp": mon["max_hp"], "level": mon["level"]}
                            for mon in state.get("party", [])],
            "enemy": enemy,
            "flags": state.get("flags", {}),
            "badges": state.get("badges", []),
        }
        return {
            "step": row["step"], "frame": row["frame"],
            "situation": row["situation"], "auto": row["auto"],
            "map": row.get("map", state["map_name"]),
            "position": row.get("position", [state["x"], state["y"]]),
            "goal": self.plan.goal if self.plan else "",
            "strategy": "",
            "plan": [],
            "current_step": 0,
            "subgoals": subgoals,
            "target": (row.get("target")
                       or (self.target.to_dict()
                           if self.target is not None else None)),
            "intent": self.target.intent if self.target is not None else "",
            "target_history": self.target_history.to_dict(),
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
            "tools": list(obs.tools),
            "call": row["call"], "result": row["result"],
            "prompt": row.get("prompt", ""),
            "raw": raw or "",
            "journal": list(obs.journal),
            "latest_text": ({"map": latest.map, "text": latest.text,
                             "source": latest.source, "step": latest.step}
                            if latest is not None else None),
            "world_grid": obs.local_map,
            "seen_percent": round(self.world.percent(state), 1),
            "party": party,
            "progress": row["progress"],
            "counters": counters,
            "checkpoints": row.get("checkpoints")
                          or observe_checkpoints(state, self.checkpoint_hit),
            "recent": list(self.recent_calls[-10:]),
            "triggers": list(self.triggers[-6:]),
            "planner_called": row["planner_called"],
            "planner_trigger": row.get("planner_trigger", ""),
            "planner_reasons": row.get("planner_reasons", []),
            "planner_trigger_step": row.get("planner_trigger_step"),
            "stalled": row.get("stalled", False),
            "oracle_rule": row.get("oracle_rule", ""),
            "oracle_fields": row.get("oracle_fields", []),
            "oracle_scripted": row.get("oracle_scripted", False),
            "oracle_no_cue": row.get("oracle_no_cue", False),
            "replans": self.counters.replans,
            "stall_replans": self.counters.stall_replans,
            "whiteouts": self.counters.whiteouts,
            "idle_frames": row.get("idle_frames", 0),
            "debug": debug,
            "meta": self._meta(),
            "prompt_version": row["prompt_version"],
            "run_seconds": round(time.time() - getattr(self, "run_started",
                                                       time.time()), 1),
            "monitor": self.monitor.snapshot(
                run_seconds=time.time() - getattr(self, "run_started",
                                                  time.time()),
                gpu_rate_per_second=float(
                    os.environ.get("POKELLMON_GPU_RATE_PER_S", 0) or 0),
                batch=os.environ.get("POKELLMON_BATCH", "")),
        }

    def _manifest(self, final: bool = False) -> dict:
        data = {
            "policy": self.config.policy_name,
            "start_state": self.start_state,
            "start_state_sha256": self.start_state_sha,
            "start_ram_hash": self.start_ram_hash,
            "harness_commit": self.harness_commit,
            "prompt_version": PROMPT_VERSION,
            "refuse_done_targets": self.config.refuse_done_targets,
            "loop_check": {"window": LOOP_WINDOW, "tiles": LOOP_TILES,
                           "talk_repeat": TALK_REPEAT},
            "target_rules": {"expiry": TARGET_EXPIRY,
                             "expiry_place": TARGET_EXPIRY_PLACE,
                             "history": TARGET_HISTORY},
            "harness_walks": self.config.harness_walks,
            "target_fixes": self.config.target_fixes,
            "switches": {
                **{name: getattr(self.config, name) for name in (
                    "facts_not_verdicts", "show_status", "field_items",
                    "show_move_types", "game_primer", "loop_guard",
                    "battle_balls", "show_catch_info")},
                **({"npc_names": True} if self.config.npc_names else {}),
                **({"lift_on_party": True} if self.config.lift_on_party else {}),
                **({"travel_memory": True} if self.config.travel_memory else {}),
                **({"travel": True} if self.config.travel else {}),
                **({"own_plan": True} if self.config.own_plan else {}),
                **({"shop": True} if self.config.shop else {}),
                **({"talk_fixes": True} if self.config.talk_fixes else {})},
            "tools": {label: ([] if label == "free"
                              and self.config.harness_walks else list(names))
                      for label, names in TOOL_SETS.items()},
            "model": self.config.model,
            "adapter_hash": self.config.adapter_hash,
            "seed": self.config.seed,
            "sampling": self.config.sampling,
            "budget": {"max_model_calls": self.config.max_model_calls,
                       "max_tokens": self.config.max_tokens,
                       "max_steps": self.config.max_steps,
                       "max_seconds": self.config.max_seconds},
            "endpoint": self.config.endpoint,
            "initial_plan": (self.initial_plan.to_dict()
                             if self.initial_plan is not None else None),
            "resumed_from": self.resumed_from,
            "memory_sha256": self.memory_sha,
            "auto": self.config.auto,
            "live": self.live is not None,
            "game_clock": self.config.game_clock,
            "fps": self.config.fps,
            "fast_actions": self.config.fast_actions,
            "warp_settle": self.config.warp_settle,
            "real_time": self.config.real_time,
            "price_in_per_million": self.config.price_in_per_million,
            "price_out_per_million": self.config.price_out_per_million,
        }
        if final:
            data["summary"] = self.summary()
        return data

    def _write_manifest(self, final: bool = False) -> None:
        if self.manifest_path is None:
            return
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self._manifest(final), indent=2, sort_keys=True))

    def _open_outputs(self) -> None:
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("w")
        if self.events_path is not None:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            self._events_file = self.events_path.open("w")

    def _close_outputs(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._events_file is not None:
            self._events_file.close()
            self._events_file = None

    def summary(self) -> dict:
        state = read_state(self.emu)
        mon = state["party"][0] if state["party"] else None
        return {
            "steps": self.step,
            "model_calls": self.counters.model_calls,
            "model_calls_needed": self.model_calls_needed,
            "tokens_in": self.counters.tokens_in,
            "tokens_out": self.counters.tokens_out,
            "rendered_prompts": self.counters.rendered_prompts,
            "rendered_prompt_tokens": self.counters.rendered_prompt_tokens,
            "auto_steps": self.counters.auto_steps,
            "errors": self.counters.errors,
            "errors_model": self.counters.errors,
            "errors_drift": self.counters.interrupted,
            "battles_won": self.counters.battles_won,
            "replans": self.counters.replans,
            "stall_replans": self.counters.stall_replans,
            "whiteouts": self.counters.whiteouts,
            "interrupted": self.counters.interrupted,
            "drift_errors": self.counters.drift_errors,
            "plan_steps_done": 0,
            "step_blocked": self.counters.step_blocked,
            "harness_exec_calls": self.counters.harness_exec_calls,
            "harness_exec_errors": self.counters.harness_exec_errors,
            "off_target": self.counters.off_target,
            "stall_counts": dict(self.stall_counts),
            "stall_recovered": self.stall_recovered,
            "target_blocked": self.counters.target_blocked,
            "target_history": self.target_history.to_dict(),
            "objective": (self.objective.to_dict()
                          if self.objective is not None else None),
            "objective_history": list(self.objective_history),
            "first_reply_accepted": (
                round(self.planner_first_ok / self.planner_first_total, 3)
                if self.planner_first_total else None),
            "planner_first_ok": self.planner_first_ok,
            "planner_first_total": self.planner_first_total,
            "planner_calls": self.counters.replans + self.counters.planner_rejects,
            "planner_rejects": self.counters.planner_rejects,
            "stalled": self.stalled,
            "latency_ms": round(self.counters.latency_ms, 3),
            "avg_think_ms": round(
                self.counters.latency_ms / self.counters.model_calls, 3)
                if self.counters.model_calls else 0,
            "cost": round(
                self.counters.tokens_in / 1_000_000
                * self.config.price_in_per_million
                + self.counters.tokens_out / 1_000_000
                * self.config.price_out_per_million, 6),
            "checkpoints": observe_checkpoints(state, self.checkpoint_hit),
            "run_seconds": round(time.time() - getattr(self, "run_started",
                                                       time.time()), 1),
            "stop_reason": self.stop_reason,
            "final_ram_hash": self.emu.ram_hash(),
            "final_map": state["map_name"],
            "final_position": [state["x"], state["y"]],
            "final_level": mon["level"] if mon else None,
            "final_hp": mon["hp"] if mon else None,
            "plan_hash": self._plan_hash(),
            "log": str(self.log_path) if self.log_path else None,
            "manifest": str(self.manifest_path) if self.manifest_path else None,
        }
