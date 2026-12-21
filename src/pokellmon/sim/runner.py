"""The real harness ``Runner`` driven by a ``SimGame`` instead of mGBA.

Seam (docs/design/sim-interface-inventory.md section 2, option A): no harness
module is edited. Importing this module points the ``read_state`` names of
``runner``, ``navigation`` and ``tools`` at one function that reads a
``SimEmu``'s game and calls the real ``state.read_state`` for anything else,
so a real run in the same process is unchanged. ``SimEmu`` passes button taps
to the game; ``SimNav`` replaces only the Navigator methods that hold the
d-pad or scan WRAM. Every planner and executor prompt, every validation, the
repair retry and every result string is the harness's own code.

Two ways to drive it:

- ``carry_out(label)``: the outcome tables' scripted executor
  (``ScriptedExecutor``, a port of ``spike/outcome_table.py`` ``ForcedLabel``)
  forces one label and runs to its end, synchronously.
- model turns: ``planner_prompt()`` / ``apply_reply(raw)`` and
  ``executor_prompt()`` / ``apply_executor_reply(raw)``. The Runner loop runs
  on a worker thread; a model call blocks until its reply is given.

``play_world(world)`` plays a generated world end to end: ``WorldPlanner``
names the best label by the quest's exact scores at every planner call and
the scripted executor carries it out, battles included (the harness's own
battle tools, through ``SimEmu``).
"""

from __future__ import annotations

import hashlib
import os
import queue
import threading
from pathlib import Path

from .. import navigation as _navigation
from .. import runner as _runner
from .. import state as _state
from .. import tools as _tools
from ..checkpoints import observe_checkpoints
from ..llm import LLMPolicy
from ..navigation import DIRS, INTERRUPTS, Navigator
from ..oracle import rule_battle
from ..output import ToolCall, resolve_target, validate_planner_reply
from ..runner import Runner, RunConfig, npc_names_enabled
from ..state import NEW_GAME
from .battle import Refused
from .game import FACING_CODES, SimEpisodeEnd, SimGame, SimUnsupported
from .quest import BADGE

SIM_STATE_MAGIC = b"pokellmon-sim-state-v1\n"
# One tile of walking takes 16 frames (pret field_player_avatar.c, walk speed
# 1 px per frame); a held direction covers this many tiles in a hold.
TILE_FRAMES = 16
# outcome_table.py constants the scripted executor shares.
ROLLOUT_STEPS = 60
TALKED_KINDS = ("npc", "sign")
MENU_TOOLS = ("close_menu",)
NICKNAME = "MON"
# The result Runner._execute gives a tool that raised an Exception: a bug,
# never a game result.
RUNNER_EXCEPTION = "error: runner exception"
# play_world's default cap on runner steps.
PLAY_STEPS = 1500
STUCK = "no label scores above staying put"
# A target-serving call that comes back with the same error this many times
# is reported blocked instead of tried again. Two: one refusal can follow a
# partial walk that revealed a window (the next try may see a route), while
# the same refusal twice means the known tiles did not change; the harness's
# own related-failure rule also uses two (runner.py:1410).
NAV_RETRY_LIMIT = 2

_real_read_state = _state.read_state


def read_state(emu) -> dict:
    """``state.read_state`` for mGBA; the game's own state for a ``SimEmu``."""
    game = getattr(emu, "sim_game", None)
    if game is not None:
        return game.state()
    return _real_read_state(emu)


for _module in (_runner, _navigation, _tools):
    _module.read_state = read_state


BATTLE_TYPE_IS_MASTER = 1 << 2  # include/constants/battle.h


class SimEmu:
    """What the Runner, Navigator and Tools use of ``Emu``."""

    def __init__(self, game: SimGame, source: str | Path | None = None) -> None:
        self.sim_game = game
        # The mGBA state a FireRed fixture game was built from, if any.
        self.source = Path(source) if source else None
        self.frame_counter = 0
        self.frame_hook = None
        self.states_dir = Path(".")

    def step(self, frames: int = 1) -> None:
        self.frame_counter += frames
        self.sim_game.advance(frames)

    def press(self, keys, frames: int = 2) -> None:
        self.sim_game.press(keys, frames)
        self.step(frames)

    def _unsupported(self, *args, **kwargs):
        raise SimUnsupported("an emulator-only path was reached")

    def read_u32(self, address: int) -> int:
        """Only gBattleTypeFlags during a battle (Tools.run's trainer test),
        as read on mGBA: BATTLE_TYPE_IS_MASTER (1 << 2) in every local single
        battle (0x4 in 17 wild battle states), plus BATTLE_TYPE_TRAINER
        (1 << 3) in a trainer battle (0xC before Brock). Worlds have no first
        battle (the rival's 0x1C). Any other word, or this one outside a
        battle, is not modelled."""
        battle = self.sim_game.battle
        if address != _state.BATTLE_TYPE_FLAGS or battle is None:
            raise SimUnsupported(f"read_u32({address:#x}) is not modelled")
        return (BATTLE_TYPE_IS_MASTER
                | (_tools.BATTLE_TYPE_TRAINER if battle.trainer else 0))

    hold = release = read_u8 = read_u16 = read_bytes = \
        region = write_u8 = write_u16 = enable_audio = png_bytes = \
        _unsupported

    def ram_hash(self) -> str:
        """The harness calls this at the start and in its end-of-run
        summary (``final_ram_hash``). A live battle cannot be snapshotted
        (its turn is a generator), so this raises ``SnapshotInBattle``,
        which ``play_world`` tells apart from a mechanic refusal."""
        if self.sim_game.battle is not None:
            raise SnapshotInBattle("a snapshot during a battle is not ported")
        return hashlib.sha256(self.sim_game.snapshot()).hexdigest()

    def save_state_to(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_bytes(SIM_STATE_MAGIC + self.sim_game.snapshot())
        return path

    def load_state_from(self, path: str | Path) -> None:
        path = Path(path)
        data = path.read_bytes()
        if data.startswith(SIM_STATE_MAGIC):
            self.sim_game.restore(data[len(SIM_STATE_MAGIC):])
            return
        if self.source is None or path.resolve() != self.source.resolve():
            raise SimUnsupported(f"{path} is not a simulator state")
        # A FireRed fixture: the game was built from this mGBA state.


class SimNav(Navigator):
    """The real Navigator; the d-pad and WRAM reads go to the game."""

    @property
    def game(self) -> SimGame:
        return self.emu.sim_game

    def _step(self, direction: str) -> str:
        # Navigator._step, model branch (hand_over): the d-pad is held for 16
        # frames and released for 20, which the game takes as one step.
        if not self.hand_over:
            raise SimUnsupported("scripted routes press through text")
        before = self._state()
        if self._interrupt(before):
            interrupt = self._lasting_interrupt(before)
            if interrupt:
                return interrupt
            before = self._state()
        before_map = (before["map_group"], before["map_num"])
        before_pos = (before["x"], before["y"])
        self.game.walk(direction)
        self.emu.step(36)
        after = self._state()
        if (after["map_group"], after["map_num"]) != before_map:
            return "map"
        interrupt = self._lasting_interrupt(after)
        if interrupt:
            return interrupt
        after = self._state()
        if (after["map_group"], after["map_num"]) != before_map:
            return "map"
        if (after["x"], after["y"]) == before_pos:
            return "blocked"
        return "ok"

    def _hold_until_warp(self, direction: str, target: tuple[int, int],
                         source: tuple[int, int], frames: int = 150) -> str:
        # Navigator._hold_until_warp: hold until the map changes; a text box
        # that stays stops the hold.
        self.game.hold(direction, frames // TILE_FRAMES)
        self.emu.step(frames)
        state = self._state()
        current = (state["map_group"], state["map_num"])
        if current == target:
            return "ok"
        if current != source:
            return "other"
        if self.hand_over and self._interrupt(state):
            interrupted = self._interrupted()
            return interrupted if self._interrupt(self._state()) else "no"
        return "no"

    def _player_facing(self, state: dict) -> int | None:
        return FACING_CODES[self.game.facing]


def sim_config(max_steps: int | None = 0) -> RunConfig:
    """outcome_table.replay_config: the model's clock pauses while it thinks.

    ``POKELLMON_TARGET_FIXES=1`` turns on ``RunConfig.target_fixes`` (off by
    default, so recorded runs and datasets replay unchanged); an env switch
    so the eval scripts' worker processes inherit it. The other harness
    switches have the same env names as the prompt-affecting spike scripts
    (``POKELLMON_FACTS_NOT_VERDICTS``, ``POKELLMON_SHOW_STATUS``,
    ``POKELLMON_SHOW_MOVE_TYPES``, ``POKELLMON_FIELD_ITEMS``,
    ``POKELLMON_NPC_NAMES``), all off by default."""
    return RunConfig(policy_name="llm", max_steps=max_steps,
                     max_model_calls=10_000, max_tokens=10**9,
                     max_seconds=10**6, store_prompts=False,
                     game_clock="pause", fps=60,
                     target_fixes=os.environ.get(
                         "POKELLMON_TARGET_FIXES") == "1",
                     facts_not_verdicts=os.environ.get(
                         "POKELLMON_FACTS_NOT_VERDICTS") == "1",
                     show_status=os.environ.get(
                         "POKELLMON_SHOW_STATUS") == "1",
                     show_move_types=os.environ.get(
                         "POKELLMON_SHOW_MOVE_TYPES") == "1",
                     field_items=os.environ.get(
                         "POKELLMON_FIELD_ITEMS") == "1",
                     battle_balls=os.environ.get(
                         "POKELLMON_BATTLE_BALLS") == "1",
                     show_catch_info=os.environ.get(
                         "POKELLMON_SHOW_CATCH_INFO") == "1",
                     npc_names=npc_names_enabled())


class ScriptedExecutor(LLMPolicy):
    """Names one label at the first planner call, then carries it out.

    A port of ``spike/outcome_table.py`` ``ForcedLabel`` (the outcome tables'
    executor); ``spike/sim_runner_check.py`` checks the two agree on every
    recorded rollout. Keep them in sync."""

    def __init__(self, label: str, answer: str = "yes",
                 battle_player=None) -> None:
        super().__init__("forced", "", "forced")
        self.label = label
        self.answer = answer
        self.battle_player = battle_player or rule_battle
        self.runner: Runner | None = None
        self.forced = False
        self.refused = ""
        self.unresolved = ""

    def plan(self, obs):
        if self.forced:
            return None
        self.forced = True
        context = dict(getattr(self, "objective_context", {}) or {})
        points = list(getattr(obs, "point_items", None) or [])
        named = set(getattr(obs, "named", None) or [])
        _, refusal = validate_planner_reply(
            f'set_target("{self.label}")', points=points, named=named,
            failed=getattr(self, "failed_targets", set()),
            done=getattr(self, "done_labels", {}),
            exhausted=getattr(self, "exhausted_targets", {}), **context)
        self.refused = refusal or ""
        spec, error = resolve_target(self.label, points=points, named=named,
                                     current_map=context.get("current_map", ""))
        if error is not None:
            self.unresolved = error
            raise StopIteration
        spec["intent"] = ""
        return {"note": None, "objective": None, "objective_error": "",
                "target": spec, "queued": [], "said": ""}

    def _repeated_navigation_error(self, call: ToolCall) -> str:
        """The error text when ``call`` failed the same way NAV_RETRY_LIMIT
        times among the recent tool results, else "".

        Only the result text the executor was shown is read (the runner's
        recent calls), never map data. With seen-only navigation on, a
        refusal that repeats is final until new tiles are seen: reporting it
        as blocked is what a live model executor does, so the planner is
        re-asked with the target_blocked trigger instead of retrying to
        expiry. With enforce_seen off the old routes are kept unchanged.
        """
        runner = self.runner
        nav = getattr(runner, "nav", None) if runner is not None else None
        if runner is None or not getattr(nav, "enforce_seen", False):
            return ""
        wanted = call.render()
        # With target_fixes on, only calls made for the current target count:
        # labels are numbered per map, so the town's go_to("D2") errors are
        # not the house's D2 (eval_episodes_v4 subq 900000 step 50).
        target = runner.target
        since = (target.set_step if runner.config.target_fixes
                 and target is not None else -1)
        results = [str(item.get("result") or "")
                   for item in getattr(runner, "recent_calls", [])
                   if not item.get("auto") and item.get("call") == wanted
                   and item.get("step", 0) >= since]
        if len(results) < NAV_RETRY_LIMIT:
            return ""
        last = results[-NAV_RETRY_LIMIT:]
        if not last[-1].startswith("error:") or len(set(last)) != 1:
            return ""
        return last[-1]

    def act(self, obs) -> ToolCall:
        situation = obs.situation
        if situation == "free":
            target = self.runner.target if self.runner else None
            if (target is None or target.label != self.label
                    or target.state != "open"):
                raise StopIteration
            tool = "talk_to" if target.kind in TALKED_KINDS else "go_to"
            call = ToolCall(tool, [self.label])
            error = self._repeated_navigation_error(call)
            if error:
                return ToolCall("target_blocked",
                                [error.removeprefix("error: ")[:80]])
            return call
        if situation == "choice":
            shown = read_state(self.runner.emu).get("text") or ""
            nickname = "nickname" in shown.lower()
            return ToolCall("choose", ["no" if nickname else self.answer])
        if situation == "naming":
            return ToolCall("type_name", [NICKNAME])
        if situation in ("battle_menu", "battle_moves"):
            return self.battle_player(self, obs) or ToolCall("fight", [1])
        if situation == "party_menu" and self.runner is not None:
            game = getattr(self.runner.emu, "sim_game", None)
            screen = getattr(game, "screen", None) if game is not None else None
            if screen is not None and screen.action == "send_out":
                # A faint forces a send-out: choose the first able mon after
                # the active one (the screen lists the active mon first).
                state = read_state(self.runner.emu)
                for slot, mon in enumerate(state["party"], 1):
                    if slot > 1 and mon["hp"] > 0:
                        return ToolCall("switch", [slot])
        for tool in MENU_TOOLS:
            if tool in obs.tools:
                return ToolCall(tool, [])
        if "advance" in obs.tools:
            return ToolCall("advance", [])
        raise StopIteration


_CLOSE = object()


class BridgePolicy(LLMPolicy):
    """LLMPolicy whose model is the caller: each chat request waits for a
    reply given through ``SimRunner``. Validation and the planner's repair
    retry are LLMPolicy's own."""

    def __init__(self) -> None:
        super().__init__("sim://bridge", "", "sim")
        self.requests: queue.Queue = queue.Queue()
        self.replies: queue.Queue = queue.Queue()
        self.kind = ""
        self.runner: Runner | None = None  # set by SimRunner

    def plan(self, obs):
        self.kind = "planner"
        return super().plan(obs)

    def act(self, obs) -> ToolCall:
        self.kind = "executor"
        return super().act(obs)

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        # An episode that ended in the last tool call (whiteout, badge) ends
        # before the model is asked again, even if that call pressed nothing.
        if self.runner is not None:
            self.runner.emu.sim_game.end_episode_if_due()
        self.requests_made += 1
        self.requests.put({"kind": self.kind, "prompt": prompt,
                           "trigger": self.planner_trigger})
        reply = self.replies.get()
        if reply is _CLOSE:
            raise SystemExit("simulator runner closed")
        self.last_usage = {}
        self.last_tokens_in = self.last_tokens_out = 0
        return reply


class SimRunner:
    """The harness Runner on a ``SimGame``."""

    def __init__(self, game: SimGame, policy: LLMPolicy | None = None,
                 config: RunConfig | None = None,
                 source: str | Path | None = None) -> None:
        self.game = game
        self.emu = SimEmu(game, source)
        self.policy = policy or BridgePolicy()
        self.harness = Runner(self.emu, self.policy,
                              config or sim_config(None))
        self.game.field_items = self.harness.config.field_items
        self.harness.nav = SimNav(self.emu, self.harness.world,
                                  enforce_seen=self.policy.is_model,
                                  hand_over=self.policy.is_model)
        self.harness.nav.report_no_route = self.harness.config.target_fixes
        if hasattr(self.policy, "runner"):
            self.policy.runner = self.harness
        self._thread: threading.Thread | None = None
        self._turn: dict | None = None
        self._rows_taken = 0
        self.done = False

    # -- setup -------------------------------------------------------------

    def start(self) -> None:
        """Runner.load_start without a state file: fresh harness memory."""
        harness = self.harness
        harness._reset_memory()
        state = self.game.state()
        if state["map_name"] != NEW_GAME:
            harness.world.update(state)
        harness.checkpoint_hit = set()
        observe_checkpoints(state, harness.checkpoint_hit)
        harness.ready = True

    def load_memory(self, stem: str | Path) -> dict:
        return self.harness.load_memory(stem)

    def save_memory(self, stem: str | Path) -> dict:
        return self.harness.save_memory(stem)

    # -- scripted executor ---------------------------------------------------

    def carry_out(self, label: str, max_steps: int = ROLLOUT_STEPS,
                  answer: str = "yes") -> list[dict]:
        """outcome_table.rollout_one on the simulator: force ``label``, run
        until the scripted executor stops; return the progress events."""
        policy = ScriptedExecutor(label, answer)
        policy.runner = self.harness
        self.policy = self.harness.policy = policy
        rows = len(self.harness.rows)
        self.harness.config.max_steps = self.harness.step + max_steps
        self.harness.run()
        return [event for row in self.harness.rows[rows:]
                for event in row.get("progress", [])
                if event.get("type") != "hp_change"]

    # -- model turns ---------------------------------------------------------

    def _run(self) -> None:
        try:
            self.harness.run()
            self.policy.requests.put({"kind": "done",
                                      "stop": self.harness.stop_reason})
        except SystemExit:
            pass
        except BaseException as exc:  # handed to the caller's thread
            self.policy.requests.put({"kind": "error", "error": exc})

    def _next_turn(self) -> dict:
        if self._turn is None:
            if self._thread is None:
                if not isinstance(self.policy, BridgePolicy):
                    raise SimUnsupported("model turns need a BridgePolicy")
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            self._turn = self.policy.requests.get()
            if self._turn["kind"] == "error":
                raise self._turn["error"]
            if self._turn["kind"] == "done":
                self.done = True
        return self._turn

    def _reply(self, raw: str) -> None:
        self._turn = None
        self.policy.replies.put(raw)

    def _expect(self, kind: str) -> dict:
        turn = self._next_turn()
        if turn["kind"] != kind:
            raise SimUnsupported(f"the runner waits for a {turn['kind']} "
                                 f"turn, not {kind}")
        return turn

    def next_turn(self) -> dict:
        """The turn the runner waits for: kind ``planner``, ``executor`` or
        ``done``, with its prompt and planner trigger."""
        return self._next_turn()

    def planner_prompt(self) -> tuple[str, str]:
        turn = self._expect("planner")
        return turn["prompt"], turn["trigger"]

    def executor_prompt(self) -> str:
        return self._expect("executor")["prompt"]

    def _events_since(self) -> list[dict]:
        rows = self.harness.rows[self._rows_taken:]
        self._rows_taken = len(self.harness.rows)
        return [event for row in rows for event in row.get("progress", [])
                if event.get("type") != "hp_change"]

    def apply_reply(self, raw: str) -> dict:
        """Give the planner's reply; the runner validates it as it does a
        model's (a rejected first reply gets the repair prompt as the next
        planner turn) and runs until the next model turn."""
        self._expect("planner")
        self._reply(raw)
        turn = self._next_turn()
        policy = self.policy
        repair = turn["kind"] == "planner" and "== REJECTED ==" in turn["prompt"]
        refused = policy.first_rejected if repair else policy.rejected
        return {"valid": not refused, "refused": refused or "",
                "events": self._events_since(), "done": self.done}

    def apply_executor_reply(self, raw: str) -> dict:
        self._expect("executor")
        self._reply(raw)
        self._next_turn()
        return {"valid": not self.policy.rejected,
                "refused": self.policy.rejected or "",
                "events": self._events_since(), "done": self.done}

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self.policy.replies.put(_CLOSE)
            self._thread.join(timeout=5)


class WorldPlanner(ScriptedExecutor):
    """The scripted executor with a planner for a generated world: at every
    planner call it names the label with the best exact score
    (``Quest.score_labels_at`` on the planner's own points and the game's
    quest flags; ties go to the first label in sort order), then carries it
    out as the outcome tables do. Ends the episode once the badge is earned
    or the player whites out (``SimGame.end_episode_if_due``), and stops when
    no label on screen scores above staying put (the next step is a person or
    place out of view and no unseen area is listed: ``STUCK``)."""

    def __init__(self, game: SimGame) -> None:
        super().__init__("")
        self.game = game
        self.signs_tried: dict = {}  # oracle_label's tried, per map

    def plan(self, obs):
        game = self.game
        game.end_episode_if_due()
        points = list(getattr(obs, "point_items", None) or [])
        scores = game.world.quest.score_labels_at(
            game.key, game.x, game.y, game.quest_flags, points)
        quest = game.world.quest
        stay = -(1.0 + quest.distance(quest.node(
            game.key, (game.x, game.y), game.quest_flags)))
        # A label the harness reported blocked (target_blocked) is not named
        # again in this map visit: the same veto a model's prompt shows. The
        # oracle that ignored it kept re-targeting one unreachable door to
        # the decision cap.
        blocked = set(getattr(self, "failed_targets", set()) or ())
        runner = getattr(self, "runner", None)
        label = oracle_label(points, scores, stay, blocked,
                             bool(runner and runner.config.target_fixes),
                             lambda: hidden_goals(game, points),
                             self.signs_tried.setdefault(game.key, set()))
        if not label:
            self.unresolved = STUCK
            raise StopIteration
        self.label = label
        self.forced = False
        return super().plan(obs)


def hidden_goals(game: SimGame, points: list[dict]) -> list[tuple[int, int]]:
    """Tiles of the doors and people on this map that are a best next step
    for the quest but not on the checklist (a person out of view)."""
    quest = game.world.quest
    here = quest.node(game.key, (game.x, game.y), game.quest_flags)
    base = quest.distance(here)
    listed = {tuple(item["tile"]) for item in points
              if item["kind"] in ("door", "npc") and item.get("tile")}
    return sorted(entity[1] for entity, after in quest.actions(here)
                  if entity[0] in ("door", "npc") and entity[1] not in listed
                  and quest.distance(after) + 1 == base)


def oracle_label(points: list[dict], scores: dict, stay: float,
                 blocked: set, fixes: bool, goals=lambda: [],
                 tried: set | None = None) -> str:
    """The quest oracle's choice (WorldPlanner and the E3 oracle arm): the
    label with the best exact score above staying put, ties by label, never
    one blocked in this map visit; "" = stop (STUCK).

    With ``fixes`` (RunConfig.target_fixes): when nothing allowed beats
    staying put but a blocked label would (most often a door or person with
    no route over seen tiles yet), the unexplored area nearest to it; seeing
    new ground lifts that kind of block (Runner._visit_failures). When the
    next step is a person out of view (``goals()``: their tiles) and no
    unexplored area is listed, the sign nearest to them, so the walk brings
    them on screen; a door or exit would leave the map (seed 9002: in and
    out of a Pokemon Center to the step cap). ``tried`` holds the signs
    already used that way on this map, never picked again: the person may
    still be out of view after reading one.

    The scores come from the quest, which knows the whole world: this is the
    reference arm's choice, never a model prompt's content."""
    allowed = {label: score for label, score in scores.items()
               if label not in blocked}
    best = max(allowed.values(), default=stay)
    if best > stay:
        return min(label for label, score in allowed.items() if score == best)
    if not fixes:
        return ""
    wanted = sorted((score, label) for label, score in scores.items()
                    if label in blocked and score > stay)
    tiles = {item["label"]: tuple(item["tile"]) for item in points
             if item.get("tile")}
    kinds = {item["label"]: item["kind"] for item in points}

    def nearest(goal_tiles, wanted_kinds):
        options = [(min(abs(tile[0] - gx) + abs(tile[1] - gy)
                        for gx, gy in goal_tiles),
                    wanted_kinds.index(kinds[label]), label)
                   for label, tile in tiles.items()
                   if label in allowed and kinds.get(label) in wanted_kinds]
        return min(options)[2] if options else ""

    if wanted and wanted[-1][1] in tiles:
        label = nearest([tiles[wanted[-1][1]]], ["region"])
        if label:
            return label
    goal_tiles = goals()
    if not goal_tiles:
        return ""
    label = nearest(goal_tiles, ["region"])
    if label:
        return label
    if tried is not None:
        allowed = {label: score for label, score in allowed.items()
                   if label not in tried}
    label = nearest(goal_tiles, ["sign"])
    if label and tried is not None:
        tried.add(label)
    return label


class SnapshotInBattle(SimUnsupported):
    """``SimEmu.ram_hash`` during a battle: harness bookkeeping (the
    run's ``final_ram_hash``), not a game mechanic."""


def battle_player_name(player) -> str:
    """The setting's name, recorded in every output that played a battle."""
    return (getattr(player, "battle_name", None)
            or getattr(player, "__name__", None) or repr(player))


def play_world(world, max_steps: int = PLAY_STEPS,
               battle_player=None) -> dict:
    """Play a generated world with ``WorldPlanner`` until the badge, the
    step cap, a whiteout or a refusal. Refusals are caught by name
    (``SimUnsupported``, ``battle.Refused``), as is ``SimEpisodeEnd``;
    anything else propagates. A run that stops mid-battle keeps its real
    stop cause; the summary's refused ``final_ram_hash`` is recorded as
    ``snapshot_in_battle``. Returns the stop cause, runner steps, battles,
    rows and the results that are "error: runner exception" (a bug)."""
    from .rng import Rng
    from .worldgen import register, unregister
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        policy = WorldPlanner(game)
        if battle_player is not None:
            policy.battle_player = battle_player
        sim = SimRunner(game, policy=policy, config=sim_config(max_steps))
        sim.start()
        snapshot_in_battle = False
        try:
            try:
                sim.harness.run()
            except SnapshotInBattle:  # raised by the summary, after the stop
                snapshot_in_battle = True
            if game.episode_end is not None:  # ended before the next input
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif sim.harness.stop_reason == "max steps":
                stop = "step cap"
            elif policy.unresolved == STUCK:
                stop = f"stuck: {STUCK}"
            else:
                stop = f"stopped: {sim.harness.stop_reason}" + (
                    f" ({policy.unresolved})" if policy.unresolved else "")
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        rows = sim.harness.rows
        return {"stop": stop, "snapshot_in_battle": snapshot_in_battle,
                "battle_player": battle_player_name(policy.battle_player),
                "steps": sim.harness.step,
                "battles": game.battles,
                # gBattleOutcome: the last battle's result (1 won, 2 lost,
                # 4 ran), kept after it; a world stopped by the badge or a
                # whiteout ended in one.
                "battle_outcome": game.battle_outcome,
                "final_situation": ("party_menu" if game.battle is not None
                                    and game.battle_ui == "party" else ""),
                # A whiteout that came from the field poison script: it is
                # applied during an ordinary tool call (the next input ends
                # the episode), so the last row is that call.
                "field_whiteout": (game.episode_end == "whiteout"
                                   and game.whiteout_applied),
                "flags": sorted(game.quest_flags), "rows": rows,
                "runner_exceptions": [row["result"] for row in rows
                                      if str(row.get("result", "")).startswith(
                                          RUNNER_EXCEPTION)]}
    finally:
        unregister(world)


__all__ = ["SimRunner", "SimEmu", "SimNav", "ScriptedExecutor",
           "BridgePolicy", "WorldPlanner", "SimUnsupported", "SimEpisodeEnd",
           "SnapshotInBattle", "battle_player_name",
           "read_state", "sim_config", "play_world", "DIRS", "INTERRUPTS"]
