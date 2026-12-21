#!/usr/bin/env python3
"""New planner SFT rows with decode-v2 lines from synthetic worlds (step 4b).

Plays generated worlds (quest chains on) the way ``gen_sft_planner.py`` does:
the planner is the model, the outcome tables' ScriptedExecutor carries each
target out, even seeds have no battle gates and odd seeds have them.  At every
planner decision the generator's own truth gives the decode-v2 line:

    decode: goal=...; need=...; step=<verb> <object>; from=C<n>; closes=-

* an *active* decision has a quest obligation visible in the prompt's CLUES
  (or a nurse's standing offer while the party is hurt).  The obligation is
  read from the world state (which role/person the clue came from, quest flags,
  bag, party), and the step object is the next quest-optimal CHECKLIST label
  (``sim.runner.oracle_label`` on the exact ``Quest.score_labels_at`` values).
* a *none* decision has nothing asking for anything (the start, flavour,
  exploration, or a request already satisfied); its line is
  ``decode: goal=-; need=-; step=none -; from=-; closes=-``.
* held-out inventory kinds (docs/decode-v2.md) are never selected.

SubQ (free route only: ``subq_client.SubqClient`` with ``SUBQ_BACKEND``
unset/opencode, never the paid route) gets the full planner prompt with the
true decode line prefilled as the first line of the reply.  The row is kept
only when SubQ's first reply passes the repo's existing planner reply checks
(``LLMPolicy.plan`` / ``validate_planner_reply`` and
``sft_mix_check.planner_grammar``), the stored prompt re-renders from the
saved pre-state, and for an active decode SubQ's first target equals the step
object or is a valid step toward the need (its exact quest score strictly
improves on staying put).  Provider errors are retried; nothing is scored or
kept when the prompt/reply checks fail.

Seed range: 7000-7199 by default (fresh: earlier planner sets used 1000-2103
and 2000-6159); eval seeds 900000-900099 and 910000-910499 are refused.

Commands:
    play SEEDS [--workers 4] [--target 60] [--batch 4] [--max-decisions 60]
        play worlds in batches until the kind-balanced selected set reaches
        --target kept rows (resumable: finished worlds are skipped; the SubQ
        cache under states/sft/subq_cache makes a re-run of an interrupted
        prompt free).
    report [--target 60]
        rebuild rows.jsonl, train.jsonl, meta.jsonl, dropped.jsonl and
        report.{json,txt} from the worlds already on disk; no model calls.

Outputs (git-ignored): states/sft/planner_decode_new_v6/worlds/<seed>.jsonl
(one decision line per planner call, then a world summary line), logs/,
rows.jsonl (selected kept rows), train.jsonl + meta.jsonl, dropped.jsonl,
report.json, report.txt, run_log.jsonl.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(HERE), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from eval_decisions import first_label, location  # noqa: E402
from provider_retry import ProviderFailed, retry  # noqa: E402
from sft_data_check import Scanner, contamination  # noqa: E402
from sft_gates import gates as prompt_gates, require_fixes  # noqa: E402
from sft_mix_check import planner_grammar  # noqa: E402
from sim_key import quest_progress, stem_prompt  # noqa: E402
from subq_client import BACKEND as SUBQ_BACKEND, SubqClient  # noqa: E402

from pokellmon import decode_v2 as dv  # noqa: E402
from pokellmon.data import ITEMS  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (ScriptedExecutor, SimRunner,  # noqa: E402
                                  SnapshotInBattle, battle_player_name,
                                  hidden_goals, oracle_label, sim_config)
from pokellmon.sim.worldgen import (EVAL_SEEDS, generate_world,  # noqa: E402
                                    register, training_seeds, unregister)

OUT = ROOT / "states/sft/planner_decode_new_v6"
WORLDS = OUT / "worlds"
LOGS = OUT / "logs"
DEFAULT_SEEDS = "7000-7199"
DEFAULT_TARGET = 60
DEFAULT_MAX_DECISIONS = 60
MAX_STEPS = 1500
NO_TARGET_STEPS = 3
REPAIR_MARK = "\n\n== REJECTED ==\n"
PER_WORLD_CAP = 24  # scale at 600 rows: 4% per world (pilot used 8)
NONE_SHARE = 0.20
KIND_CAP_SHARE = 0.20
PREFERRED_KINDS = (1, 4, 5, 17, 6, 7, 16)

NONE_DECODE = "decode: goal=-; need=-; step=none -; from=-; closes=-"

# Prompt switches used by the v5 planner data / all evals.  Every row is
# played, rendered and cached at these settings; each row records them under
# ``switches`` (same way gen_sft_planner's play-heal / v4_sw rows do).
DATA_SWITCHES = {
    "target_fixes": True,
    "facts_not_verdicts": True,
    "show_status": True,
    "show_move_types": True,
    "field_items": True,
}
SWITCH_ENV = {name: "POKELLMON_" + name.upper() for name in DATA_SWITCHES}

# Held-out inventory categories (docs/decode-v2.md) + eval seed ranges.
HELD_OUT_KINDS = {
    9: "event-flag blocker",
    13: "dark cave / Flash",
    21: "special catches (Safari Zone / legendaries)",
    22: "fishing rods",
    29: "hidden items",
    32: "trades",
    35: "puzzles",
    38: "time/day events",
    39: "weather/terrain",
    43: "field abilities",
}
EVAL_SEED_RANGES = ((900000, 900099), (910000, 910499))

# Inventory categories the synthetic quest chain can produce as active rows,
# plus 0 for the none decode line.
KIND_NAMES = {
    0: "none",
    1: "deliver",
    2: "receive gift item",
    3: "receive gift mon",
    4: "fetch",
    5: "go to person/place",
    6: "battle/trainer challenge",
    7: "heal (nurse request)",
    8: "gate/blocker",
    14: "signs/notes/hints",
    16: "gym trainers/gym gate",
    17: "gym leader/badge",
    24: "Pokemon Center full heal",
}
# Kinds the truth builder is allowed to assign to an active row.
ACTIVE_KINDS = {1, 4, 5, 6, 7, 8, 14, 16, 17}
# Kinds we try to spread selected rows over (evenly, as far as data allows).
EXPECTED_ACTIVE_KINDS = [1, 4, 5, 6, 7, 8, 14, 16, 17]

# Narrow patterns for held-out quest text (same idea as
# decorate_planner_rows.py: only distinctive wording, not generic words).
HELD_OUT_PATTERNS = {
    9: re.compile(r"\b(team\s+rocket|team\s+magma|team\s+aqua|silph|saffron|"
                  r"story\s+flag|event\s+flag|plot\s+event)\b", re.I),
    13: re.compile(r"\b(flash|hm0?5|dark\s+cave|pitch[- ]black)\b", re.I),
    21: re.compile(r"\b(safari\s+zone|safari\s+ball|articuno|zapdos|moltres|"
                   r"mewtwo|legendary|snorlax|poke\s*flute)\b", re.I),
    22: re.compile(r"\b(old\s+rod|good\s+rod|super\s+rod|fishing|fish\s+for)\b",
                   re.I),
    29: re.compile(r"\b(itemfinder|dowsing|hidden\s+item|item\s+finder)\b",
                   re.I),
    32: re.compile(r"\b(trade\s+your|trade\s+me|for\s+your\s+\w+|\bjynx\b|"
                   r"\bpoliwhirl\b|farfetch)\b", re.I),
    35: re.compile(r"\b(spin\s+tile|ice\s+slide|boulder\s+puzzle|"
                   r"switch\s+puzzle|puzzle\s+room)\b", re.I),
    38: re.compile(r"\b(time\s+of\s+day|daily\s+event|clock\s+set|"
                   r"plant\s+berries|harvest\s+berries|shoal\s+cave|tide)\b",
                   re.I),
    39: re.compile(r"\b(sandstorm|hailstorm|ash\s+cloud|weather\s+effect|"
                   r"go[- ]goggles|mirage\s+island)\b", re.I),
    43: re.compile(r"\b(pickup|illuminate|stench|synchronize|cleanse\s+tag|"
                   r"black\s+flute|white\s+flute)\b", re.I),
}

UNPRODUCIBLE_NOTES = {
    2: "receive gift item: the giver hands it over inside the talk before the "
       "next planner call, so no active offer remains in the prompt",
    3: "receive gift mon: same as item gifts; the mon is received in the talk",
    20: "catching: default generated worlds have catch disabled",
    24: "Pokemon Center full heal: nurse talk is auto-answered in one talk; "
        "kind 7 covers an active nurse offer when the party is hurt",
}

_SCANNER = None
_CLIENT = None
_MECHANICS_ALLOW: set[str] | None = None


def get_scanner() -> Scanner:
    global _SCANNER
    if _SCANNER is None:
        _SCANNER = Scanner()
    return _SCANNER


def get_client() -> SubqClient:
    """The free-route SubQ client (one per worker process)."""
    global _CLIENT
    if _CLIENT is None:
        if SUBQ_BACKEND != "opencode":
            raise SystemExit(
                "refusing to run: SUBQ_BACKEND must be opencode (the free "
                f"route); got {SUBQ_BACKEND!r}")
        _CLIENT = SubqClient()
    return _CLIENT


# -- seeds -------------------------------------------------------------------

def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        seeds.extend(range(int(low), int(high or low) + 1))
    if not seeds:
        raise SystemExit("no seeds")
    return seeds


def used_planner_seeds(out_dir: Path = OUT) -> set[int]:
    """Seeds already used by earlier planner sets under states/sft."""
    used: set[int] = set()
    base = ROOT / "states" / "sft"
    out_resolved = out_dir.resolve()
    if not base.is_dir():
        return used
    for folder in sorted(base.glob("planner*")):
        worlds = folder / "worlds"
        if not worlds.is_dir() or folder.resolve() == out_resolved:
            continue
        for path in worlds.glob("*.jsonl"):
            match = re.match(r"(\d+)\.jsonl$", path.name)
            if match:
                used.add(int(match.group(1)))
    return used


def validate_seeds(seeds: list[int], out_dir: Path = OUT) -> None:
    """Refuse eval/held-out seeds and seeds used by earlier planner sets."""
    if not seeds:
        raise SystemExit("no seeds")
    try:
        training_seeds(seeds)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for low, high in EVAL_SEED_RANGES:
        bad = [s for s in seeds if low <= s <= high]
        if bad:
            raise SystemExit(f"seeds {bad[:5]}... are held out ({low}-{high})")
    used = used_planner_seeds(out_dir)
    overlap = sorted(set(seeds) & used)
    if overlap:
        raise SystemExit(
            f"seeds {overlap[:8]}... were already used by an earlier "
            "planner data set; pick a fresh seed range")


def diverse_seed_order(seeds: list[int]) -> list[int]:
    """Order seeds so worlds likely to produce the scarce quest kinds come
    first: receiver waiting clues (kind 4), fetch/deliver chains (kinds 1/4),
    clue people (kind 5), battle gates (kinds 6/16), and fewer towns/gates
    (closer gym for kind 17).  Deterministic; reads only worldgen, no model
    calls."""
    if len(seeds) < 2:
        return list(seeds)
    from collections import deque

    def map_dists(world) -> dict:
        adj = defaultdict(set)
        for key, data in world.maps.items():
            k = tuple(key)
            for warp in data.get("warps", []):
                t = tuple(warp["to"])
                adj[k].add(t)
                adj[t].add(k)
            for conn in data.get("connections", []):
                t = tuple(conn["to"])
                adj[k].add(t)
                adj[t].add(k)
        start = tuple(world.start[0])
        dist = {start: 0}
        queue = deque([start])
        while queue:
            here = queue.popleft()
            for there in adj[here]:
                if there not in dist:
                    dist[there] = dist[here] + 1
                    queue.append(there)
        return dist

    scored = []
    for index, seed in enumerate(seeds):
        try:
            world = generate_world(seed, battle_gates=seed % 2 == 1)
            roles = Counter(person.role for person in world.people.values())
            blocks = set(world.quest.blocks)
            towns = sum(1 for kind in world.kinds.values() if kind == "town")
            dists = map_dists(world)

            def nearest(role: str) -> int:
                found = [dists.get(tuple(k), 99)
                         for (k, _x, _y), p in world.people.items()
                         if p.role == role]
                return min(found) if found else 99

            gym_dist = min((dists.get(tuple(k), 99)
                            for k, v in world.kinds.items()
                            if v == "gym"), default=99)
            recv_dist = nearest("receiver")
            clue_dist = nearest("clue")
            receiver = recv_dist < 99
            clue_person = clue_dist < 99
            fetch = bool(blocks & {"fetch", "deliver"})
            battle = "battle" in blocks
            score = (
                (6 if receiver else 0)
                + (4 if fetch else 0)
                + (3 if clue_person else 0)
                + (2 if battle else 0)
                + (4 - min(recv_dist, 4) if receiver else 0)
                + (3 - min(clue_dist, 3) if clue_person else 0)
                + (5 - min(gym_dist, 5)),
                -int(roles.get("gate", 0)), -towns, -index,
            )
        except Exception:  # noqa: BLE001 - keep candidate, low priority
            score = (-1, 0, 0, -index)
        scored.append((score, seed))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [seed for _score, seed in scored]


# -- prompt parsing ----------------------------------------------------------

def prompt_section(prompt: str, name: str) -> str:
    marker = f"== {name} =="
    if marker not in prompt:
        return ""
    part = prompt.split(marker, 1)[1]
    return re.split(r"\n== [A-Z][A-Z _-]* ==", part, maxsplit=1)[0]


def visible_clue_ids(prompt: str) -> set[str]:
    section = prompt_section(prompt, "CLUES")
    return set(re.findall(r"^\s*(C\d+)\b", section, re.M))


def clue_lines_prompt(prompt: str) -> list[tuple[str, str]]:
    section = prompt_section(prompt, "CLUES")
    out: list[tuple[str, str]] = []
    current_id, current = None, []

    def flush():
        if current_id is not None:
            out.append((current_id, " ".join(current).strip()))

    for raw in section.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^(C\d+)\b(.*)$", line)
        if match:
            flush()
            current_id, current = match.group(1), [line]
        elif current_id is not None:
            current.append(line)
    flush()
    return out


def checklist_map(prompt: str) -> dict[str, tuple[str, str]]:
    section = prompt_section(prompt, "CHECKLIST")
    out = {}
    for raw in section.splitlines():
        line = raw.strip()
        match = re.match(r"^([A-Z][A-Z0-9]*)\s+(\S+)\s+", line)
        if match:
            out[match.group(1)] = (match.group(2), line)
    return out


def open_quest_ids(prompt: str) -> set[str]:
    section = prompt_section(prompt, "OPEN QUESTS")
    return set(re.findall(r"^\s*(Q\d+)\b", section, re.M))


def history_decode_line_count(prompt: str) -> int:
    """How many YOUR LAST PLANS history lines carry a teacher `decode:` line."""
    section = prompt_section(prompt, "YOUR LAST PLANS")
    return sum(1 for line in section.splitlines()
               if "decode:" in line.lower())


def enable_data_switches() -> None:
    for name, variable in SWITCH_ENV.items():
        os.environ[variable] = "1" if DATA_SWITCHES[name] else "0"


def clue_number(clue_id: str | None) -> int:
    match = re.match(r"C(\d+)$", str(clue_id or ""))
    return int(match.group(1)) if match else -1


def in_prompt_token(token: str, prompt: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(token)}(?!\w)", prompt))


# -- world indexes -----------------------------------------------------------

def world_indexes(world) -> dict:
    idx = {
        "name_to_keys": defaultdict(list),
        "people_by_label": defaultdict(dict),
        "people_by_name": {},
        "person_map_key": {},
        "set_flag_person": {},
        "giver_by_flag": {},
        "receiver_by_flag": {},
        "sign_text_by_label": {},
        "leader": None,
        "nurses": [],
    }
    for key, data in world.maps.items():
        idx["name_to_keys"][data["name"]].append(key)
    for (key, x, y), person in world.people.items():
        key = tuple(key)
        idx["people_by_label"][key][f"N{person.local_id}"] = person
        idx["people_by_name"][person.name] = person
        idx["person_map_key"][id(person)] = key
        if getattr(person, "sets_flag", None):
            idx["set_flag_person"][person.sets_flag] = person
        if person.role in ("giver", "catch_giver") and person.sets_flag:
            idx["giver_by_flag"][person.sets_flag] = person
        if person.role == "receiver" and person.sets_flag:
            idx["receiver_by_flag"][person.sets_flag] = person
        if person.role == "leader":
            idx["leader"] = person
        if person.role == "nurse":
            idx["nurses"].append((key, person))
    for key, data in world.maps.items():
        tiles = sorted(data.get("signs") or ())
        for number, tile in enumerate(tiles, 1):
            world_signs = world.signs.get((tuple(key), tile[0], tile[1]), [])
            idx["sign_text_by_label"][(tuple(key), f"S{number}")] = \
                " ".join(world_signs)
    return idx


def bag_has_item(game: SimGame, item: str) -> bool:
    item_norm = " ".join(str(item).split()).lower()
    for pocket in ("items", "key_items", "poke_balls", "tm_hm", "berries"):
        for slot in game.bag.get(pocket, []):
            if " ".join(str(slot.get("name", "")).split()).lower() == item_norm \
                    and int(slot.get("quantity", 0)) > 0:
                return True
    return False


def party_hurt(game: SimGame) -> bool:
    for mon in game.party:
        hp = int(mon.get("hp", 0))
        max_hp = int(mon.get("max_hp", 0))
        if hp <= 0 or (max_hp > 0 and hp < max_hp):
            return True
    return False


def visible_people(game: SimGame, points: list[dict], idx: dict) -> dict:
    """label -> Person for current-map CHECKLIST people."""
    out = {}
    for item in points:
        if item.get("kind") not in ("npc", "person"):
            continue
        label = item.get("label")
        person = idx["people_by_label"].get(tuple(game.key), {}).get(label)
        if person is not None:
            out[label] = person
    return out


# -- decode truth builder ----------------------------------------------------

def clean_field(value: str | None, default: str = "-") -> str:
    text = " ".join(str(value or "").replace(";", ",").split())
    return text or default


def _alpha_tokens(text: str | None) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ]+", str(text or ""))


def _norm_token(token: str) -> str:
    text = unicodedata.normalize("NFKD", str(token))
    return text.encode("ascii", "ignore").decode().upper()


def mechanics_allow() -> set[str]:
    """Real mechanics words allowed in goal/need without being in the prompt
    (items, POKé BALL, POTION, badge, GYM, ...).  Species and proper names are
    deliberately not included."""
    global _MECHANICS_ALLOW
    if _MECHANICS_ALLOW is None:
        words = set()
        for info in ITEMS.values():
            name = info.get("name") if isinstance(info, dict) else str(info)
            words.update(_norm_token(tok) for tok in _alpha_tokens(name))
        words.update({
            "POKEMON", "POKE", "GYM", "GYMS", "BADGE", "BADGES", "TRAINER",
            "TRAINERS", "LEADER", "LEADERS", "CENTER", "CENTRE", "HEAL",
            "HP", "PP", "TM", "HM", "BALL", "BALLS",
        })
        _MECHANICS_ALLOW = words
    return _MECHANICS_ALLOW


def _name_tokens(text: str | None) -> list[str]:
    """Proper-name / ALL-CAPS tokens in goal/need text."""
    out = []
    for token in _alpha_tokens(text):
        if len(token) < 2:
            continue
        letters = [ch for ch in token if ch.isalpha()]
        uppers = sum(ch.isupper() for ch in letters)
        lowers = sum(ch.islower() and ch.lower() != "é" for ch in letters)
        if uppers >= 2 and lowers == 0:
            out.append(token)
    return out


def name_rule_check(truth: dict, prompt: str) -> tuple[bool, list[str]]:
    """Information rule: every proper-name / ALL-CAPS token in goal and need
    must occur in the prompt, unless it is a real mechanics word (item names,
    POKé BALL, POTION, GYM, badge, ...)."""
    prompt_words = {_norm_token(tok) for tok in _alpha_tokens(prompt)}
    allowed = mechanics_allow()
    bad = []
    for field in ("goal", "need"):
        for token in _name_tokens(truth.get(field)):
            norm = _norm_token(token)
            if norm in prompt_words or norm in allowed:
                continue
            bad.append(token)
    return not bad, sorted(set(bad))


def truth_line(truth: dict) -> str:
    step = f"{truth['verb']} {truth.get('object') or '-'}"
    return (f"decode: goal={truth.get('goal') or '-'}; "
            f"need={truth.get('need') or '-'}; step={step}; "
            f"from={truth.get('from') or '-'}; "
            f"closes={truth.get('closes') or '-'}")


def validate_truth(truth: dict, prompt: str, game: SimGame | None = None
                   ) -> tuple[bool, str]:
    verb = truth.get("verb")
    if verb not in dv.VERBS:
        return False, "verb_not_in_closed_set"
    fields = {key: truth.get(key) if truth.get(key) not in (None, "")
              else "-" for key in ("goal", "need", "object", "from", "closes")}
    if verb == "none":
        if any(fields[key] != "-" for key in fields) or fields["object"] != "-":
            return False, "none_has_fields"
        return True, ""
    if fields["goal"] == "-":
        return False, "empty_goal"
    if fields["object"] in ("", "-"):
        return False, "empty_object"
    if not in_prompt_token(fields["object"], prompt):
        return False, "object_not_in_prompt"
    clue_ids = visible_clue_ids(prompt)
    if fields["from"] != "-" and fields["from"] not in clue_ids:
        return False, "from_not_visible_clue"
    opens = open_quest_ids(prompt)
    if fields["closes"] != "-" and fields["closes"] not in opens:
        return False, "closes_not_open_quest"
    if fields["closes"] == "-" and opens:
        pass
    need = fields["need"]
    if need != "-":
        n_need, n_obj = dv.norm(need), dv.norm(fields["object"])
        if n_need == n_obj or n_need == dv.norm(f"{verb} {fields['object']}"):
            return False, "need_restates_step"
        if re.match(r"^(talk|go|use|heal|interact|buy|catch|fight)\b", n_need):
            return False, "need_is_action"
        if game is not None and bag_has_item(game, need):
            return False, "need_already_in_bag"
    return True, ""


def make_truth(kind: int, goal: str, need: str, verb: str, obj: str,
               from_id: str, closes: str = "-", *, serves_flag: str | None = None,
               target_label_hint: str | None = None,
               phase: str = "") -> dict:
    truth = {"goal": clean_field(goal) if verb != "none" else "-",
             "need": clean_field(need) if verb != "none" else "-",
             "verb": verb,
             "object": obj if verb != "none" else "-",
             "from": from_id if verb != "none" else "-",
             "closes": closes if verb != "none" else "-"}
    return {"truth": truth, "kind": kind,
            "kind_name": KIND_NAMES.get(kind, f"kind {kind}"),
            "serves_flag": serves_flag, "target_label_hint": target_label_hint,
            "phase": phase, "line": truth_line(truth)}


def none_truth(reason: str = "") -> dict:
    truth = {"goal": "-", "need": "-", "verb": "none", "object": "-",
             "from": "-", "closes": "-"}
    return {"truth": truth, "kind": 0, "kind_name": KIND_NAMES[0],
            "serves_flag": None, "target_label_hint": None,
            "phase": reason or "nothing asked", "line": NONE_DECODE}


def gate_need_text(gate, clue_text: str) -> str:
    """Need wording for a gate, using only words shown in its clue."""
    waiting = " ".join(gate.waiting or gate.lines or [])
    match = re.search(r"Come back with\s+(.+?)\.", waiting)
    if match and "what's needed" not in match.group(1).lower():
        return " ".join(match.group(1).split())
    if re.search(r"\bGYM\b", waiting):
        return "what is needed to enter the GYM"
    if "what's needed" in waiting.lower() or "road ahead is closed" in waiting:
        return "what is needed to open the road"
    if any(word in clue_text for word in ("waiting", "take this")):
        return "what the blocker asked for"
    return "the blocker's condition"


def giver_delivery_target(giver, world) -> tuple[object, str] | None:
    """(target Person, item) when a giver's line is a delivery request."""
    gives = giver.gives or ""
    if not gives.startswith("item:"):
        return None
    item = gives.split(":")[1]
    lines = " ".join(giver.lines or [])
    if "Could you take this" not in lines:
        return None
    for (key, x, y), person in world.people.items():
        if person.role == "receiver" and person.needs_flag == giver.sets_flag:
            return person, item
    for (key, x, y), person in world.people.items():
        if person.role == "gate" and person.takes == gives:
            return person, item
    return None


def obligations_from_person(person, map_key, clue_id: str, clue_text: str,
                            game: SimGame, world, idx: dict,
                            visible_people_now: dict) -> list[dict]:
    flags = game.quest_flags
    out: list[dict] = []
    role = person.role

    if role in ("giver", "catch_giver"):
        if person.sets_flag is None or person.sets_flag not in flags:
            return out
        delivery = giver_delivery_target(person, world)
        if delivery is None:
            return out  # gift item / mon was already handed over in the talk
        target, item = delivery
        if target is None or target.sets_flag is None:
            return out
        if target.sets_flag in flags:
            return out
        held = bag_has_item(game, item)
        item_text = item if item in clue_text else "the item"
        target_phrase = (target.name if target.name in clue_text
                         else ("the person who blocks the way"
                               if "blocks the way" in clue_text
                               else "the receiver"))
        truth = make_truth(
            1, f"deliver {item_text} to {target_phrase}",
            "-" if held else item_text, "talk", "-",
            clue_id, serves_flag=target.sets_flag, phase="deliver giver clue")
        truth["_target_person"] = target
        out.append(truth)
        return out

    if role == "receiver":
        if person.sets_flag is None or person.sets_flag in flags:
            return out
        giver = idx["giver_by_flag"].get(person.needs_flag)
        gives = (giver.gives or "") if giver is not None else ""
        item = gives.split(":")[1] if ":" in gives else "the item"
        item_text = item if item in clue_text else "the item"
        held = bag_has_item(game, item)
        serves = (person.sets_flag if held
                  else (giver.sets_flag if giver is not None
                        else person.needs_flag))
        # The waiting clue names the item and its source, not the waiter:
        # never use the receiver's world-state name here.
        out.append(make_truth(
            4, f"deliver {item_text} to the person waiting for it",
            "-" if held else item_text,
            "talk", "-", clue_id, serves_flag=serves,
            phase="receiver waiting clue"))
        out[-1]["_target_person"] = giver if (giver is not None and not held) \
            else person
        return out

    if role == "gate":
        needs = person.needs_flag or ""
        if person.sets_flag is not None and person.sets_flag in flags:
            return out
        if needs.startswith("beat:"):
            trainer = idx["set_flag_person"].get(needs)
            if trainer is None:
                return out
            gate_map = idx["person_map_key"].get(id(person))
            trainer_map = idx["person_map_key"].get(id(trainer))
            in_gym = (trainer_map is not None
                      and world.kinds.get(tuple(trainer_map)) == "gym") \
                or needs == "beat:gym"
            kind = 16 if in_gym else 6
            beaten = needs in flags
            name_visible = trainer.name in clue_text
            trainer_phrase = trainer.name if name_visible else "the trainer"
            if not beaten:
                truth = make_truth(
                    kind, f"beat {trainer_phrase}",
                    f"{trainer_phrase} beaten",
                    "talk", "-", clue_id, serves_flag=needs,
                    phase=("gym trainer gate" if in_gym
                           else "route trainer gate"))
                truth["_target_person"] = trainer
            else:
                truth = make_truth(
                    kind, "get past the guard", "-", "talk", "-",
                    clue_id, serves_flag=person.sets_flag,
                    phase=("gym guard after trainer" if in_gym
                           else "route guard after trainer"))
                truth["_target_person"] = person
            out.append(truth)
            return out
        # Normal gate: item/mon/fetch/word gate.
        gym_gate = "GYM" in " ".join(person.waiting or person.lines or [])
        gate_goal = "enter the GYM" if gym_gate else "get past the blocker"
        if needs and needs not in flags:
            need_text = gate_need_text(person, clue_text)
            truth = make_truth(
                8, gate_goal, need_text, "talk", "-", clue_id,
                serves_flag=needs,
                phase=("gym gate waiting" if gym_gate else "gate waiting"))
            flag = needs
            if flag.startswith("got:"):
                truth["_target_person"] = idx["giver_by_flag"].get(flag)
            elif flag.startswith("gave:"):
                truth["_target_person"] = idx["receiver_by_flag"].get(flag)
            out.append(truth)
        else:
            truth = make_truth(
                8, gate_goal, "-", "talk", "-", clue_id,
                serves_flag=person.sets_flag,
                phase=("gym gate satisfied" if gym_gate else "gate satisfied"))
            truth["_target_person"] = person
            out.append(truth)
        return out

    if role == "clue":
        text = " ".join(person.lines or [])
        match = re.search(r"\b([A-Z][A-Za-z0-9]{2,})\s+lives\b", text)
        giver = idx["people_by_name"].get(match.group(1)) if match else None
        if giver is None or giver.role not in ("giver", "catch_giver"):
            return out
        if giver.sets_flag is None or giver.sets_flag in flags:
            return out
        name_phrase = giver.name if giver.name in clue_text \
            else "the person named in the clue"
        truth = make_truth(5, f"find {name_phrase}", "-", "talk", "-",
                           clue_id, serves_flag=giver.sets_flag,
                           phase="clue person hint")
        truth["_target_person"] = giver
        out.append(truth)
        return out

    if role == "nurse":
        if not party_hurt(game):
            return out
        visible_nurses = [(label, person)
                          for label, person in visible_people_now.items()
                          if person.role == "nurse"]
        if not visible_nurses:
            return out
        label, nurse = sorted(visible_nurses)[0]
        truth = make_truth(
            7, "heal the party at the POKéMON CENTER", "-", "heal", label,
            clue_id, serves_flag=None, target_label_hint=label,
            phase="nurse offer hurt party")
        truth["_target_person"] = nurse
        out.append(truth)
        return out

    if person.is_trainer and role in ("trainer", "leader"):
        if person.sets_flag is None or person.sets_flag in flags:
            return out
        in_gym = (role == "leader"
                  or world.kinds.get(tuple(map_key or ())) == "gym")
        visible_name = person.name if person.name in clue_text else None
        if role == "leader":
            kind = 17
            goal = (f"earn the badge from {visible_name}" if visible_name
                    else "earn this gym's badge")
            need = (f"{visible_name} beaten" if visible_name
                    else "the LEADER beaten")
        else:
            kind = 16 if in_gym else 6
            trainer_phrase = visible_name or "the trainer"
            goal = f"beat {trainer_phrase}"
            need = f"{trainer_phrase} beaten"
        truth = make_truth(kind, goal, need, "talk", "-",
                           clue_id, serves_flag=person.sets_flag,
                           phase="trainer clue")
        truth["_target_person"] = person
        out.append(truth)
        return out
    return out


def obligations_from_sign(clue_id: str, clue_text: str, map_key, game: SimGame,
                          world, idx: dict) -> list[dict]:
    flags = game.quest_flags
    out: list[dict] = []
    match = re.search(r"\b([A-Z][A-Za-z0-9]{2,})\s+lives\b", clue_text)
    if match:
        giver = idx["people_by_name"].get(match.group(1))
        if giver is not None and giver.role in ("giver", "catch_giver") \
                and giver.sets_flag is not None \
                and giver.sets_flag not in flags:
            truth = make_truth(
                14, f"find {giver.name} from the notice", "-", "talk", "-",
                clue_id, serves_flag=giver.sets_flag,
                phase="sign notice hint")
            truth["_target_person"] = giver
            out.append(truth)
    if BADGE not in flags and (re.search(r"\bGYM\b", clue_text)
                               or "LEADER:" in clue_text):
        leader = idx.get("leader")
        if leader is not None and leader.name in clue_text:
            goal = f"earn the badge from {leader.name}"
        else:
            goal = "earn this gym's badge"
        truth = make_truth(
            17, goal, "-", "talk", "-",
            clue_id, serves_flag=BADGE, phase="gym sign or statue")
        if leader is not None:
            truth["_target_person"] = leader
        out.append(truth)
    return out


def resolve_sources(clue: dict, idx: dict) -> list[tuple[str, str | None, object]]:
    """[(kind, map_key, person_or_None)] for a journal clue's sources."""
    source = str(clue.get("source") or "")
    default_maps = idx["name_to_keys"].get(clue.get("map", ""), [])
    refs: list[tuple[str, str | None, object]] = []
    tokens = re.findall(
        r"(person|sign)\s+([A-Z]+\d+)(?:\s+in\s+(.+?))?(?=,\s*(?:person|sign)\s|$)",
        source)
    for kind, label, map_name in tokens:
        maps = idx["name_to_keys"].get(map_name, []) if map_name \
            else default_maps
        if not maps and default_maps:
            maps = default_maps
        for key in maps:
            key = tuple(key)
            if kind == "person":
                person = idx["people_by_label"].get(key, {}).get(label)
                if person is not None:
                    refs.append(("person", key, person))
            else:
                refs.append(("sign", key, label))
    # deduplicate
    seen = set()
    unique = []
    for ref in refs:
        marker = (ref[0], ref[1],
                  id(ref[2]) if ref[0] == "person" else ref[2])
        if marker not in seen:
            seen.add(marker)
            unique.append(ref)
    return unique


def build_truth(game: SimGame, idx: dict, prompt: str,
                points: list[dict], policy) -> dict:
    """The generator's true decode line for this planner decision."""
    engine = getattr(policy, "runner", None)
    journal = getattr(engine, "journal", None) if engine is not None else None
    visible = visible_clue_ids(prompt)
    clues = {clue["id"]: clue for clue in (journal.clues if journal else [])
             if clue.get("id") in visible}
    # Fallback for clues in the prompt that the journal dict did not list:
    for cid, text in clue_lines_prompt(prompt):
        if cid not in clues:
            clues[cid] = {"id": cid, "map": "", "source": "", "text": text}
    vis_people = visible_people(game, points, idx)
    obligations: list[dict] = []
    for cid in sorted(clues, key=clue_number):
        clue = clues[cid]
        for kind, map_key, payload in resolve_sources(clue, idx):
            if kind == "person":
                obligations += obligations_from_person(
                    payload, map_key, cid, clue.get("text", ""), game,
                    game.world, idx, vis_people)
            else:
                obligations += obligations_from_sign(
                    cid, clue.get("text", ""), map_key, game, game.world, idx)
    # A visible nurse while the party is hurt is a standing offer even before
    # this visit's nurse clue (from "-": no clue id spoken yet).
    if party_hurt(game) and not any(o.get("kind") == 7 for o in obligations):
        visible_nurses = [(label, person)
                          for label, person in vis_people.items()
                          if person.role == "nurse"]
        if visible_nurses:
            label, nurse = sorted(visible_nurses)[0]
            truth = make_truth(
                7, "heal the party at the POKéMON CENTER", "-", "heal", label,
                "-", serves_flag=None, target_label_hint=label,
                phase="nurse visible hurt party")
            truth["_target_person"] = nurse
            obligations.append(truth)
    if not obligations:
        return none_truth()

    steps = list(game.world.quest.steps)
    next_flag = next((flag for flag in steps if flag not in game.quest_flags),
                     BADGE if BADGE not in game.quest_flags else None)
    candidates = [o for o in obligations if o.get("serves_flag") == next_flag]
    if not candidates:
        candidates = obligations
    candidates.sort(key=lambda o: (clue_number(o["truth"]["from"]),
                                   o.get("serves_flag") == next_flag,
                                   -o["kind"]))
    chosen = dict(candidates[-1])

    # Compute the next quest-optimal CHECKLIST label from exact quest scores.
    quest = game.world.quest
    scores = quest.score_labels_at(game.key, game.x, game.y,
                                   game.quest_flags, points)
    stay = -(1.0 + quest.distance(quest.node(
        game.key, (game.x, game.y), game.quest_flags)))
    blocked = set(getattr(policy, "failed_targets", set()) or set())
    blocked |= set(getattr(policy, "done_labels", {}) or {})
    blocked |= set(getattr(policy, "exhausted_targets", {}) or {})
    checklist = checklist_map(prompt)
    chosen_label = None
    if chosen.get("target_label_hint") \
            and chosen["target_label_hint"] in checklist:
        chosen_label = chosen["target_label_hint"]
        kind_word = checklist[chosen_label][0].lower()
        verb = "heal" if kind_word in ("person", "npc") else "talk"
    else:
        label = oracle_label(points, scores, stay, blocked, True,
                             lambda: hidden_goals(game, points), set())
        if label and label in checklist and label not in blocked:
            chosen_label = label
        else:
            # Fallback: best allowed label that is actually in the prompt.
            allowed = {lab: sc for lab, sc in scores.items()
                       if lab in checklist and lab not in blocked
                       and checklist[lab][0].lower() not in ("edge",)}
            if allowed:
                best = max(allowed.values())
                chosen_label = min(lab for lab, sc in allowed.items()
                                   if sc == best)
        verb = "go"
        if chosen_label is not None:
            point = next((item for item in points
                          if item.get("label") == chosen_label), None)
            pkind = (point or {}).get("kind", "")
            if pkind in ("npc", "person"):
                person = idx["people_by_label"].get(tuple(game.key), {}).get(
                    chosen_label)
                if person is not None and person.role == "nurse":
                    verb = "heal"
                else:
                    verb = "talk"
            elif pkind == "sign":
                verb = "interact"
            elif pkind in ("door", "exit", "region"):
                verb = "go"
            else:
                verb = "go"
    if chosen_label is None:
        truth = none_truth("active_no_step_label")
        truth.update(kind=chosen["kind"], kind_name=chosen["kind_name"],
                     phase="active_no_step_label",
                     error="active_no_step_label", valid=False,
                     line=NONE_DECODE)
        return truth
    truth = dict(chosen["truth"])
    truth["verb"] = verb
    truth["object"] = chosen_label
    # closes: only an OPEN QUESTS id can be named; current prompts have none
    # (the open_quests prompt switch is off by default), so never invent one.
    truth["closes"] = "-"
    line = truth_line(truth)
    ok, error = validate_truth(truth, prompt, game)
    return {"truth": truth, "kind": chosen["kind"],
            "kind_name": chosen["kind_name"],
            "serves_flag": chosen.get("serves_flag"),
            "phase": chosen.get("phase", ""), "line": line,
            "valid": ok, "error": error,
            "ctx": {"scores": scores, "stay": stay,
                    "points": {item["label"]: item.get("kind", "")
                               for item in points}}}


# -- SubQ prefill and reply checks -------------------------------------------

PREFILL_SUFFIX = (
    "\n\n=== REPLY SO FAR (prefilled) ===\n"
    "{decode_line}\n"
    "\nThe planner's reply above has already started with the decode line "
    "shown. Continue that same reply immediately after the decode line: "
    "write the usual first line of the planner reply (what your last plan "
    "achieved and what you will do now), then optional note(...) / "
    "set_objective(...) / use_item(...) lines, and end with set_target(...). "
    "Do not repeat the decode line. Reply with only the continuation, no "
    "code fences."
)


def prefill_request(full_prompt: str, decode_line: str) -> str:
    """Full planner prompt with the true decode line prefilled as the first
    line of the assistant reply."""
    return full_prompt + PREFILL_SUFFIX.format(decode_line=decode_line)


def clean_continuation(text: str) -> str:
    """Strip code fences and any decode line SubQ repeated, leaving only the
    planner reply continuation."""
    lines = []
    for raw in str(text or "").splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        if stripped.lower().startswith("decode:"):
            continue
        lines.append(line)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


def combine_reply(decode_line: str, continuation: str) -> str:
    return decode_line if not continuation else decode_line + "\n" + continuation


def subq_record(record: dict) -> dict:
    keep = ("transport", "model", "cached", "seconds", "attempts")
    return {key: record.get(key) for key in keep}


def reply_acts_on_decode(raw: str, truth_bundle: dict,
                         prompt: str) -> tuple[bool | None, str]:
    """Whether SubQ's target acts on the generator-truth decode line.

    None for the none decode (nothing asked -> any valid reply is kept).
    True when the first target equals the decoded step object, or when its
    exact quest score strictly beats staying put (a valid step toward the
    need/goal on the generator's own shortest path).
    """
    truth = truth_bundle["truth"]
    if truth["verb"] == "none":
        return None, "none_decode_kept"
    target = first_label(raw)
    if not target:
        return False, "no_target"
    obj = str(truth.get("object") or "").strip()
    if target.strip().upper() == obj.strip().upper():
        return True, "equals_step"
    ctx = truth_bundle.get("ctx") or {}
    scores = ctx.get("scores") or {}
    stay = ctx.get("stay")
    score = scores.get(target)
    if score is None:
        # Case-insensitive label lookup in the scores map.
        for label, value in scores.items():
            if label.upper() == target.upper():
                score = value
                break
    if stay is not None and score is not None and score > stay:
        return True, "valid_step_toward_need"
    return False, "ignores_decode"


def held_out_kind_in(text: str) -> int | None:
    for kind, pattern in HELD_OUT_PATTERNS.items():
        if pattern.search(text or ""):
            return kind
    return None


# -- policy ------------------------------------------------------------------

class DecodeTeacher(ScriptedExecutor):
    """The planner reply source: SubQ with the true decode line prefilled,
    while the harness's own LLMPolicy.plan validates the combined reply."""

    def __init__(self, game: SimGame, client) -> None:
        super().__init__("")
        self.game = game
        self.client = client
        self.idx = world_indexes(game.world)
        self.chats: list[dict] = []
        self.provider_errors: list[str] = []
        self.empty_replies = 0
        self.no_target_steps = 0
        self.progress = 0
        self.current_truth: dict | None = None
        self.current_prompt = ""
        self.scanner = get_scanner()
        self.subq_stats = {"fresh": 0, "cached": 0, "call_seconds": 0.0,
                           "attempts": 0, "retries": 0, "hedges": 0,
                           "total_calls": 0}

    def plan(self, obs):
        game = self.game
        game.end_episode_if_due()
        self.progress = quest_progress(game)
        points = list(getattr(obs, "point_items", None) or [])
        prompt = self.planner_prompt or obs.render_planner("start").text
        self.current_prompt = prompt
        self.current_truth = build_truth(game, self.idx, prompt, points, self)
        return LLMPolicy.plan(self, obs)

    def _chat(self, prompt: str, *, max_new_tokens: int | None = None):
        self.requests_made += 1
        started = time.monotonic()
        repair = REPAIR_MARK in prompt
        decode_line = (self.current_truth or {}).get("line", NONE_DECODE)
        rec = self._ask_subq(prompt, decode_line)
        hits = self.scanner.names(rec["raw"]) + self.scanner.species(rec["raw"])
        chat = {"prompt": prompt, "raw": rec["raw"],
                "continuation": rec["continuation"],
                "repair": repair, "name_hits": sorted(set(hits)),
                "seconds": round(time.monotonic() - started, 1),
                "subq": rec["subq"]}
        self.chats.append(chat)
        self.last_usage = {}
        self.last_tokens_in = self.last_tokens_out = 0
        return rec["raw"]

    def _ask_subq(self, prompt: str, decode_line: str) -> dict:
        request = prefill_request(prompt, decode_line)

        def call():
            record = self.client.reply(request)
            text = record.get("text") or ""
            if not text.strip():
                self.empty_replies += 1
                raise RuntimeError("empty reply")
            return record

        def note(error: str) -> None:
            self.provider_errors.append(error)

        record = retry(call, on_error=note)
        raw_text = record.get("text") or ""
        continuation = clean_continuation(raw_text)
        raw = combine_reply(decode_line, continuation)
        subq = subq_record(record)
        cached = bool(record.get("cached"))
        self.subq_stats["total_calls"] += 1
        if cached:
            self.subq_stats["cached"] += 1
        else:
            self.subq_stats["fresh"] += 1
            self.subq_stats["call_seconds"] += float(record.get("seconds") or 0)
            self.subq_stats["attempts"] += int(record.get("attempts") or 1)
        return {"raw": raw, "continuation": continuation, "subq": subq}

    def act(self, obs):
        if obs.situation == "free":
            target = self.runner.target if self.runner else None
            if target is None or target.state != "open":
                self.no_target_steps += 1
                if self.no_target_steps > NO_TARGET_STEPS:
                    raise StopIteration
                return ToolCall("invalid", [])
            self.no_target_steps = 0
            self.label = target.label
        return super().act(obs)


def default_battle_player():
    from battle_solver import battle_call
    return battle_call


# -- one world ---------------------------------------------------------------

def first_difference(saved: str, live: str) -> dict:
    a, b = saved.splitlines(), live.splitlines()
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"line": index, "saved": x[:200], "live": y[:200]}
    return {"line": min(len(a), len(b)),
            "saved": "<end>" if len(a) <= len(b) else a[len(b)][:200],
            "live": "<end>" if len(b) <= len(a) else b[len(a)][:200]}


def decision_record(seed: int, gates: bool, step: int, row: dict,
                    chats: list[dict], saved: bool, teacher: DecodeTeacher,
                    world, pre: Path) -> dict:
    first = next((c for c in chats if not c["repair"]), chats[0])
    repair = next((c for c in chats if c["repair"]), None)
    prompt = first["prompt"]
    raw = first["raw"]
    truth_bundle = teacher.current_truth or none_truth("missing_truth")
    first_rejected = getattr(teacher, "first_rejected", "") or ""
    valid_first = bool(repair is None and not first_rejected)
    final_rejected = getattr(teacher, "rejected", "") or ""
    label = first_label(raw)
    if not saved:
        prompt_matches = False
        prompt_diff = {"why": "no pre-state save (battle)"}
        why_no_prompt = "no_pre_state"
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            rendered = stem_prompt(world, pre)
        prompt_matches = rendered == prompt
        prompt_diff = None if prompt_matches else first_difference(rendered or "", prompt)
        why_no_prompt = ""
    acts, act_reason = reply_acts_on_decode(raw, truth_bundle, prompt)
    hits = contamination(teacher.scanner, prompt, raw)
    held_out = held_out_kind_in(prompt_section(prompt, "CLUES") + "\n" + raw)
    gates_found = prompt_gates(prompt)
    truth = truth_bundle.get("truth") or {
        "goal": "-", "need": "-", "verb": "none", "object": "-",
        "from": "-", "closes": "-"}
    name_ok, name_bad = name_rule_check(truth, prompt)
    reasons: list[str] = []
    if not name_ok:
        reasons.append("name_not_in_prompt:" + ",".join(name_bad))
    if repair is not None:
        reasons.append("repair_used")
    elif first_rejected:
        reasons.append("invalid_first_reply")
    if not saved:
        reasons.append(why_no_prompt)
    elif not prompt_matches:
        reasons.append("prompt_mismatch")
    if not truth_bundle.get("valid", True):
        reasons.append("decode_invalid:" + str(truth_bundle.get("error", "")))
    errors = planner_grammar(raw)
    if errors:
        reasons.append("planner_grammar:" + errors[0][:40])
    if truth_bundle.get("truth", {}).get("verb") != "none":
        if acts is not True:
            reasons.append("ignores_decode:" + act_reason)
    elif acts is not None:
        reasons.append("none_decode_bad")
    if hits:
        reasons.append("real_names")
    if held_out is not None:
        reasons.append(f"held_out_kind:{held_out}")
    if truth_bundle.get("kind", 0) in HELD_OUT_KINDS:
        reasons.append("held_out_kind")
    if truth_bundle.get("kind", 0) not in (set(ACTIVE_KINDS) | {0}):
        reasons.append("kind_not_allowed")
    if gates_found:
        reasons.append("prompt_gate")
    record = {
        "kind": "decision", "seed": seed, "battle_gates": gates,
        "worldgen_version": world.worldgen_version,
        "switches": dict(getattr(teacher, "switches", {})),
        "history_decode_lines": history_decode_line_count(prompt),
        "step": step, "map": location(prompt),
        "trigger": row.get("planner_trigger", "") or _prompt_trigger(prompt),
        "prompt": prompt, "raw": raw,
        "planner_reply": first.get("continuation", ""),
        "decode": truth_bundle.get("line", NONE_DECODE),
        "decode_source": "generator_truth",
        "decode_truth": truth,
        "decode_kind": truth_bundle.get("kind", 0),
        "decode_kind_name": truth_bundle.get("kind_name", "none"),
        "decode_phase": truth_bundle.get("phase", ""),
        "decode_valid": bool(truth_bundle.get("valid", True)),
        "decode_error": truth_bundle.get("error", ""),
        "label": label,
        "valid_first": valid_first,
        "first_rejected": first_rejected,
        "repair_raw": repair["raw"] if repair else "",
        "final_rejected": final_rejected,
        "planner_calls_in_step": len([c for c in chats if not c["repair"]]),
        "quest_progress": teacher.progress,
        "quest_flags": sorted(teacher.game.quest_flags),
        "acts_on_decode": acts,
        "act_reason": act_reason,
        "name_rule_ok": name_ok,
        "name_rule_bad_tokens": name_bad,
        "name_hits": first.get("name_hits", []),
        "contamination": hits,
        "held_out_kind": held_out,
        "prompt_gates": gates_found,
        "prompt_matches": prompt_matches,
        "prompt_diff": prompt_diff,
        "seconds": first.get("seconds"),
        "subq": first.get("subq"),
        "subq_repair": repair.get("subq") if repair else None,
        "kept": not reasons,
        "drop_reasons": reasons,
    }
    return record


def _prompt_trigger(prompt: str) -> str:
    match = re.search(r"^Trigger:\s*(.+?)\s*$", prompt, re.M)
    return match.group(1) if match else ""


def config_switches(config) -> dict:
    return {name: bool(getattr(config, name, False)) for name in (
        "target_fixes", "facts_not_verdicts", "show_status",
        "show_move_types", "field_items", "battle_balls",
        "show_catch_info")}


def play_seed(seed: int, client=None, out_dir: Path = WORLDS,
              log=print, max_decisions: int = DEFAULT_MAX_DECISIONS) -> dict:
    enable_data_switches()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{seed}.jsonl"
    partial = out_dir / f"{seed}.jsonl.tmp"
    gates = seed % 2 == 1
    world = generate_world(seed, battle_gates=gates)
    register(world)
    work = Path(tempfile.mkdtemp(prefix=f"pdec_{seed}_"))
    started = time.monotonic()
    counts = Counter()
    client = client or get_client()
    try:
        game = SimGame(world, Rng(world.seed))
        teacher = DecodeTeacher(game, client)
        from eval_executor import recorded_battles
        battle_log: list[str] = []
        teacher.battle_player = recorded_battles(
            default_battle_player(), battle_log)
        config = sim_config(MAX_STEPS)
        for name, value in DATA_SWITCHES.items():
            setattr(config, name, bool(value))
        teacher.switches = dict(DATA_SWITCHES)
        sim = SimRunner(game, policy=teacher, config=config)
        sim.start()
        harness = sim.harness
        if not hasattr(harness, "no_target_fired"):
            harness.no_target_fired = False
        handle = partial.open("w")
        step_once = harness._step_once
        pre = work / "pre"

        def keyed_step() -> None:
            saved = False
            if game.battle is None:
                harness.save_memory(pre)
                saved = True
            chats_before = len(teacher.chats)
            rows_before = len(harness.rows)
            step = harness.step
            try:
                step_once()
            finally:
                chats = teacher.chats[chats_before:]
                firsts = [c for c in chats if not c["repair"]]
                if firsts:
                    row = (harness.rows[-1]
                           if len(harness.rows) > rows_before else {})
                    record = decision_record(
                        seed, gates, step, row, chats, saved, teacher,
                        world, pre)
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    counts["decisions"] += 1
                    if record.get("kept"):
                        counts["kept"] += 1
                    log(f"seed {seed} step {step} {record['map']}: "
                        f"kind={record['decode_kind']} "
                        f"target={record['label']} kept={record['kept']} "
                        f"drop={','.join(record['drop_reasons'])}")
                    if counts["decisions"] >= max_decisions:
                        raise StopIteration

        harness._step_once = keyed_step
        stop = ""
        try:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.run()
            except SnapshotInBattle:
                pass
            if game.episode_end is not None:
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif counts["decisions"] >= max_decisions:
                stop = "decision cap"
            else:
                stop = f"stopped: {harness.stop_reason}"
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported, Refused) as exc:
            stop = f"refused: {exc}"
        except ProviderFailed as exc:
            stop = f"provider error: {exc}"
        summary = {
            "kind": "world", "seed": seed, "battle_gates": gates,
            "first_stage_starter": True,
            "worldgen_version": world.worldgen_version,
            "target_fixes": harness.config.target_fixes,
            "switches": dict(getattr(teacher, "switches", {})),
            "stop": stop, "steps": harness.step,
            "battle_player": battle_player_name(teacher.battle_player),
            "decisions": counts["decisions"], "kept": counts["kept"],
            "battles": game.battles,
            "quest_flags": sorted(game.quest_flags),
            "final_progress": quest_progress(game),
            "provider_errors": teacher.provider_errors,
            "empty_replies": teacher.empty_replies,
            "subq": dict(teacher.subq_stats),
            "seconds": round(time.monotonic() - started, 1),
            "battle_calls": battle_log,
        }
        handle.write(json.dumps(summary) + "\n")
        handle.close()
        if stop.startswith("provider error"):
            partial.rename(out_dir / f"{seed}.provider_failed.jsonl")
        else:
            partial.rename(final)
        return summary
    finally:
        unregister(world)
        shutil.rmtree(work, ignore_errors=True)


def _play_job(args_tuple) -> dict:
    seed, base_dir, max_decisions = args_tuple
    base_dir = Path(base_dir)
    log_path = base_dir / "logs" / f"{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    worlds_dir = base_dir / "worlds"
    with log_path.open("w") as log_file:
        def log(line: str) -> None:
            log_file.write(line + "\n")
            log_file.flush()
        try:
            return play_seed(seed, out_dir=worlds_dir, log=log,
                             max_decisions=max_decisions)
        except Exception:  # noqa: BLE001 - one world's bug, recorded
            log(traceback.format_exc())
            return {"seed": seed, "stop": "error (see log)"}


# -- loading, selection, report ---------------------------------------------

def load_worlds(folder: Path):
    folder = Path(folder)
    worlds = []
    for path in sorted(folder.glob("*.jsonl")):
        if path.name.endswith(".provider_failed.jsonl") \
                or path.name.endswith(".tmp"):
            continue
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines()
                    if line.strip()]
        except ValueError:
            continue
        summary = next((row for row in rows if row.get("kind") == "world"),
                       None)
        if summary is None:
            continue
        decisions = [row for row in rows if row.get("kind") == "decision"]
        worlds.append({"seed": summary["seed"], "summary": summary,
                       "decisions": decisions, "path": path})
    return worlds


def round_robin_by_seed(rows: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for row in sorted(rows, key=lambda r: (r["seed"], r["step"])):
        by[row["seed"]].append(row)
    seeds = sorted(by)
    cursors = {seed: 0 for seed in seeds}
    out = []
    while True:
        added = False
        for seed in seeds:
            if cursors[seed] < len(by[seed]):
                out.append(by[seed][cursors[seed]])
                cursors[seed] += 1
                added = True
        if not added:
            return out


def select_rows(records: list[dict], target: int,
                cap: int = PER_WORLD_CAP) -> tuple[list[dict], dict]:
    """Select up to ``target`` kept rows: ~20% none, and each active kind
    at most 20% of the selected active rows.  Scarce/preferred kinds are used
    first while equalising the rest; if the caps cannot fill ``target``, the
    largest feasible selection is returned."""
    seen_prompts = set()
    eligible = []
    dropped = Counter()
    for record in sorted(records, key=lambda r: (r["seed"], r["step"])):
        if not record.get("kept"):
            continue
        kind = record.get("decode_kind", 0)
        if kind in HELD_OUT_KINDS or kind not in (set(ACTIVE_KINDS) | {0}):
            dropped["held_out_or_disallowed_kind"] += 1
            continue
        prompt = record.get("prompt", "")
        if prompt in seen_prompts:
            dropped["duplicate_prompt"] += 1
            continue
        seen_prompts.add(prompt)
        eligible.append(record)
    none_pool = round_robin_by_seed(
        [r for r in eligible if r.get("decode_kind", 0) == 0])
    pools: dict[int, list[dict]] = {}
    for kind in sorted({r["decode_kind"] for r in eligible
                        if r["decode_kind"] != 0}):
        pools[kind] = round_robin_by_seed(
            [r for r in eligible if r["decode_kind"] == kind])
    priority = {kind: idx for idx, kind in enumerate(PREFERRED_KINDS)}
    max_active = int(target * (1.0 - NONE_SHARE))
    selected: list[dict] = []
    chosen_counts: dict[int, int] = {}
    chosen_none = 0
    chosen_active = 0
    chosen_cap = 0
    for active_total in range(max_active, 0, -1):
        none_total = min(len(none_pool),
                         int(round(active_total * NONE_SHARE
                                   / (1.0 - NONE_SHARE))))
        if active_total + none_total > target:
            continue
        kind_cap = int(active_total * KIND_CAP_SHARE)
        if kind_cap <= 0:
            continue
        limits = {kind: min(len(pool), kind_cap)
                  for kind, pool in pools.items()}
        if sum(limits.values()) < active_total:
            continue
        counts = {kind: 0 for kind in pools}
        remaining = active_total
        while remaining > 0:
            avail = [kind for kind in limits
                     if counts[kind] < limits[kind]]
            if not avail:
                break
            kind = min(avail, key=lambda k: (
                counts[k], priority.get(k, 100 + k), k))
            counts[kind] += 1
            remaining -= 1
        if remaining:
            continue
        # Fill rows respecting the shared per-world cap.
        world_counts = Counter()
        trial: list[dict] = []
        ok = True

        def take(pool: list[dict], quota: int) -> bool:
            taken = 0
            for row in pool:
                if taken >= quota:
                    return True
                if world_counts[row["seed"]] >= cap:
                    continue
                trial.append(row)
                world_counts[row["seed"]] += 1
                taken += 1
            return taken >= quota

        if not take(none_pool, none_total):
            continue
        for kind in sorted(counts, key=lambda k: (
                -counts[k] if k in PREFERRED_KINDS else 0,
                priority.get(k, 100 + k), k)):
            # Preferred kinds are taken first; equal allocation keeps the
            # rest balanced under the 20% per-kind cap.
            if counts[kind] and not take(pools[kind], counts[kind]):
                ok = False
                break
        if not ok or len(trial) != active_total + none_total:
            continue
        selected = trial
        chosen_counts = dict(counts)
        chosen_none = none_total
        chosen_active = active_total
        chosen_cap = kind_cap
        break
    selected.sort(key=lambda r: (r["seed"], r["step"]))
    kind_counts = dict(sorted(Counter(
        r.get("decode_kind", 0) for r in selected).items()))
    stats = {
        "target": target,
        "eligible_kept": len(eligible),
        "selected": len(selected),
        "none_selected": chosen_none,
        "active_selected": chosen_active,
        "none_share_selected": round(
            chosen_none / len(selected), 4) if selected else None,
        "active_kind_cap": chosen_cap,
        "kind_counts": kind_counts,
        "kind_names": {str(k): KIND_NAMES.get(k, str(k))
                       for k in sorted({r.get("decode_kind", 0)
                                        for r in selected})},
        "selection_drops": dict(dropped),
        "worlds_represented": len({r["seed"] for r in selected}),
        "per_world_max": max(Counter(r["seed"] for r in selected).values(),
                             default=0),
    }
    if len(eligible) > len(selected):
        stats["selection_drops"]["not_selected_quota_or_cap"] = (
            len(eligible) - len(selected))
    return selected, stats


def prompt_excerpt(prompt: str, record: dict, max_chars: int = 1500) -> str:
    lines = []
    sit = prompt_section(prompt, "SITUATION")
    for raw in sit.splitlines():
        if raw.startswith(("Trigger:", "Location:", "Party:", "Bag:")):
            lines.append(raw.strip())
    check = checklist_map(prompt)
    obj = (record.get("decode_truth") or {}).get("object")
    if obj and obj in check:
        lines.append(f"CHECKLIST[{obj}]: {check[obj][1]}")
    clues = clue_lines_prompt(prompt)
    from_id = (record.get("decode_truth") or {}).get("from")
    chosen = []
    if from_id:
        chosen += [pair for pair in clues if pair[0] == from_id]
    if clues and clues[-1] not in chosen:
        chosen.append(clues[-1])
    for cid, line in chosen[-3:]:
        lines.append(f"{cid}: {line[:360]}")
    recent = prompt_section(prompt, "RECENT").strip().splitlines()
    if recent:
        lines.append("RECENT: " + " | ".join(
            line.strip() for line in recent[-2:])[:240])
    text = "\n".join(lines)
    return text[:max_chars]


def choose_examples(selected: list[dict], limit: int = 15) -> list[dict]:
    groups = defaultdict(list)
    for row in selected:
        groups[row.get("decode_kind", 0)].append(row)
    out = []
    # one from each kind first (in kind order), then fill evenly
    for kind in sorted(groups):
        if len(out) >= limit:
            break
        out.append(groups[kind][len(groups[kind]) // 2])
    if len(out) < limit:
        chosen_keys = {(r["seed"], r["step"]) for r in out}
        remaining = [r for r in selected
                     if (r["seed"], r["step"]) not in chosen_keys]
        need = limit - len(out)
        if remaining and need > 0:
            if len(remaining) <= need:
                extra = remaining
            else:
                extra = [remaining[int((i + 0.5) * len(remaining) / need)]
                         for i in range(need)]
            out.extend(extra)
    return out[:limit]


def build_report(target: int = DEFAULT_TARGET, out_dir: Path = OUT,
                 examples: int = 15, write: bool = True) -> dict:
    out_dir = Path(out_dir)
    worlds = load_worlds(out_dir / "worlds")
    all_decisions = [d for w in worlds for d in w["decisions"]]
    selected, sel_stats = select_rows(all_decisions, target)
    kept = [r for r in all_decisions if r.get("kept")]
    drop_reasons = Counter()
    for record in all_decisions:
        if record.get("kept"):
            continue
        reasons = record.get("drop_reasons") or ["unknown"]
        drop_reasons[reasons[0]] += 1
    # Aggregate SubQ stats and stops from world summaries.
    subq_totals = Counter()
    stops = Counter()
    world_seconds = 0.0
    for world in worlds:
        summary = world["summary"]
        stops[str(summary.get("stop", "")).split(" [")[0][:60]] += 1
        world_seconds += float(summary.get("seconds") or 0)
        subq = summary.get("subq") or {}
        for key in ("fresh", "cached", "total_calls", "attempts", "retries",
                    "hedges"):
            subq_totals[key] += int(subq.get(key) or 0)
        subq_totals["call_seconds"] += float(subq.get("call_seconds") or 0)
    run_log = out_dir / "run_log.jsonl"
    runs = []
    wall_seconds = 0.0
    if run_log.is_file():
        for line in run_log.read_text().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            runs.append(entry)
            if entry.get("target") == target:
                wall_seconds += float(entry.get("wall_seconds") or 0)
    if wall_seconds == 0.0:
        wall_seconds = world_seconds
    kinds_selected = sel_stats["kind_counts"]
    missing_expected = [k for k in EXPECTED_ACTIVE_KINDS
                        if kinds_selected.get(k, 0) == 0]
    unproducible = {}
    for kind, note in UNPRODUCIBLE_NOTES.items():
        if kinds_selected.get(kind, 0) == 0:
            unproducible[str(kind)] = note
    for kind, name in HELD_OUT_KINDS.items():
        unproducible[str(kind)] = f"held-out kind ({name}) excluded"
    # Estimate for scaling to 600 rows from this pilot's fresh calls / wall.
    est_wall_600 = (wall_seconds * 600.0 / len(selected)
                    if selected else None)
    est_calls_600 = (subq_totals["fresh"] * 600.0 / len(selected)
                     if selected else None)
    ex_rows = choose_examples(selected, examples)
    example_out = [{
        "seed": r["seed"], "step": r["step"],
        "kind": r.get("decode_kind"), "kind_name": r.get("decode_kind_name"),
        "prompt_excerpt": prompt_excerpt(r["prompt"], r),
        "decode": r["decode"], "subq_target": r.get("label"),
        "acts_on_decode": r.get("acts_on_decode"),
        "act_reason": r.get("act_reason"),
    } for r in ex_rows]
    report = {
        "out_dir": str(out_dir),
        "worlds": len(worlds),
        "decisions": len(all_decisions),
        "kept_candidates": len(kept),
        "keep_rate": round(len(kept) / len(all_decisions), 4)
        if all_decisions else None,
        "selected": len(selected),
        "selection": sel_stats,
        "kinds_selected": {str(k): {"name": KIND_NAMES.get(k, str(k)),
                                    "count": v}
                           for k, v in kinds_selected.items()},
        "kinds_kept_candidates": dict(sorted(Counter(
            r.get("decode_kind", 0) for r in kept).items())),
        "active_none_counts": {
            "active": sum(1 for r in all_decisions
                          if r.get("decode_kind", 0) != 0),
            "none": sum(1 for r in all_decisions
                        if r.get("decode_kind", 0) == 0),
        },
        "filter_drop_reasons": dict(drop_reasons.most_common()),
        "name_check": {
            "rejected_decisions": sum(
                1 for r in all_decisions
                if r.get("name_rule_ok") is False),
            "rejected_selected": sum(
                1 for r in selected if r.get("name_rule_ok") is False),
            "rule": "every proper-name / ALL-CAPS token in goal and need "
                    "must occur in the prompt, except mechanics words",
        },
        "history_decode": {
            "rows_with_history_decode": sum(
                1 for r in selected
                if int(r.get("history_decode_lines") or 0) > 0),
            "sum_history_decode_lines": sum(
                int(r.get("history_decode_lines") or 0) for r in selected),
            "max_history_decode_lines": max(
                [int(r.get("history_decode_lines") or 0) for r in selected],
                default=0),
        },
        "switches": dict(DATA_SWITCHES),
        "missing_expected_kinds": missing_expected,
        "unproducible_kinds": unproducible,
        "subq": {
            "fresh_calls": subq_totals["fresh"],
            "cached_hits": subq_totals["cached"],
            "total_calls": subq_totals["total_calls"],
            "attempts": subq_totals["attempts"],
            "retries": subq_totals["retries"],
            "hedges": subq_totals["hedges"],
            "sum_fresh_call_seconds": round(subq_totals["call_seconds"], 2),
            "wall_seconds": round(wall_seconds, 2),
            "world_seconds_sum": round(world_seconds, 2),
        },
        "estimate_600": {
            "wall_seconds_linear": round(est_wall_600, 1)
            if est_wall_600 is not None else None,
            "fresh_calls_linear": round(est_calls_600, 1)
            if est_calls_600 is not None else None,
            "method": "linear scale from pilot selected rows and wall/calls; "
                      "resumable cache and batch parallelism can lower it",
        },
        "stops": dict(stops),
        "worlds_detail": [
            {"seed": w["seed"], "stop": w["summary"].get("stop"),
             "decisions": w["summary"].get("decisions"),
             "kept": w["summary"].get("kept"),
             "seconds": w["summary"].get("seconds"),
             "subq": w["summary"].get("subq")}
            for w in worlds
        ],
        "examples": example_out,
    }
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_rows_and_report(out_dir, selected, all_decisions, report)
    return report


def row_public(record: dict) -> dict:
    """A selected row for rows.jsonl / training files."""
    out = dict(record)
    out["id"] = f"pdec-{record['seed']}-{record['step']}"
    out["reply"] = record["raw"]
    return out


def write_rows_and_report(out_dir: Path, selected: list[dict],
                          all_decisions: list[dict], report: dict) -> None:
    rows = [row_public(r) for r in selected]
    tmp = out_dir / ".rows.jsonl.tmp"
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out_dir / "rows.jsonl")
    # Training chat format (user prompt, assistant decode line + continuation).
    with (out_dir / "train.jsonl").open("w") as train, \
            (out_dir / "meta.jsonl").open("w") as meta:
        for row in rows:
            train.write(json.dumps({"messages": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["raw"]}]},
                ensure_ascii=False) + "\n")
            m = {k: row.get(k) for k in (
                "id", "seed", "battle_gates", "worldgen_version", "switches",
                "history_decode_lines", "step", "map", "trigger", "label",
                "decode", "decode_source", "decode_truth", "decode_kind",
                "decode_kind_name", "decode_phase", "decode_valid",
                "acts_on_decode", "act_reason", "name_rule_ok",
                "name_rule_bad_tokens", "quest_progress", "quest_flags",
                "subq", "prompt_matches", "valid_first")}
            m["kind"] = "planner"
            meta.write(json.dumps(m, ensure_ascii=False) + "\n")
    # Dropped / not selected decisions.
    selected_ids = {(r["seed"], r["step"]) for r in selected}
    dropped = []
    for r in sorted(all_decisions, key=lambda r: (r["seed"], r["step"])):
        if (r["seed"], r["step"]) in selected_ids:
            continue
        reasons = list(r.get("drop_reasons") or [])
        if r.get("kept") and not reasons:
            reasons = ["not_selected_quota_or_cap"]
        dropped.append({
            "seed": r.get("seed"), "step": r.get("step"),
            "map": r.get("map"), "trigger": r.get("trigger"),
            "decode": r.get("decode"), "decode_kind": r.get("decode_kind"),
            "target": r.get("label"), "kept": bool(r.get("kept")),
            "reasons": reasons, "act_reason": r.get("act_reason"),
            "valid_first": r.get("valid_first"),
            "prompt_matches": r.get("prompt_matches"),
        })
    with (out_dir / "dropped.jsonl").open("w") as handle:
        for row in dropped:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out_dir / "report.txt").write_text(render_report_text(report))


def render_report_text(report: dict) -> str:
    lines = []
    lines.append(f"planner decode new rows: {report['out_dir']}")
    lines.append(
        f"mode target={report['selection']['target']}  worlds={report['worlds']}"
        f"  decisions={report['decisions']}  kept_candidates="
        f"{report['kept_candidates']}  keep_rate={report['keep_rate']}")
    lines.append(
        f"selected kept rows={report['selected']}  "
        f"active={report['selection']['active_selected']}  "
        f"none={report['selection']['none_selected']}  "
        f"worlds_represented={report['selection']['worlds_represented']}  "
        f"per_world_max={report['selection']['per_world_max']}")
    lines.append("")
    lines.append("kinds covered (selected rows):")
    for kind, info in sorted(report["kinds_selected"].items(),
                             key=lambda item: int(item[0])):
        lines.append(f"  kind {kind:>2} {info['name']:<28} {info['count']}")
    lines.append("")
    lines.append("kept candidates by kind: "
                 + json.dumps(report["kinds_kept_candidates"]))
    lines.append("active/none decisions: "
                 + json.dumps(report["active_none_counts"]))
    lines.append("filter drop reasons: "
                 + json.dumps(report["filter_drop_reasons"]))
    lines.append("name-check rejections: "
                 + json.dumps(report["name_check"]))
    lines.append("history decode lines in selected prompts: "
                 + json.dumps(report["history_decode"]))
    lines.append("prompt switches: " + json.dumps(report["switches"]))
    lines.append("selection drops: "
                 + json.dumps(report["selection"]["selection_drops"]))
    lines.append("missing expected kinds: "
                 + json.dumps(report["missing_expected_kinds"]))
    lines.append("unproducible kinds: "
                 + json.dumps(report["unproducible_kinds"], ensure_ascii=False))
    lines.append("")
    s = report["subq"]
    lines.append(
        f"SubQ: fresh_calls={s['fresh_calls']} cached_hits={s['cached_hits']} "
        f"total_calls={s['total_calls']} attempts={s['attempts']} "
        f"retries={s['retries']} hedges={s['hedges']}")
    lines.append(
        f"SubQ sum fresh call seconds={s['sum_fresh_call_seconds']}  "
        f"pilot wall seconds={s['wall_seconds']}  "
        f"sum world seconds={s['world_seconds_sum']}")
    e = report["estimate_600"]
    lines.append(
        f"estimate 600 rows (linear): wall_seconds={e['wall_seconds_linear']} "
        f"fresh_calls={e['fresh_calls_linear']}  ({e['method']})")
    lines.append("world stops: " + json.dumps(report["stops"]))
    lines.append("")
    lines.append("worlds:")
    for w in report["worlds_detail"]:
        lines.append(
            f"  seed {w['seed']}: stop={w['stop']} decisions={w['decisions']} "
            f"kept={w['kept']} seconds={w['seconds']} subq={w['subq']}")
    lines.append("")
    lines.append(f"decode-truth spot check ({len(report['examples'])} rows):")
    for i, ex in enumerate(report["examples"], 1):
        lines.append(
            f"--- {i}. seed {ex['seed']} step {ex['step']} "
            f"kind={ex['kind']} ({ex['kind_name']}) ---")
        lines.append("prompt excerpt:")
        lines.extend("  " + line for line in ex["prompt_excerpt"].splitlines())
        lines.append(f"decode: {ex['decode']}")
        lines.append(
            f"SubQ target: {ex['subq_target']} "
            f"(acts={ex['acts_on_decode']}, reason={ex['act_reason']})")
    return "\n".join(lines) + "\n"


# -- play driver -------------------------------------------------------------

def append_run_log(out_dir: Path, entry: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "run_log.jsonl").open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def parse_caps(text: str) -> dict[int, int]:
    caps: dict[int, int] = {}
    for part in str(text or "").split(","):
        if not part.strip():
            continue
        seed, _, value = part.partition(":")
        caps[int(seed)] = int(value)
    return caps


def play(seeds: list[int], workers: int = 4, target: int = DEFAULT_TARGET,
         batch: int = 4, max_decisions: int = DEFAULT_MAX_DECISIONS,
         out_dir: Path = OUT, caps: dict[int, int] | None = None) -> dict:
    enable_data_switches()
    out_dir = Path(out_dir)
    validate_seeds(seeds, out_dir)
    require_fixes()
    if SUBQ_BACKEND != "opencode":
        raise SystemExit(
            "refusing to run: SUBQ_BACKEND must be opencode (the free route); "
            f"got {SUBQ_BACKEND!r}")
    worlds_dir = out_dir / "worlds"
    worlds_dir.mkdir(parents=True, exist_ok=True)
    ordered = diverse_seed_order(list(seeds))
    todo = [seed for seed in ordered
            if not (worlds_dir / f"{seed}.jsonl").exists()]
    print(f"{len(seeds) - len(todo)} done, {len(todo)} to play, "
          f"target={target} workers={workers} batch={batch}", flush=True)
    started = time.monotonic()
    played_batches = []
    caps = caps or {}
    while todo:
        batch_seeds = todo[:batch]
        todo = todo[batch:]
        results = []
        if workers <= 1:
            for seed in batch_seeds:
                results.append(_play_job(
                    (seed, str(out_dir), caps.get(seed, max_decisions))))
        else:
            with cf.ProcessPoolExecutor(min(workers, len(batch_seeds))) as pool:
                futures = [pool.submit(
                    _play_job,
                    (seed, str(out_dir), caps.get(seed, max_decisions)))
                    for seed in batch_seeds]
                for future in cf.as_completed(futures):
                    results.append(future.result())
        for result in sorted(results, key=lambda r: r.get("seed", 0)):
            print(f"seed {result.get('seed')}: stop={result.get('stop')} "
                  f"decisions={result.get('decisions')} "
                  f"kept={result.get('kept')} seconds={result.get('seconds')}",
                  flush=True)
        played_batches.append([r.get("seed") for r in results])
        report = build_report(target, out_dir, write=False)
        selected = report["selected"]
        print(f"after batch: worlds={report['worlds']} "
              f"decisions={report['decisions']} "
              f"kept_candidates={report['kept_candidates']} "
              f"selected={selected}/{target}", flush=True)
        if selected >= target:
            break
    wall = round(time.monotonic() - started, 2)
    append_run_log(out_dir, {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "play", "target": target, "workers": workers,
        "batch": batch, "max_decisions": max_decisions,
        "caps": caps,
        "seeds_played": [s for batch in played_batches for s in batch],
        "batches": played_batches, "wall_seconds": wall,
    })
    report = build_report(target, out_dir, write=True)
    print(f"wrote {report['selected']} selected rows to {out_dir} "
          f"(wall {wall}s)", flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    p_play = sub.add_parser("play")
    p_play.add_argument("seeds", nargs="?", default=DEFAULT_SEEDS)
    p_play.add_argument("--workers", type=int, default=4)
    p_play.add_argument("--target", type=int, default=DEFAULT_TARGET)
    p_play.add_argument("--batch", type=int, default=4)
    p_play.add_argument("--max-decisions", type=int,
                        default=DEFAULT_MAX_DECISIONS)
    p_play.add_argument("--caps", default="",
                        help="per-seed decision caps, e.g. 7000:53,7001:31")
    p_play.add_argument("--out", type=Path, default=OUT)
    p_rep = sub.add_parser("report")
    p_rep.add_argument("--target", type=int, default=DEFAULT_TARGET)
    p_rep.add_argument("--out", type=Path, default=OUT)
    p_rep.add_argument("--examples", type=int, default=15)
    args = parser.parse_args(argv)
    if args.command == "play":
        if os.environ.get("POKELLMON_TARGET_FIXES") != "1":
            print("note: POKELLMON_TARGET_FIXES must be 1; exporting it for "
                  "this run", flush=True)
            os.environ["POKELLMON_TARGET_FIXES"] = "1"
        play(parse_seeds(args.seeds), args.workers, args.target, args.batch,
             args.max_decisions, args.out, parse_caps(args.caps))
        return 0
    if args.command == "report":
        report = build_report(args.target, args.out, args.examples, write=True)
        print(render_report_text(report))
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
