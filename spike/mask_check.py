"""Verify the masking layer on the outcome-table snapshots.

Every planner snapshot under states/tables/*/snap is re-rendered with the
current harness, unmasked and masked, and checked:

1. masked off is the runner's own prompt, byte for byte, and the live path
   (observation, prompts, runner) never imports the mask;
2. the leak scan finds FireRed names in the unmasked prompts (red) and none in
   the masked planner and executor prompts (green): whole names, real route
   numbers, the game's title and names cut at a truncation;
3. the same seed gives the same mapping and prompt; another seed does not;
4. labels round-trip: each logged reply, masked then unmasked, is itself, and
   each masked CHECKLIST label unmasks to the real label on the same line;
5. every block keeps its line count, so CHECKLIST lists the same targets;
6. no invented name occurs in any unmasked prompt (un-mapping is unambiguous),
   generic words are kept and the system block changes only in the title;
7. every label seen is inside the mask's permutation.

    .venv/bin/python spike/mask_check.py
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.mask import (COORD, CUT_ELLIPSIS, CUT_QUOTES,  # noqa: E402
                            GRID_ROW, LABEL, SIDE_LABEL, Mask)
from pokellmon.world import WINDOW_WIDTH  # noqa: E402
from pokellmon.runner import Runner  # noqa: E402
from pokellmon.state import read_state  # noqa: E402
from outcome_table import (ROM, STATES, TABLES, Captured,  # noqa: E402
                           CapturePlanner, replay_config, snapshot_prompt)

SEED = 7
OTHER_SEEDS = (0, 1, 2, 3, 4)
LIVE_MODULES = ("observation.py", "prompts.py", "runner.py")
GENERIC = ("door", "sign", "house", "center", "mart", "person", "area",
           "edge", "Pokemon", "POKéMON")
REAL_ROUTE = re.compile(r"\bRoute\s+([1-9]|1\d|2[0-5])\b", re.IGNORECASE)


def blocks(prompt: str) -> list[str]:
    return re.split(r"\n\n(?===)", prompt)


def checklist(prompt: str) -> list[str]:
    block = next((block for block in blocks(prompt)
                  if block.startswith("== CHECKLIST ==")), "")
    return block.splitlines()[1:]


@lru_cache(maxsize=None)
def scanner(vocabulary: tuple[str, ...]) -> re.Pattern:
    """Written apart from the mask's own pattern: any whole vocabulary word."""
    body = "|".join(re.escape(key) for key in
                    sorted(vocabulary, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9é])(?:{body})s?(?![A-Za-z0-9é])",
                      re.IGNORECASE)


def leaks(prompt: str, mask: Mask) -> list[str]:
    """FireRed names in a prompt, by the mask's own vocabulary."""
    vocabulary = tuple(mask.vocabulary())
    found = [word for word in scanner(vocabulary).findall(prompt)
             if not (word.islower() and " " not in word)]
    found += [match.group(0) for match in REAL_ROUTE.finditer(prompt)]
    found += re.findall(r"FireRed", prompt)
    cuts = [match.group(2) for quote in CUT_QUOTES
            for match in quote.finditer(prompt)]
    cuts += [match.group(0) for match in CUT_ELLIPSIS.finditer(prompt)]
    for cut in cuts:
        tail = re.search(r"(?<![A-Za-zé'])([A-Z][A-Za-zé]+)(?:\.\.\.\"|…)?$", cut)
        fragment = tail.group(1).casefold() if tail else ""
        firsts = {key.split()[0] for key in vocabulary}
        invented = {word.casefold() for word in mask.names.values()}
        if fragment and fragment not in {*vocabulary, *firsts} and any(
                len(first) > len(fragment) and first.startswith(fragment)
                for first in firsts) and not any(
                word.startswith(fragment) for word in invented):
            found.append(f"cut:{tail.group(1)}")
    return found


@lru_cache(maxsize=None)
def cached_mask(seed: int, player: str, rival: str,
                mirror: bool = False) -> Mask:
    return Mask(seed, player=player, rival=rival, mirror=mirror)


def grid_misses(prompt: str) -> tuple[int, int]:
    """CHECKLIST signs and doors inside the local map, and how many of them
    the grid does not show at their coordinates."""
    head = re.search(r"^map .* pos \((-?\d+), (-?\d+)\)", prompt, re.MULTILINE)
    rows = {int(line.split()[0]): line.split()[1:]
            for line in prompt.splitlines()
            if GRID_ROW.fullmatch(line) and len(line.split()) == WINDOW_WIDTH + 1}
    cells = rows.get(int(head[2])) if head else None
    if not cells or "P" not in cells:
        return 0, 0
    first = int(head[1]) - cells.index("P")
    points = [re.match(r"([SD])\d+\s+(?:sign|door)\s+\((-?\d+),(-?\d+)\)",
                       line) for line in checklist(prompt)]
    # A sign and a door can share a tile (Viridian (36,10)); the grid draws one.
    kinds: dict[tuple[str, str], set[str]] = {}
    for point in filter(None, points):
        kinds.setdefault(point.group(2, 3), set()).add(point[1])
    checked = missed = 0
    for point in filter(None, points):
        row = rows.get(int(point[3]))
        if row and 0 <= int(point[2]) - first < len(row):
            checked += 1
            missed += row[int(point[2]) - first] not in (
                *kinds[point.group(2, 3)], "*", "P", "N")
    return checked, missed


def mirror_marks(text: str) -> list:
    """What mirroring changes in a reply: labels, coordinates, sides."""
    return [LABEL.findall(text), COORD.findall(text),
            SIDE_LABEL.findall(text), re.findall(r"(?i)east|west", text)]


def capture(emu: Emu, stem: Path):
    """The planner observation, trigger, prompt and state of a snapshot."""
    runner = Runner(emu, CapturePlanner(""), replay_config(0))
    runner.load_memory(stem)
    try:
        runner._step_once()
    except Captured as caught:
        return (caught.args[0], runner.policy.planner_trigger,
                runner.policy.planner_prompt, read_state(emu))
    except StopIteration:
        pass
    return None


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    stems = sorted(path.with_name(path.name.removesuffix("_prompt.json"))
                   for path in TABLES.glob("*/snap/step_*_prompt.json"))
    ok = True

    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}"
              + (f"  ({detail})" if detail else ""))

    live = [name for name in LIVE_MODULES
            if re.search(r"\bmask\b", (ROOT / "src/pokellmon" / name)
                         .read_text())]
    report("live path never imports the mask", not live, ", ".join(live))

    off_same = red = green = rounds = round_ok = text_ok = lines_same = 0
    renumbered = 0
    mirror_green = mirror_lines = mirror_round = mirror_labels = 0
    grid_checked = grid_missed = red_grid = 0
    label_lines = range_ok = invented_clear = generic_same = system_ok = 0
    skipped, red_words, green_words, failures = [], set(), [], []
    text_misses: list[str] = []
    for stem in stems:
        captured = capture(emu, stem)
        if captured is None:
            skipped.append(f"{stem.parent.parent.name}/{stem.name}")
            continue
        obs, trigger, runner_prompt, state = captured
        logged = json.loads(stem.with_name(f"{stem.name}_prompt.json")
                            .read_text())
        names = (state.get("player_name", ""), state.get("rival_name", ""))
        mask = cached_mask(SEED, *names)
        plain = obs.render_planner(trigger).text
        off = mask.observation(obs)
        off.mask = None
        if (plain == runner_prompt
                and off.render_planner(trigger).text == plain
                and off.render().text == obs.render().text):
            off_same += 1
        masked = mask.observation(obs).render_planner(trigger).text
        executor = mask.observation(obs).render().text
        found = leaks(plain, mask)
        red += bool(found)
        red_words.update(found)
        found = leaks(masked, mask) + leaks(executor, mask)
        green += not found
        if found:
            green_words.append(f"{stem.name}: {sorted(set(found))[:6]}")
        raw = logged.get("raw") or ""
        if raw:
            rounds += 1
            back = mask.unmask_reply(mask.text(raw))
            renumbered += LABEL.findall(mask.text(raw)) != LABEL.findall(raw)
            if LABEL.findall(back) == LABEL.findall(raw):
                round_ok += 1
            else:
                failures.append(f"labels {stem.name}: {raw[-80:]!r}")
            if back == raw:
                text_ok += 1
            else:
                text_misses.append(next(
                    f"{old}->{new}" for old, new in
                    zip(raw.split(), back.split()) if old != new))
        real_lines, masked_lines = checklist(plain), checklist(masked)
        if [len(block.splitlines()) for block in blocks(plain)] == \
                [len(block.splitlines()) for block in blocks(masked)]:
            lines_same += 1
        if len(real_lines) == len(masked_lines) and all(
                mask.unmask_reply(new.split()[0]) == old.split()[0]
                for old, new in zip(real_lines, masked_lines)):
            label_lines += 1
        range_ok += all(match.group(0) in mask.labels
                        for match in LABEL.finditer(plain))
        invented = {word.casefold() for seed in (SEED, *OTHER_SEEDS)
                    for word in cached_mask(seed, *names).names.values()}
        words = set(re.findall(r"[a-zé]+", plain.casefold()))
        invented_clear += not (invented & words)
        generic_same += all(
            len(re.findall(rf"\b{word}\b", plain))
            == len(re.findall(rf"\b{word}\b", masked)) for word in GENERIC)
        system_ok += (blocks(masked)[0]
                      == blocks(plain)[0].replace("Pokemon FireRed",
                                                  "a Pokemon game"))
        # Step 3: the same snapshot mirrored east-west.
        mirror = cached_mask(SEED, *names, mirror=True)
        mirrored = mirror.observation(obs).render_planner(trigger).text
        mirror_green += not (leaks(mirrored, mask) + leaks(
            mirror.observation(obs).render().text, mask))
        system_ok += (blocks(mirrored)[0] == blocks(masked)[0])
        mirror_lines += ([len(block.splitlines()) for block in blocks(plain)]
                         == [len(block.splitlines())
                             for block in blocks(mirrored)])
        mirror_round += (not raw or mirror_marks(
            mirror.unmask_reply(mirror.text(raw))) == mirror_marks(raw))
        flipped = checklist(mirrored)
        mirror_labels += len(real_lines) == len(flipped) and all(
            mirror.unmask_reply(new.split()[0]) == old.split()[0]
            for old, new in zip(real_lines, flipped))
        checked, missed = grid_misses(mirrored)
        grid_checked += checked
        grid_missed += missed
        # Coordinates mirrored without the grid must disagree with it.
        red_grid += grid_misses(mirror._flip(plain))[1] > 0
    count = len(stems) - len(skipped)
    print(f"{count} snapshots rendered; skipped (queued plan step, no planner "
          f"call): {skipped or 'none'}")
    report("masked off is the runner's prompt (planner and executor)",
           off_same == count, f"{off_same}/{count}")
    report("red: the leak scan finds FireRed names unmasked", red == count,
           f"{red}/{count}; e.g. {sorted(red_words)[:12]}")
    cut = sorted(word for word in red_words if word.startswith("cut:"))
    report("red: the scan finds names cut at a truncation unmasked",
           bool(cut), ", ".join(cut))
    report("green: no FireRed name in masked planner and executor prompts",
           green == count, f"{green}/{count} " + "; ".join(green_words[:5]))
    first = snapshot_prompt(emu, stems[-1], SEED)
    again = snapshot_prompt(emu, stems[-1], SEED)
    other = snapshot_prompt(emu, stems[-1], SEED + 1)
    report("same seed, same mapping and prompt",
           first[1].to_dict() == again[1].to_dict() and first[0] == again[0])
    report("another seed, another mapping and prompt",
           first[1].to_dict() != other[1].to_dict() and first[0] != other[0])
    report("labels of logged replies round-trip through mask and unmask",
           round_ok == rounds and renumbered > 0,
           f"{round_ok}/{rounds}, {renumbered} renumbered by the mask "
           + "; ".join(failures[:3]))
    print(f"info  whole reply text round-trips {text_ok}/{rounds}; misses "
          f"(an alias or a typed accent): {text_misses}")
    report("masked CHECKLIST labels unmask to the real labels, line by line",
           label_lines == count, f"{label_lines}/{count}")
    report("every block keeps its line count (same targets listed)",
           lines_same == count, f"{lines_same}/{count}")
    report("no invented name (seeds 0-4, 7) in an unmasked prompt",
           invented_clear == count, f"{invented_clear}/{count}")
    report("generic words kept", generic_same == count,
           f"{generic_same}/{count}")
    report("system block changes only in the game's title (also mirrored)",
           system_ok == 2 * count, f"{system_ok}/{2 * count}")
    report("every label seen is in the permutation", range_ok == count,
           f"{range_ok}/{count}")
    print("step 3, mirrored east-west:")
    report("green: no FireRed name in mirrored planner and executor prompts",
           mirror_green == count, f"{mirror_green}/{count}")
    report("mirrored blocks keep their line counts", mirror_lines == count,
           f"{mirror_lines}/{count}")
    report("mirrored replies round-trip (labels, coordinates, sides)",
           mirror_round == count, f"{mirror_round}/{count}")
    report("mirrored CHECKLIST labels unmask to the real labels, line by line",
           mirror_labels == count, f"{mirror_labels}/{count}")
    report("red: mirrored coordinates on the unmirrored grid disagree",
           red_grid > 0, f"{red_grid}/{count} snapshots")
    report("green: the mirrored grid shows each sign and door at its "
           "mirrored coordinates", grid_checked > 0 and grid_missed == 0,
           f"{grid_checked - grid_missed}/{grid_checked} points")
    reply = 'walk_to(12, 27)\nexplore("left")\nset_target("XE", "EW", "D3")'
    report("a mirrored reply un-maps to the real one",
           mirror.unmask_reply(mirror.text(reply)) == reply
           and mirror.text(reply) != reply, repr(mirror.text(reply)))
    print("mask:", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
