"""Checks for the planner SFT set (spike/gen_sft_planner.py export).

    .venv/bin/python spike/sft_data_check.py [--play-check]

PASS/FAIL lines, exit 1 on any FAIL:

- main_set: train.jsonl (the examples credited by outcome) is a subset of
  the full set train_all.jsonl, and each of its examples is credited.
- format (full set): every example is one user message (the harness prompt, system
  block included, as LLMPolicy._chat sends it) and one assistant reply;
  meta lines align; no prompt twice; at most PER_WORLD_CAP per world; the
  reply's first label passes the key's veto (sim_key.acceptable).
- system_text: every prompt starts with the real planner system block
  (``prompts.planner_system()``, "Pokemon FireRed" by design ruling 5).
- no_real_names: outside that block, no FireRed/Emerald place or person
  name, no real route number, no game title or region name, in any user or
  assistant message (word lists below).
- no_held_out_species: no Emerald-only species name in any message.
- not_eval_v2: no prompt equals an eval v2 prompt (any variant) and no
  example's map is a real map.
- provider_retry: the shared retry rule (provider_retry.retry) retries a
  fake call that fails N times and then succeeds, waits the documented
  backoff, and gives up with ProviderFailed after its attempts.
- key_does_not_perturb (--play-check): one world played by a fixed planner
  with and without the key gives the same prompts and the same end.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokellmon.data import HELD_OUT_SPECIES, ITEMS, MOVES, SPECIES  # noqa: E402
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.prompts import planner_system  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL_POINTS = ROOT / "states" / "eval" / "v2_points.jsonl"
ENGLISH = Path("/usr/share/dict/words")
SYSTEM_TEXT = "\n".join(planner_system())
# Real proper nouns that are also English words, so the dictionary filter
# below would drop them; matched in any case.
FAMOUS = {"oak", "brock", "misty", "pallet", "viridian", "pewter",
          "cerulean", "vermilion", "lavender", "celadon", "fuchsia",
          "saffron", "cinnabar", "indigo", "kanto", "hoenn", "johto",
          "littleroot", "oldale", "petalburg", "rustboro", "dewford",
          "slateport", "mauville", "verdanturf", "fallarbor", "lavaridge",
          "fortree", "lilycove", "mossdeep", "sootopolis", "pacifidlog",
          "roxanne", "giovanni", "sevii", "firered", "leafgreen"}
TITLES = re.compile(r"\b(Fire ?Red|Leaf ?Green|Emerald|Ruby|Sapphire)\b",
                    re.IGNORECASE)
ROUTE = re.compile(r"\bRoute (\d+)\b", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z][A-Za-z'.]*[A-Za-z]|[A-Za-z]")
# Real character names that are also English words, flagged only in
# capitals (as the game writes names); "RED" is left out (colour words).
# The pret trainer names that are English words are added in vocabulary().
CAPS_NAMES = {"bill", "may", "blue", "daisy", "lance", "steven", "norman",
              "wallace", "juan", "tate", "surge", "erika", "birch", "gary",
              "brawly", "wattson", "flannery", "winona", "liza", "sabrina",
              "koga", "blaine", "agatha", "bruno", "lorelei"}
# Names also flagged in title case, wherever they appear: not common words
# at a sentence start or elsewhere in a planner's text.
TITLE_NAMES = {"bill", "daisy", "lance", "steven", "norman", "wallace",
               "juan", "tate", "erika", "birch", "gary", "brawly", "wattson",
               "flannery", "winona", "liza", "sabrina", "koga", "blaine",
               "agatha", "bruno", "lorelei"}
# Names that are also everyday words ("May I ...", "a blue door", "a surge"):
# flagged in title case only where a name is plausible: after a role word
# ("rival Blue", "Gym Leader Surge", "called May"), as a possessive ("May's",
# "Blue's") or before an apostrophe-less verb of speech or battle ("Blue
# says", "May wants"). A modal "May" is followed by a pronoun or a verb and
# is never any of these. In capitals they are caught by CAPS_NAMES.
AMBIGUOUS_NAMES = ("may", "blue", "surge")
NAME_CONTEXT = re.compile(
    r"(?:\b(?:rival|leader|trainer|champion|professor|prof|named|called|"
    r"against|beat|defeat|versus|vs|with)\.?[:,]?\s+(?P<after>{names})\b)"
    r"|(?:\b(?P<own>{names})(?:'s\b|\s+(?:says|said|wants|asks|asked|tells|"
    r"told|gives|gave|battles|challenges|is\b|was\b|has\b|had\b|will\b)))"
    .format(names="|".join(AMBIGUOUS_NAMES)), re.IGNORECASE)
# Real multi-word places and groups that the single-word lists miss because
# their words are English ("Mt. Moon", "Rock Tunnel", "Elite Four").
# Matched case-insensitively with "." and "'" removed. The map phrases come
# from pret's map_groups.json (phrases()); these are group and character
# names that are not map names: the trainer classes TRAINER_CLASS_AQUA_*,
# MAGMA_*, ELITE_FOUR and the "LT. SURGE" trainer name in pret's
# trainers.h, Team Rocket (the RocketHideout maps) and the League.
EXTRA_PHRASES = {"team rocket", "team aqua", "team magma", "team galactic",
                 "elite four", "lt surge", "pokemon league",
                 "pokemon tower", "indigo plateau", "hall of fame",
                 "game freak"}
# Words that carry no name in a place phrase: a map phrase is flagged only
# when it has at least one word outside this set ("Pokemon Center" is every
# world's, "Rock Tunnel" and "Pokemon Tower" are not).
GENERIC_PHRASE_WORDS = {"town", "city", "route", "house", "gym", "pokemon",
                        "center", "mart", "school", "museum", "players",
                        "room", "island", "one", "two", "three", "four",
                        "five", "six", "seven", "north", "south", "east",
                        "west", "gate", "entrance", "exit", "exterior",
                        "elevator", "lab", "building"}
TITLES = re.compile(r"\b(Fire ?Red|Leaf ?Green|Emerald|Ruby|Sapphire)\b",
                    re.IGNORECASE)
ROUTE = re.compile(r"\bRoute (\d+)\b", re.IGNORECASE)
WORD = re.compile(r"[A-Za-z][A-Za-z'.]*[A-Za-z]|[A-Za-z]")
# Real character names that are also English words, flagged only in
# capitals (as the game writes names); "RED" is left out (colour words).
# The pret trainer names that are English words are added in vocabulary().
CAPS_NAMES = {"bill", "may", "blue", "daisy", "lance", "steven", "norman",
              "wallace", "juan", "tate", "surge", "erika", "birch", "gary",
              "brawly", "wattson", "flannery", "winona", "liza", "sabrina",
              "koga", "blaine", "agatha", "bruno", "lorelei"}
# Names also flagged in title case, wherever they appear: not common words
# at a sentence start or elsewhere in a planner's text.
TITLE_NAMES = {"bill", "daisy", "lance", "steven", "norman", "wallace",
               "juan", "tate", "erika", "birch", "gary", "brawly", "wattson",
               "flannery", "winona", "liza", "sabrina", "koga", "blaine",
               "agatha", "bruno", "lorelei"}
# Names that are also everyday words ("May I ...", "a blue door", "a surge"):
# flagged in title case only where a name is plausible: after a role word
# ("rival Blue", "Gym Leader Surge", "called May"), as a possessive ("May's",
# "Blue's") or before an apostrophe-less verb of speech or battle ("Blue
# says", "May wants"). A modal "May" is followed by a pronoun or a verb and
# is never any of these. In capitals they are caught by CAPS_NAMES.
AMBIGUOUS_NAMES = ("may", "blue", "surge")
NAME_CONTEXT = re.compile(
    r"(?:\b(?:rival|leader|trainer|champion|professor|prof|named|called|"
    r"against|beat|defeat|versus|vs|with)\.?[:,]?\s+(?P<after>{names})\b)"
    r"|(?:\b(?P<own>{names})(?:'s\b|\s+(?:says|said|wants|asks|asked|tells|"
    r"told|gives|gave|battles|challenges|is\b|was\b|has\b|had\b|will\b)))"
    .format(names="|".join(AMBIGUOUS_NAMES)), re.IGNORECASE)
# Real multi-word places and groups that the single-word lists miss because
# their words are English ("Mt. Moon", "Rock Tunnel", "Elite Four").
# Matched case-insensitively with "." and "'" removed. The map phrases come
# from pret's map_groups.json (phrases()); these are group and character
# names that are not map names or are not in the generated trainer data.
EXTRA_PHRASES = {"team rocket", "team aqua", "team magma", "team galactic",
                 "elite four", "lt surge", "pokemon league",
                 "pokemon tower", "indigo plateau", "hall of fame",
                 "game freak"}
# Words that make a phrase generic (a world can have any of them).
GENERIC_PHRASE_WORDS = {"town", "city", "route", "house", "gym", "pokemon",
                        "center", "mart", "school", "museum", "player's",
                        "players", "1f", "2f", "3f", "room", "island",
                        "one", "two", "three", "four", "five", "six",
                        "seven", "north", "south", "east", "west", "gate",
                        "entrance", "exit", "exterior", "elevator", "lab",
                        "shop", "tunnel", "cave", "forest", "road", "path"}


def _words(name: str) -> set[str]:
    return {part for part in re.split(r"[ .'\-&/]+", name.lower()) if part}


def vocabulary() -> tuple[set[str], set[str]]:
    """(strict, caps): strict words are flagged in any case; caps words only
    written in capitals, as the game writes people's names."""
    from pokellmon.mask import Mask
    from sim_world_check import GENERIC_WORDS, all_real_words
    proper = set(all_real_words()) | set(Mask(0).vocabulary())
    for key, data in MAPS.items():
        if key[0] < 100:
            proper |= _words(data["name"])
    game_words = set()
    for table in (SPECIES, ITEMS, MOVES):
        for info in table.values():
            name = info["name"] if isinstance(info, dict) else str(info)
            game_words |= _words(name) | {name.lower()}
    proper -= game_words | GENERIC_WORDS
    proper = {word for word in proper if " " not in word and len(word) >= 3}
    english = ({line.strip() for line in ENGLISH.open()
                if line.strip().islower()} if ENGLISH.exists() else set())

    def is_english(word: str) -> bool:
        return (word in english or word.removesuffix("s") in english
                or word.removesuffix("es") in english)

    strict = {word for word in proper if not is_english(word)} | FAMOUS
    # Trainer names that are English words ("CHIP", "BILLY"): in capitals.
    from sim_world_check import PRET
    names = set()
    for name in re.findall(r'trainerName = _\("([^"]*)"\)',
                           (PRET / "ref/src/data/trainers.h").read_text()):
        names |= {part.lower() for part in re.split(r"[ &.]+", name)
                  if len(part) >= 3 and part.isalpha()}
    return strict, set(CAPS_NAMES) | (names - strict)


def squash(text: str) -> str:
    """Lower case without "." and "'", single spaces: "Mt. Moon" and
    "Diglett's Cave" compare as "mt moon" and "digletts cave"."""
    return " ".join(re.sub(r"[.']", "", text.lower()).split())


def phrases() -> set[str]:
    """Squashed real multi-word names: FireRed map names split from pret's
    map_groups.json (floors and rooms dropped, generic-only phrases
    dropped) and EXTRA_PHRASES."""
    from sim_world_check import PRET
    found = set(EXTRA_PHRASES)
    groups = json.loads((PRET / "map_groups.json").read_text())
    for group in groups["group_order"]:
        for name in groups[group]:
            words = re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|\d+",
                               name.split("_")[0])
            phrase = squash(" ".join(word for word in words
                                     if not word.isdigit()))
            if len(phrase.split()) >= 2 and \
                    set(phrase.split()) - GENERIC_PHRASE_WORDS:
                found.add(phrase)
    return found


def real_map_names() -> list[str]:
    """Real map names with a word that is not generic (not the home)."""
    from sim_world_check import GENERIC_WORDS
    from pokellmon.sim.worldgen import HOME_NAME
    names = []
    for key, data in MAPS.items():
        name = data["name"]
        if key[0] >= 100 or name == HOME_NAME:
            continue
        if _words(name) - GENERIC_WORDS - {"2f", "1f", "mart", "house"}:
            names.append(name)
    return sorted(set(names))


class Scanner:
    def __init__(self) -> None:
        self.strict, self.caps = vocabulary()
        self.phrases = [re.compile(rf"\b{re.escape(phrase)}\b")
                        for phrase in sorted(phrases())]
        self.maps = [re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
                     for name in real_map_names()]
        held = {SPECIES[number]["name"] for number in HELD_OUT_SPECIES
                if number in SPECIES}
        self.held_out = re.compile(
            r"\b(" + "|".join(sorted(map(re.escape, held), key=len,
                                     reverse=True)) + r")\b", re.IGNORECASE)

    def names(self, text: str) -> list[str]:
        hits = []
        for pattern in self.maps:
            hits += [f"map:{m.group(0)}" for m in pattern.finditer(text)]
        squashed = squash(text)
        for pattern in self.phrases:
            hits += [f"phrase:{m.group(0)}" for m in pattern.finditer(squashed)]
        for match in NAME_CONTEXT.finditer(text):
            token = match.group("after") or match.group("own")
            start = match.start("after") if match.group("after") else \
                match.start("own")
            if text[start].isupper():
                hits.append(f"name:{text[start:start + len(token)]}")
        for match in ROUTE.finditer(text):
            number = int(match.group(1))
            if number <= 46 or 101 <= number <= 134:
                hits.append(f"route:{match.group(0)}")
        hits += [f"title:{m.group(0)}" for m in TITLES.finditer(text)]
        for word in WORD.findall(text):
            low = word.lower().strip(".'")
            if low.endswith("'s"):
                low = low[:-2]
            if low in self.strict:
                hits.append(f"word:{word}")
            elif word.isupper() and low in self.caps:
                hits.append(f"caps:{word}")
            elif word[0].isupper() and not word.isupper() \
                    and low in TITLE_NAMES:
                hits.append(f"titlecase:{word}")
        return hits

    def species(self, text: str) -> list[str]:
        return [m.group(0) for m in self.held_out.finditer(text)]


def prompt_without_system(prompt: str) -> str:
    """``prompt`` after its system block.

    The exact SYSTEM_TEXT when it is there; otherwise, for a full prompt
    (it starts with the prompt_version line), the system block is everything
    before the first "== ... ==" section. A prompt switch (facts_not_verdicts,
    show_status, ...) changes the system text, and the block still names
    "Pokemon FireRed" by design, so it must not be scanned. A body without the
    system block is returned as is.
    """
    if prompt.startswith(SYSTEM_TEXT):
        return prompt[len(SYSTEM_TEXT):]
    if prompt.startswith("prompt_version "):
        marker = prompt.find("\n\n== ")
        if marker >= 0:
            return prompt[marker + 2:]
    return prompt


def contamination(scanner: Scanner, prompt: str, reply: str) -> list[str]:
    """Every real-name hit in an example, outside the system block."""
    body = prompt_without_system(prompt)
    return ([f"user {hit}" for hit in scanner.names(body)]
            + [f"assistant {hit}" for hit in scanner.names(reply)]
            + [f"user species:{hit}" for hit in scanner.species(body)]
            + [f"assistant species:{hit}" for hit in scanner.species(reply)])


class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str = "") -> None:
        self.ok = self.ok and good
        print(f"{label:24} {'PASS' if good else 'FAIL'} {detail}")


def eval_prompts() -> set[str]:
    hashes = set()
    if EVAL_POINTS.exists():
        for line in EVAL_POINTS.read_text().splitlines():
            point = json.loads(line)
            for variant in point["variants"].values():
                hashes.add(hashlib.sha256(variant["prompt"].encode())
                           .hexdigest())
    return hashes


def retry_check(check: Check) -> None:
    """The shared provider retry: N failures then a success, the documented
    waits, and a give-up after its attempts."""
    from provider_retry import ATTEMPTS, BACKOFF, ProviderFailed, retry

    failures = 3
    calls, waits, errors = [], [], []

    def flaky():
        calls.append(len(calls))
        if len(calls) <= failures:
            raise RuntimeError("provider down")
        return "reply"

    result = retry(flaky, sleep=waits.append, on_error=errors.append)
    good = (result == "reply" and len(calls) == failures + 1
            and waits == list(BACKOFF[:failures])
            and errors == ["RuntimeError: provider down"] * failures)
    check.add("provider_retry", good,
              f"{len(calls)} calls for {failures} failures, waits {waits}, "
              f"errors {len(errors)}")

    def always():
        raise RuntimeError("still down")

    tried = []
    try:
        retry(always, sleep=lambda _s: tried.append(1))
    except ProviderFailed:
        gave_up = len(tried) == ATTEMPTS - 1
    else:
        gave_up = False
    check.add("provider_retry gives up", gave_up,
              f"ProviderFailed after {len(tried) + 1} attempts")


def play_check(check: Check) -> None:
    """The key's rollouts share the world object with the game being
    played; playing with and without them must give the same game."""
    import re as _re
    import shutil
    import tempfile
    import gen_sft_planner as gen

    def fixed(prompt: str, role: str, thinking: bool) -> str:
        block = prompt.split("== CHECKLIST ==", 1)[1].split("\n== ", 1)[0]
        labels = _re.findall(r"^(\S+)\s", block.strip(), _re.M)
        return f'Next.\nset_target("{labels[len(prompt) % len(labels)]}")'

    results = []
    for keyed in (True, False):
        folder = Path(tempfile.mkdtemp(prefix="sftcheck_"))
        try:
            summary = gen.play_seed(1001, call=fixed, max_decisions=8,
                                    out_dir=folder, log=lambda _: None,
                                    key_decisions=keyed)
            rows = [json.loads(line) for line in
                    (folder / "1001.jsonl").read_text().splitlines()]
        finally:
            shutil.rmtree(folder)
        prompts = [row["prompt"] for row in rows if row["kind"] == "decision"]
        results.append((prompts, summary["steps"], summary["stop"]))
    same = results[0] == results[1]
    check.add("key_does_not_perturb", same,
              f"{len(results[0][0])} prompts, steps {results[0][1]} vs "
              f"{results[1][1]}")


def main() -> int:
    import gen_sft_planner as gen
    check = Check()
    retry_check(check)
    if "--play-check" in sys.argv:
        play_check(check)
    if not gen.TRAIN_ALL.exists():
        check.add("format", False, f"{gen.TRAIN_ALL} missing: run export")
        return 1
    # Everything below checks the full set, which contains the main one.
    examples = [json.loads(line)
                for line in gen.TRAIN_ALL.read_text().splitlines()]
    metas = [json.loads(line)
             for line in gen.TRAIN_ALL_META.read_text().splitlines()]
    main_prompts = [json.loads(line)["messages"][0]["content"]
                    for line in gen.TRAIN.read_text().splitlines()]
    main_metas = [json.loads(line)
                  for line in gen.TRAIN_META.read_text().splitlines()]
    errors = []
    if len(examples) != len(metas):
        errors.append("meta lines do not align")
    prompts = [ex["messages"][0]["content"] for ex in examples]
    if len(set(prompts)) != len(prompts):
        errors.append("a prompt appears twice")
    per_world = Counter(meta["seed"] for meta in metas)
    if per_world and max(per_world.values()) > gen.PER_WORLD_CAP:
        errors.append(f"a world has {max(per_world.values())} examples")
    for ex, meta in zip(examples, metas):
        roles = [message["role"] for message in ex["messages"]]
        if roles != ["user", "assistant"]:
            errors.append(f"roles {roles}")
        label = gen.first_label(ex["messages"][1]["content"])
        if label not in meta["acceptable"]:
            errors.append(f"seed {meta['seed']} step {meta['step']}: "
                          f"{label} not acceptable")
    check.add("format", not errors,
              f"{len(examples)} examples, {len(per_world)} worlds"
              + (f"; {errors[:3]}" if errors else ""))
    uncredited = [m for m in main_metas if not m["credited"]]
    check.add("main_set", len(main_prompts) == len(main_metas)
              and not uncredited
              and set(main_prompts) <= set(prompts),
              f"{len(main_prompts)} credited examples ({len(uncredited)} "
              f"not), all in the full set of {len(prompts)}")
    no_system = sum(not p.startswith(SYSTEM_TEXT) for p in prompts)
    in_body = sum("firered" in p[len(SYSTEM_TEXT):].lower().replace(" ", "")
                  for p in prompts)
    check.add("system_text", not no_system and not in_body,
              f"{no_system} without the real system block, {in_body} with "
              "FireRed outside it")
    scanner = Scanner()
    # Controls: each kind of leak is caught; the system block alone is not.
    planted = contamination(
        scanner, SYSTEM_TEXT + "\nLocation: Pallet Town (3, 4)\nBROCK said hi",
        'note("Route 1 leads to Viridian; OAK has a TREECKO")')
    clean = contamination(scanner, SYSTEM_TEXT + "\nLocation: Mistead Town",
                          'set_target("D1")')
    kinds = {hit.split(":")[0].split()[-1] for hit in planted}
    # Each kind alone, as a planner would write it. Every one must be caught.
    leaks = ["Team Rocket", "Team Aqua", "Team Magma", "Mt. Moon",
             "Diglett's Cave", "Rock Tunnel", "Pokemon Tower", "Lt. Surge",
             "Silph Co", "Victory Road", "Elite Four", "TEAM MAGMA",
             "the rival Blue", "Blue's team", "BLUE", "MAY", "May's mom",
             "called May", "Gym Leader Surge", "BILL", "Bill", "Lance",
             "Daisy", "CHIP"]
    missed = [text for text in leaks if not contamination(
        scanner, SYSTEM_TEXT + "\nLocation: Mistead Town", f"Plan: {text}")]
    # Ordinary text with the same words must pass.
    common = ["May I pass? You may go.", "a blue door", "the Pokemon Center",
              "rock and a tunnel", "Pokemon Center 2F", "surge of power",
              "The elite guard", "Route 100 house", "chip in",
              "four elite guards"]
    flagged = [text for text in common if contamination(
        scanner, SYSTEM_TEXT + "\nLocation: Mistead Town", f"Plan: {text}")]
    check.add("controls", kinds >= {"map", "route", "word", "species"}
              and not clean and not missed and not flagged,
              f"planted {len(planted)} hits {sorted(kinds)}, clean "
              f"{len(clean)}; {len(leaks) - len(missed)}/{len(leaks)} leaks "
              f"caught (missed {missed}); common words flagged {flagged}")
    names, species = Counter(), Counter()
    for ex in examples:
        for hit in contamination(scanner, ex["messages"][0]["content"],
                                 ex["messages"][1]["content"]):
            (species if "species:" in hit else names)[hit] += 1
    check.add("no_real_names", not names,
              f"{sum(names.values())} hits {dict(names.most_common(10))}")
    check.add("no_held_out_species", not species,
              f"{sum(species.values())} hits {dict(species.most_common(10))}")
    evals = eval_prompts()

    def overlapping(texts: list[str]) -> int:
        return sum(hashlib.sha256(text.encode()).hexdigest() in evals
                   for text in texts)

    real = {data["name"] for key, data in MAPS.items() if key[0] < 100}
    from pokellmon.sim.worldgen import HOME_NAME

    def on_real_map(maps: list[str]) -> list[str]:
        return [name for name in maps if name in real and name != HOME_NAME]

    overlap = overlapping(prompts)
    on_real = on_real_map([meta["map"] for meta in metas])
    # Positive control: an eval prompt and a real map are each detected.
    first_eval = next(iter(
        json.loads(EVAL_POINTS.read_text().splitlines()[0])["variants"]
        .values()))["prompt"] if evals else ""
    detects = overlapping([first_eval]) == 1 and on_real_map(["Pewter Gym"])
    check.add("not_eval_v2", bool(evals) and detects and not overlap
              and not on_real,
              f"{len(evals)} eval prompts compared, {overlap} equal; "
              f"{len(on_real)} examples on a real map; control "
              f"{'detects' if detects else 'MISSES'} a planted eval prompt "
              "and real map")
    print("ALL PASS" if check.ok else "FAILURES")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
