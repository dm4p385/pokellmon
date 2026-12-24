"""Masking layer: the same prompt with FireRed's names and labels changed.

A ``Mask`` built from a seed renames FireRed proper nouns (places, people,
species, items, route numbers) to invented words and renumbers the D/N/S
labels by one seeded permutation per kind, shared by every map (the thread,
TARGET HISTORY and RECENT cite other maps' labels with no map beside them).
Generic words (door, sign, house, center, mart, Pokemon) stay, so the task is
still solvable. ``unmask_reply`` maps a reply to the masked prompt back to the
real labels and names.

The mask is applied to each block of one prompt as it is assembled, after the
caps chose its lines on the real text, so a masked prompt keeps exactly the
lines the unmasked one keeps. Nothing in the runner uses it: a live run's
prompts are unchanged.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, fields

from .data import ITEMS, MOVES, SPECIES
from .maps import MAPS
from .observation import Observation, Rendered, estimate_tokens
from .state import MAP_NAMES
from .world import WINDOW_WIDTH

GAME_TITLE = re.compile(r"Pok[eé]mon FireRed")
NEUTRAL_TITLE = "a Pokemon game"
# A model's own notes name the game without "Pokemon".
BARE_TITLE = "FireRed"
PLACES = ("Pallet", "Viridian", "Pewter", "Cerulean", "Vermilion", "Lavender",
          "Celadon", "Fuchsia", "Saffron", "Cinnabar", "Indigo", "Kanto",
          "Sevii", "Seafoam", "Mt. Moon", "Silph", "S.S. Anne", "Rocket")
PEOPLE = ("OAK", "GARY", "MOM", "DAISY", "BROCK", "MISTY", "SURGE", "ERIKA",
          "KOGA", "SABRINA", "BLAINE", "GIOVANNI", "LORELEI", "BRUNO",
          "AGATHA", "LANCE", "BILL", "FUJI")
BADGES = ("BOULDERBADGE", "CASCADEBADGE", "THUNDERBADGE", "RAINBOWBADGE",
          "SOULBADGE", "MARSHBADGE", "VOLCANOBADGE", "EARTHBADGE")
# Harness words for the player and the rival ("Player's house"): renamed
# with the person they stand for.
ALIASES = {"Player": "player", "Rival": "rival"}
NAME = re.compile(r"[A-Z][A-Za-z.'é♀♂ \-]*[A-Za-z♀♂2]")
LABEL = re.compile(r"\b([DNS])(\d+)\b")
ROUTE = re.compile(r"\b(Route|ROUTE|route)(\s+)(\d+)\b")
KANTO_ROUTES = range(1, 26)
# No Pokemon game numbers a route here (Johto 26-46, Hoenn 101-134).
MASKED_ROUTES = range(50, 100)
# Where a name can be cut in two: the CHECKLIST talk line quotes 60
# characters of a reply (target.checklist_lines) and the thread quotes the
# planner's aim cut short, both with no mark; a thread outcome cut at 90
# characters ends '..."' (runner._outcome_words) and a long note ends "…".
CUT_QUOTES = (re.compile(r'(last: ")([^"\n]{60})(")'),
              re.compile(r'(aimed to: ")([^"\n]+)(")'))
CUT_ELLIPSIS = re.compile(r'[A-Za-zé]+(?:\.\.\."|…)')
CUT_FRAGMENT = re.compile(r"(?<![A-Za-zé'])([A-Z][A-Za-zé]+)(\.\.\.|…|$)")
# Mirroring: x becomes MIRROR_X - x, one reflection for every map (wider
# than any map plus the local map window), so a coordinate needs no map
# beside it; east and west swap, and left and right where they are moves.
MIRROR_X = 99
COORD = re.compile(r"\((-?\d+),(\s*)(-?\d+)\)")
COMPASS = re.compile(r"\b(north|south)?(east|west)", re.IGNORECASE)
HAND = re.compile(r'(facing |(?:explore|face)\(")(left|right)\b'
                  r'|\b(left|right)(?= -> )')
SIDE_LABEL = re.compile(r"\b([EX])([EW])\b|^([EW])(?=  \w+ edge)", re.MULTILINE)
GRID_HEAD = re.compile(r" {5}(?:\d )+\d")
GRID_ROW = re.compile(r" *-?\d+ (?:\S )+\S")
ONSETS = ("b", "br", "d", "dr", "f", "fl", "g", "gl", "h", "j", "k", "kr", "l",
          "m", "n", "p", "pr", "r", "s", "sk", "sl", "t", "tr", "v", "w", "z")
VOWELS = ("a", "e", "i", "o", "u", "ae", "io", "ou")
CODAS = ("", "", "n", "r", "l", "s", "th", "m", "nd", "rk", "x")


def _names(values) -> list[str]:
    """Real names from a data table: no placeholders, TMs or unused slots."""
    return sorted({value for value in values
                   if NAME.fullmatch(value) and "UNUSED" not in value
                   and not re.match(r"(TM|HM)\d", value)
                   and sum(char.isalpha() for char in value) >= 3})


def _style(source: str, word: str) -> str:
    """``word`` in the capitalisation of ``source`` (OAK, Oak, oak)."""
    letters = [char for char in source if char.isascii() and char.isalpha()]
    if letters and all(char.isupper() for char in letters):
        # The game writes POKé with a small e.
        return "".join(char.upper() if char.isascii() else char
                       for char in word)
    word = word.replace("é", "e")  # people type Poke Ball, poke ball
    if source[:1].isupper():
        return " ".join(part[:1].upper() + part[1:].lower()
                        for part in word.split(" "))
    return word.lower()


def _mirror_grid(text: str) -> str:
    """The local map window reversed column by column, with mirrored x."""
    head = re.search(r"^map .* pos \((-?\d+), (-?\d+)\)", text, re.MULTILINE)
    lines = text.split("\n")
    rows = [index for index, line in enumerate(lines)
            if GRID_ROW.fullmatch(line)
            and len(line.split()) == WINDOW_WIDTH + 1]
    player = [index for index in rows if lines[index].split()[0] == head[2]] \
        if head else []
    if not player:
        return text
    cells = lines[player[0]].split()[1:]
    first = int(head[1]) - cells.index("P")
    for index, line in enumerate(lines):
        if index in rows:
            lines[index] = line[:5] + " ".join(reversed(line[5:].split(" ")))
        elif GRID_HEAD.fullmatch(line):
            lines[index] = "     " + " ".join(
                str((MIRROR_X - x) % 10)
                for x in reversed(range(first, first + WINDOW_WIDTH)))
    return "\n".join(lines)


def _pattern(keys) -> re.Pattern:
    """Whole words, longest first, with an optional plural s."""
    body = "|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9é])({body})([sS]?)(?![A-Za-z0-9é])",
                      re.IGNORECASE)


class Mask:
    def __init__(self, seed: int, player: str = "", rival: str = "",
                 mirror: bool = False) -> None:
        self.seed = seed
        rng = random.Random(seed)
        self.routes = dict(zip(KANTO_ROUTES,
                               rng.sample(MASKED_ROUTES, len(KANTO_ROUTES))))
        self.labels: dict[str, str] = {}
        for prefix, table in (("D", "warps"), ("N", "objects"), ("S", "signs")):
            size = max(len(mapdata[table]) for mapdata in MAPS.values())
            for real, masked in zip(range(1, size + 1),
                                    rng.sample(range(1, size + 1), size)):
                self.labels[f"{prefix}{real}"] = f"{prefix}{masked}"
        people = {name.upper() for name in (player, rival)
                  if NAME.fullmatch(name or "")} - set(PEOPLE)
        groups = [(PLACES, 2), (PEOPLE, 2), (BADGES, 3),
                  (_names(info["name"] for info in SPECIES.values()), 3),
                  (_names(ITEMS.values()), 2), (sorted(people), 2)]
        real_words = {word.lower() for values, _ in groups for value in values
                      for word in re.split(r"[ .']+", value) if word}
        real_words |= {word.lower() for move in MOVES.values()
                       for word in move["name"].split()}
        self.names: dict[str, str] = {}
        taken = set(real_words)
        for values, syllables in groups:
            for value in values:
                if value.casefold() in {key.casefold() for key in self.names}:
                    continue
                while True:
                    word = "".join(rng.choice(ONSETS) + rng.choice(VOWELS)
                                   for _ in range(syllables)) + rng.choice(CODAS)
                    if len(word) >= 4 and word not in taken:
                        break
                taken.add(word)
                self.names[value] = word.capitalize()
        self._lookup = {key.casefold(): word for key, word in self.names.items()}
        for alias, who in ALIASES.items():
            person = (player if who == "player" else rival).upper()
            if person.casefold() in self._lookup:
                self._lookup[alias.casefold()] = self._lookup[person.casefold()]
        for key in [key for key in self.names if "é" in key.lower()]:
            self._lookup[key.lower().replace("é", "e")] = self.names[key]
        self._real = {word.casefold(): key for key, word in self.names.items()}
        self._words = _pattern(self._lookup)
        # Whole map names first, so "Rival's house" comes back as itself and
        # not as the rival's name.
        places = sorted(set(MAP_NAMES.values())
                        | {mapdata["name"] for mapdata in MAPS.values()})
        self._map_names = {self.rename(name).casefold(): name
                           for name in places if self.rename(name) != name}
        self._unwords = _pattern([*self._map_names, *self._real])
        self._unroutes = {masked: real for real, masked in self.routes.items()}
        self._unlabels = {masked: real for real, masked in self.labels.items()}
        self.mirror = mirror

    @classmethod
    def for_state(cls, seed: int, state: dict, mirror: bool = False) -> "Mask":
        return cls(seed, player=state.get("player_name", ""),
                   rival=state.get("rival_name", ""), mirror=mirror)

    def vocabulary(self) -> list[str]:
        """Every real word the mask renames, for leak scans."""
        return sorted(self._lookup)

    def to_dict(self) -> dict:
        return {"seed": self.seed, "mirror": self.mirror,
                "mirror_x": MIRROR_X if self.mirror else None,
                "names": dict(self.names),
                "routes": {str(real): masked
                           for real, masked in self.routes.items()},
                "labels": dict(self.labels)}

    # -- masking ------------------------------------------------------------

    def _word(self, match: re.Match) -> str:
        found, plural = match.group(1), match.group(2)
        # A lowercase single word is plain English here (bill, lance, mom).
        if found.islower() and " " not in found:
            return match.group(0)
        return _style(found, self._lookup[found.casefold()]) + plural

    def _cut(self, match: re.Match) -> str:
        """A name cut short at a truncation: the same cut of its new name."""
        fragment = match.group(1).casefold()
        firsts = {key: key.split()[0] for key in self._lookup}
        if fragment in self._lookup or fragment in firsts.values():
            return match.group(0)  # a whole word, renamed or kept as it is
        for key, first in firsts.items():
            if len(first) > len(fragment) >= 2 and first.startswith(fragment):
                return (_style(match.group(1), self._lookup[key])
                        [:len(fragment)] + match.group(2))
        return match.group(0)

    def text(self, text: str) -> str:
        text = self.rename(text)
        if self.mirror:
            text = self._flip(_mirror_grid(text))
        return text

    def rename(self, text: str) -> str:
        """Names, route numbers and D/N/S labels: the mask without mirroring."""
        text = GAME_TITLE.sub(NEUTRAL_TITLE, text)
        text = text.replace(BARE_TITLE, "this game")
        # Cuts first: renaming changes the length that marks a cut quote.
        for quote in CUT_QUOTES:
            text = quote.sub(lambda m: m.group(1) + CUT_FRAGMENT.sub(
                self._cut, m.group(2)) + m.group(3), text)
        text = CUT_ELLIPSIS.sub(
            lambda m: CUT_FRAGMENT.sub(self._cut, m.group(0)), text)
        text = ROUTE.sub(lambda m: m.group(1) + m.group(2) + str(
            self.routes.get(int(m.group(3)), m.group(3))), text)
        text = self._words.sub(self._word, text)
        return LABEL.sub(lambda m: self.labels.get(m.group(0), m.group(0)), text)

    @staticmethod
    def _flip(text: str) -> str:
        """East and west swapped; its own inverse."""
        swap = {"east": "west", "west": "east", "left": "right",
                "right": "left", "E": "W", "W": "E"}
        text = COORD.sub(lambda m: f"({MIRROR_X - int(m.group(1))},"
                         f"{m.group(2)}{m.group(3)})", text)
        text = COMPASS.sub(lambda m: (m.group(1) or "") + _style(
            m.group(2), swap[m.group(2).lower()]), text)
        text = HAND.sub(lambda m: (m.group(1) + swap[m.group(2)]
                                   if m.group(2) else swap[m.group(3)]), text)
        return SIDE_LABEL.sub(lambda m: (m.group(1) + swap[m.group(2)]
                                         if m.group(1) else swap[m.group(3)]),
                              text)

    def unmask_reply(self, text: str) -> str:
        """A reply to the masked prompt, with the real labels and names."""
        if self.mirror:
            text = self._flip(text)
        text = LABEL.sub(lambda m: self._unlabels.get(m.group(0), m.group(0)),
                         text)

        def word(match: re.Match) -> str:
            found, plural = match.group(1), match.group(2)
            place = self._map_names.get(found.casefold())
            if place and found == self.rename(place):
                return place + plural
            if place and found.isupper():
                return place.upper() + plural
            if place:  # "Xyz's Lab": not the map's own spelling
                return names.sub(word, found) + plural
            real = self._real.get(found.casefold())
            return (_style(found, real) + plural) if real else match.group(0)

        names = _pattern(self._real)
        text = self._unwords.sub(word, text)
        return ROUTE.sub(lambda m: m.group(1) + m.group(2) + str(
            self._unroutes.get(int(m.group(3)), m.group(3))), text)

    def observation(self, obs: Observation) -> "MaskedObservation":
        return MaskedObservation(
            **{item.name: getattr(obs, item.name) for item in fields(obs)},
            mask=self)


@dataclass
class MaskedObservation(Observation):
    """An observation that renders through a mask; its fields stay real."""

    mask: Mask | None = None

    def _render(self, blocks: list[tuple[str, list[str]]]) -> Rendered:
        plain = super()._render(blocks)
        if self.mask is None:
            return plain
        # Each block alone is fitted exactly as in the whole prompt; the
        # whole prompt may then have dropped its last blocks.
        texts = [super(MaskedObservation, self)._render([block]).text
                 for block in blocks]
        kept = next(count for count in range(len(texts), 0, -1)
                    if "\n\n".join(texts[:count]) == plain.text)
        # The system block is fixed harness text: renamed (the game's title),
        # never mirrored (its walk_to example is not a place).
        masked = [self.mask.rename(text) if name == "system"
                  else self.mask.text(text)
                  for (name, _), text in zip(blocks, texts[:kept])]
        text = "\n\n".join(masked)
        return Rendered(
            text=text,
            block_tokens={name: estimate_tokens(block) if block else 0
                          for (name, _), block in zip(blocks, masked)},
            total_tokens=estimate_tokens(text),
            prompt_version=self.prompt_version, dropped=plain.dropped)
