"""Procedural worlds in the harness's ``MAPS`` format (Track C).

``generate_world(seed)`` builds a small region (2-4 towns, routes between
them, buildings, people, signs, grass and a gym) and a quest chain to the
harness's goal, the first gym badge. Maps use only tile semantics the real
game has and the real maps' conventions, read off ``pokellmon.maps``:

- terrain ``#`` (collision 1), ``.`` and ``G`` tall grass (collision 0) and
  ``D`` warps. No water, ice, ledges, counters or stairs.
- An outdoor door is one ``D`` tile with collision 1 and behaviour 0x69
  (MB_WARP_DOOR) in a building's bottom row, entered from the tile south of
  it. An exit mat is three ``D`` tiles in the room's second row from the
  bottom, behaviours 0, 0x65 (MB_SOUTH_ARROW_WARP), 0, all warping to the
  door; the door warps to the middle tile (pret ``dest_warp_id``), as in
  every early FireRed house.
- Map edges join by ``connections``: the neighbour's coordinate is this map's
  minus ``offset``, the reverse connection has ``-offset`` and the opposite
  direction, and the walkable gap tiles line up on both sides.
- People stand still (no wandering); signs sit on a collision tile with
  floor to the south. Signs are face-and-press-A signs on behaviour 0 (the
  maps carry no behaviour grid, so ``SimGame.behavior`` gives 0), never a
  walk-into signpost (0x84, or 0x87/0x88), whose text timing the simulator
  refuses; ``sim_world_check`` ``no_walk_into_signs`` asserts it.

Map keys use the reserved groups ``SIM_GROUPS``. ``register(world)`` adds a
world to the harness's map tables for this process; ``unregister(world)``
takes it out again. Register one world at a time.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ..world import WINDOW_DOWN, WINDOW_LEFT, WINDOW_RIGHT, WINDOW_UP
from ..data import EVOLUTIONS, MOVES, SPECIES, SPECIES_BATTLE, type_multiplier
from .battle import (catch_enabled as sim_catch_enabled, level_up_moves,
                     species_allowed)
from .quest import BADGE, Person, Quest

SIM_GROUPS = range(100, 128)  # map groups no real game uses

DOOR_BEHAVIOR = 0x69      # MB_WARP_DOOR (pret metatile_behaviors.h)
MAT_BEHAVIOR = 0x65       # MB_SOUTH_ARROW_WARP: the working tile of a mat
MAT_SIDE_BEHAVIOR = 0     # the mat's side tiles, as in real interiors
# Every FireRed route's land encounter rate and the land slot rates (pret
# src/data/wild_encounters.json, "encounter_rates" of land_mons). A table
# needs all 12 slots; SimGame ignores each entry's rate field and uses its
# own fixed LAND_SLOT_RATES (the same values), so nothing may rely on it.
ENCOUNTER_RATE = 21
LAND_SLOT_RATES = (20, 20, 10, 10, 10, 10, 5, 5, 4, 4, 1, 1)
# Every species in FireRed's own land tables (pret wild_encounters.json,
# FireRed labels), so none is in data.HELD_OUT_SPECIES; sim_world_check
# `species_and_items` asserts it.
LAND_SPECIES = (
    10, 11, 13, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25, 29, 30, 32, 33, 35,
    39, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    63, 64, 66, 67, 74, 77, 78, 81, 82, 84, 86, 87, 88, 92, 93, 95, 96, 97,
    100, 101, 102, 104, 105, 109, 110, 111, 113, 114, 115, 123, 125, 128,
    132, 161, 165, 167, 177, 179, 187, 190, 193, 194, 198, 201, 202, 204,
    206, 213, 214, 216, 218, 220, 225, 227, 228, 231, 234, 235, 246)
# The highest level any generated mon has. Wild: a branch off the fourth
# town has level 2 + 6 // 2 = 5 and its grass reaches 3 above (8); a main
# route's reaches 4 + 3 = 7. Trainers: the third route's level 4 + 1, plus
# 1 for a second mon (6). The leader: 4 + 2, plus 1 (7). A gift: 7. The
# start party: 5. generate_world refuses a world past it.
WORLD_MAX_LEVEL = 8
# The world generator's version. Version 2 (2026-12-09) adds a required gift
# of a second party mon on the first route and caps the gym leader's team at
# the party the quest path guarantees. Version 1 is kept so recorded lines
# replay exactly; generate_world(..., worldgen_version=1).
WORLDGEN_VERSION = 2
# Catch-enabled worlds (worldgen_version=3, behind POKELLMON_SIM_CATCH=1):
# guaranteed POKé BALLs handed over by a gift, a gym-type hint and a starter
# weak to the gym type, with wild tables biased to answer that type.
CATCH_WORLDGEN_VERSION = 3
CATCH_BALLS = 5
# A catchable world's start bag and the dex shortcut (see generate_world).
POKE_BALL_ITEM, POKE_BALL_NAME, CATCH_BALLS_START = 4, "POKé BALL", 10
# Worlds generate only species whose every property up to WORLD_MAX_LEVEL is
# ported (battle.species_allowed), so nothing is refused mid-episode: wild
# and trainer mons from ENEMY_SPECIES, the start party and gifts from
# PLAYER_SPECIES (also no evolution, no fifth move, no Pickup). The player's
# mons can still level past WORLD_MAX_LEVEL; that stays refused at runtime.
ENEMY_SPECIES = tuple(species for species in LAND_SPECIES
                      if species_allowed(species, WORLD_MAX_LEVEL))
PLAYER_SPECIES = tuple(species for species in LAND_SPECIES
                       if species_allowed(species, WORLD_MAX_LEVEL, player=True))
# The start party is a first-stage species (no species evolves into it), as
# a real starter is; gifts may be any PLAYER_SPECIES.
EVOLVED = {target for steps in EVOLUTIONS.values() for *_, target in steps}
STARTER_SPECIES = tuple(species for species in PLAYER_SPECIES
                        if species not in EVOLVED)
# Catch-enabled worlds draw wild species from first-stage species on a
# caught mon's side of the port with a common catch rate (>= 190), so a
# caught mon can join the party and fight without a refusal and balls can
# realistically catch it.
CATCH_WILD_SPECIES = tuple(species for species in PLAYER_SPECIES
                           if species not in EVOLVED
                           and SPECIES_BATTLE[species]["catch_rate"] >= 190)
# Fetch items cannot be used up (no shops in the worlds), so a delivery can
# never be lost; gifts are ordinary items.
FETCH_ITEMS = ("NUGGET", "PEARL", "STARDUST", "BIG PEARL", "STAR PIECE")
GIFT_ITEMS = ("POTION", "POKé BALL", "ANTIDOTE", "PARLYZ HEAL", "AWAKENING",
              "REPEL", "ESCAPE ROPE")
# Catch-enabled worlds keep POKé BALLs to the guaranteed gift (no accidental
# extra balls from a random item gift).
CATCH_GIFT_ITEMS = tuple(item for item in GIFT_ITEMS if item != "POKé BALL")
MAX_LINE = 32  # the real early-game text runs to 35 characters a line
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
SIDE_WORDS = {"up": "north", "down": "south", "left": "west", "right": "east"}
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
HOME_NAME = "Player's house 1F"
CENTER_SUFFIX = "Pokemon Center"

# Interior frames copied from real rooms: (width, height, mat centre x).
HOUSE_FRAMES = ((11, 9, 4), (13, 10, 4))    # Viridian house, Rival's house
HOME_FRAME = (13, 10, 4)                    # Player's house 1F's size
CENTER_FRAME = (15, 10, 7)                  # Viridian Pokemon Center
GYM_FRAME = (13, 16, 6)                     # Pewter Gym
# Whiteout respawn tiles (pret heal_location.c
# SetWhiteoutRespawnWarpAndHealerNpc): (8, 5) in Player's house 1F, (7, 4)
# in a Pokemon Center (in front of the nurse, CENTER_FRAME's centre at row 4).
HOME_RESPAWN = (8, 5)
CENTER_RESPAWN = (7, 4)

# Trainers (Track A's TrainerBattle; gTrainers[] fields). Classes from
# gTrainerMoneyTable with F_TRAINER_FEMALE; AI flags as the early FireRed
# trainers have them and as trainer_ai_matches_emulator compares them
# (AI_SCRIPT_CHECK_BAD_MOVE; a leader adds TRY_TO_FAINT and CHECK_VIABILITY);
# IVs 0 as every early FireRed trainer's; no items (refused by TrainerBattle).
TRAINER_CLASSES = (("YOUNGSTER", False), ("BUG_CATCHER", False),
                   ("LASS", True), ("CAMPER", False), ("PICNICKER", True))
TRAINER_AI_FLAGS = 1
LEADER_AI_FLAGS = 7
TRAINER_IV = 0

# Proper nouns the mask's vocabulary lacks (Hoenn, Johto and Sevii names).
EXTRA_REAL_WORDS = {
    "littleroot", "oldale", "petalburg", "rustboro", "dewford", "slateport",
    "mauville", "verdanturf", "fallarbor", "lavaridge", "fortree", "lilycove",
    "mossdeep", "sootopolis", "pacifidlog", "ever", "grande", "hoenn", "johto",
    "kanto", "sevii", "orre", "birch", "wally", "steven", "roxanne", "brawly",
    "wattson", "flannery", "norman", "winona", "tate", "liza", "juan",
    "wallace", "sidney", "phoebe", "glacia", "drake", "maxie", "archie",
    "devon", "magma", "aqua", "may", "brendan", "scott", "newbark",
    "cherrygrove", "violet", "azalea", "goldenrod", "ecruteak", "olivine",
    "cianwood", "mahogany", "blackthorn", "elm", "kindle", "navel", "birth",
    "altering", "tanoby", "icefall", "lostelle", "selphy", "celio", "red",
    "green", "blue", "leaf", "gary", "ash"}

# Trainer names (pret pokefirered src/data/trainers.h) and map-name words
# (pret map_groups.json, pokeemerald wild_encounters.json map ids), copied
# so the generator never needs scratch/. sim_world_check re-reads the
# sources when they are present.
PRET_WORDS = frozenset("""
    aaron abandoned abigail admin agatha agathas aidan alan alex alexa
    alexis ali alice alicia alize allen allison alma altering amanda amara
    amira andrea andrew angelica ann anne anthony anya ariana arnie arthur
    artisan ashton atsushi austina ava avery axle back baily barny barry
    base battle beach beau beck becky ben benjamin benny berke bernie
    berry beth bethany bike billy birth blaine bond brandon brawly braxton
    braydon brendan brent brice bridge bridget brink brock brooke brooks
    bruno brunos bryce building bush caitlin cale calvin cameron camron
    canyon cape captains care carly carol caroline carter cave cavern
    celadon celia celina cerulean chad chamber champions charlie chase
    chaz chester chip chris cinnabar claire clark claude clifford club
    colby cole colosseum colton condominiums connection conner connie
    connor cooper copycats cordell corey corner corridor corridors cottage
    courtney crissy cyndy daisuke daisy dale dalia dalton dan dana darian
    dario darrin daryl dave david dawn dawson day dean deck denise
    department derek desert destin dewford diana digletts dilford dillon
    dirk dojo donald dotted doug douglas drake drew dudley duncan
    dunsparce dusty dwayne dylan earl east eddie edgar edmond edna edward
    edwin elevator eli elijah elliot ember emilia entrance eric erik erika
    ernest ethan evan eve ever experiment exterior falls fame fan fiery
    finn fishing five flannery flint floor forest fork foster four
    franklin fuchsia game garret garrett geb george gerald gia gideon
    gilbert gillian giovanni glacia glenn goon gorgeous grace grande
    granite green greg gregory grunt gwen haley hall hank hannah harbor
    harold hector heidi herman hidden hideki hideo hideout hitoshi hole
    hope hotel huey hugh hugo ian ice icefall indigo inner inside irene
    iris isaac isabelle isaiah island islands isle ivan jack jacki jackson
    jaclyn jacob jagged jamal james jan janae janice jared jaren jason
    jasper jaxon jed jeff jennifer jeremy jerome jerry jes joana jocelyn
    jody joey johan john johnson jon jonah jose josh joshua jovan joy
    joyful julia julie justin karina katelyn kay kayden keigo keith kelsey
    kent key kia kindle kindra kiri kirk kitchen kiyo koga koichi koji lab
    labyrinth lamar lance lances lao larry laura laurel lauren lavender
    lawson layton lea leaf league leah lenny leonard leroy leslie lewis
    lex lia liam lil lilycove liptoo lisa liza lobby logan lola lorelei
    loreleis lori lost lounge low lower luc luca lucas luis lukas luke
    madeline magma malik mansion marcos marcy maria mark marlon martha
    mary mason matt matthew mauville may meadow meg megan melissa memorial
    meteor mia miah michelle miguel mik mike milo mirage miriam missy
    misty mitch miu monean moon mossdeep museum mya mymo nancy naomi nash
    nate navel ned nelson new nicolas nicole nikki nikolas nob nolan nora
    norman north northeast northwest norton nya oak oaks office oliver
    olivia one origin outcast owen pacifidlog paige pallet parker pass
    path patricia pattern paul paula paxton perry petalburg pewter phil
    phillip phoebe pillar plant plateau players port power preston prize
    prof professor prototype psychics pyre quinn ramiro ramon randall raul
    ray rayna record red reece reed reli research resort rest restaurant
    ricardo rich richard rick ricky riley rivals rixy road robby robert
    robin rock rocket rodette rodney roger roland rolando ron ronald roof
    room rooms rose roxanne ruben ruby ruin ruins rusturf ruth sabrina
    safari saffron sally samir sammy samuel sapphire school scufib sea
    seafloor seafoam sebastian secret selphy sevault seven sevii shane
    shannon sharon shawn shea sheila shelly ship shirley shoal shop sidney
    silph simon six sky slateport sofia sootopolis south southeast
    southwest spa spencer stacy stairs stan stanly steve stevens store
    summit surge susie tabitha takashi tamia tammy tanoby tanya tasha tate
    taylor ted terry thomas three tide tiffany timmy tina tisha toby tommy
    tony tower trade trainer travis treasure trent trevor tucker tunnel
    two tyler tylor tyra tyron underground underpass underwater union
    unused valerie valley vance vermilion viapois victory vincent violet
    virgil viridian volunteer wade wallace walter wardens warehouse warren
    water wattson wayne weepth west william wilton winona winston woods
    yasu yazmin yuji zac zeek zone
""".split())

TOWN_ONSETS = ("b", "br", "c", "cl", "d", "dr", "f", "g", "gl", "h", "k", "l",
               "m", "n", "p", "pl", "r", "s", "sk", "st", "t", "th", "v", "w")
TOWN_VOWELS = ("a", "e", "i", "o", "u", "ai", "ea", "oa")
TOWN_ENDINGS = ("brook", "bury", "dale", "field", "ford", "gate", "haven",
                "holt", "hurst", "mere", "moor", "stead", "ton", "vale",
                "wick", "wood", "crest", "shaw", "combe", "ley")
PERSON_ONSETS = ("b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r",
                 "s", "t", "v", "w", "z", "br", "dr", "gr", "kr", "tr")
PERSON_VOWELS = ("a", "e", "i", "o", "u", "y")
PERSON_CODAS = ("", "", "n", "l", "r", "s", "m", "x", "th")

SLOGANS = ("A quiet town of open skies", "Where the hills meet the fields",
           "The town of morning breezes", "A town of old stone walls",
           "Home of the tallest trees", "Where every road begins",
           "A bright town by the hills", "The town that never hurries")
FLAVOUR = (
    "I like to watch the clouds go by.",
    "My POKéMON loves to nap in the sun.",
    "Wild POKéMON live in the tall grass. Be careful out there!",
    "The roads between towns are long. Rest when you can.",
    "I'm saving up for a new bag.",
    "Have you been to the GYM? The LEADER there is strong!",
    "When your POKéMON are hurt, a POKéMON CENTER can heal them.",
    "I planted flowers by my door this year.",
    "My grandpa says this town was a forest once.",
    "I lost my way here once. Read the signs, they help!",
    "Some people won't let you pass until you help them.",
    "I'm just waiting for my friend.",
)
FLAVOUR_SIGNS = ("TRAINER TIPS\nCheck your POKéMON's HP often.",
                 "TRAINER TIPS\nTalk to people. They know things.",
                 "Keep the paths clean!",
                 "Watch out for wild POKéMON in the tall grass!")
ROOM_SIGNS = ("A shelf packed with old books.", "It's a map of the region.",
              "A small plant in a pot.", "There's a game on TV.")

_REAL_WORDS: set[str] | None = None


# -- names and text ------------------------------------------------------


def real_words() -> set[str]:
    """Lowercase words of real FireRed and Emerald proper nouns."""
    global _REAL_WORDS
    if _REAL_WORDS is None:
        from ..mask import Mask
        words = set(EXTRA_REAL_WORDS) | PRET_WORDS
        for name in Mask(0).vocabulary():
            words.add(name)
            words.update(part for part in re.split(r"[ .'\-]+", name) if part)
        _REAL_WORDS = words
    return _REAL_WORDS


class Names:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.used: set[str] = set()

    def _fresh(self, make) -> str:
        while True:
            word = make()
            if word.lower() not in real_words() and word.lower() not in self.used:
                self.used.add(word.lower())
                return word

    def town(self) -> str:
        rng = self.rng

        def make() -> str:
            root = rng.choice(TOWN_ONSETS) + rng.choice(TOWN_VOWELS)
            if rng.random() < 0.4:
                root += rng.choice(TOWN_ONSETS) + rng.choice(TOWN_VOWELS)
            return (root + rng.choice(TOWN_ENDINGS)).capitalize()
        return self._fresh(make)

    def person(self) -> str:
        rng = self.rng

        def make() -> str:
            word = "".join(rng.choice(PERSON_ONSETS) + rng.choice(PERSON_VOWELS)
                           for _ in range(2)) + rng.choice(PERSON_CODAS)
            return word.upper() if 4 <= len(word) <= 8 else ""
        while True:
            name = self._fresh(make)
            if name:
                return name


def wrap(sentence: str) -> list[str]:
    """One sentence as pages of at most two lines of MAX_LINE characters."""
    lines: list[str] = []
    for part in sentence.split("\n"):
        current = ""
        for word in part.split():
            if current and len(current) + 1 + len(word) > MAX_LINE:
                lines.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        lines.append(current)
    return ["\n".join(lines[index:index + 2]) for index in range(0, len(lines), 2)]


def say(*sentences: str, speaker: str = "") -> list[str]:
    pages = []
    for index, sentence in enumerate(sentences):
        text = f"{speaker}: {sentence}" if speaker and index == 0 else sentence
        pages.extend(wrap(text))
    return pages


# -- world ---------------------------------------------------------------


@dataclass
class SimWorld:
    seed: int
    maps: dict[tuple[int, int], dict]
    start: tuple[tuple[int, int], int, int]
    people: dict[tuple[tuple[int, int], int, int], Person]
    signs: dict[tuple[tuple[int, int], int, int], list[str]]
    encounters: dict[tuple[int, int], list[tuple[int, int, int, int]]]
    heal: list[tuple[tuple[int, int], int, int]]
    quest: Quest
    # Additions to the shared interface.
    # (map, x, y) of a warp -> (map, x, y) of its destination warp tile (pret
    # dest_warp_id). Use ``arrival`` for the tile the player stands on.
    arrivals: dict = field(default_factory=dict)
    start_party: list[tuple[int, int]] = field(default_factory=list)  # species, level
    encounter_rates: dict[tuple[int, int], int] = field(default_factory=dict)
    battle_gates: bool = False
    kinds: dict[tuple[int, int], str] = field(default_factory=dict)
    # The start bag (pocket -> item slots) and the species the Pokedex
    # already has caught; both empty unless the world is generated catchable.
    bag: dict = field(default_factory=dict)
    caught_species: set = field(default_factory=set)
    # Whiteout respawn: the home's at the start; entering a Pokemon Center
    # sets its own (the centre map's ON_TRANSITION ``setrespawn``).
    respawn: tuple[tuple[int, int], int, int] | None = None
    respawns: dict[tuple[int, int], tuple[tuple[int, int], int, int]] = field(
        default_factory=dict)
    # The generator version this world was made with (1 before 2026-12-09).
    worldgen_version: int = 1
    # Catch-enabled worlds (worldgen_version=3): whether the world set out to
    # make catching matter, the POKé BALL gift size, the gym leader's type and
    # the type the hint says does well against it. Off: False/0/"".
    catch_enabled: bool = False
    catch_balls: int = 0
    gym_type: str = ""
    gym_hint_type: str = ""

    def arrival(self, key, tile) -> tuple[tuple[int, int], tuple[int, int]]:
        """Map and standing tile after taking the warp at ``tile``: the
        destination warp tile, or the tile south of it for an outdoor door
        (the player walks out of the door)."""
        dest_key, x, y = self.arrivals[(tuple(key), tile[0], tile[1])]
        if self.maps[dest_key]["collision"][y][x] == "1":
            return dest_key, (x, y + 1)
        return dest_key, (x, y)

    def people_on(self, key, flags=()) -> list[tuple[tuple[int, int], Person]]:
        return [((x, y), person) for (map_key, x, y), person
                in sorted(self.people.items(), key=lambda item: item[0])
                if map_key == tuple(key) and person.present(flags)]


@dataclass
class Site:
    """A building on an outdoor map."""
    kind: str                      # home center gym house
    name: str
    explore: bool = False
    gate: Person | None = None     # stands on the tile south of the door
    sign: str | None = None        # a sign post beside the building
    people: list[Person] = field(default_factory=list)
    trainer: Person | None = None  # gym battle gate: the trainer
    guard: Person | None = None    # and the gate person opened by their flag
    sign_room: str | None = None   # a room sign (shelf, TV) on the top wall
    sign_statue: str | None = None  # the gym's two statues
    key: tuple[int, int] | None = None
    door: tuple[int, int] | None = None


@dataclass
class Area:
    kind: str                      # town route branch
    index: int                     # place in the chain (towns even, routes odd)
    name: str
    word: str = ""                 # town word for text, e.g. BREAWICK
    sides: dict[str, int] = field(default_factory=dict)   # side -> gap width
    entry: str | None = None
    links: list[tuple[str, "Area"]] = field(default_factory=list)
    sites: list[Site] = field(default_factory=list)
    people: list[Person] = field(default_factory=list)
    signs: list[str] = field(default_factory=list)
    gate: Person | None = None
    trainers: list[Person] = field(default_factory=list)
    grass: bool = False
    catch_grass: bool = False  # catch-enabled worlds: grass beside band gaps
    level: int = 2
    key: tuple[int, int] | None = None
    # Layout results.
    grid: list[list[str]] | None = None
    gaps: dict[str, int] = field(default_factory=dict)
    tiles: dict[int, tuple[int, int]] = field(default_factory=dict)  # id(person)
    sign_tiles: dict[tuple[int, int], str] = field(default_factory=dict)

    def label(self) -> str:
        return self.name.upper()


def _edge(side: str, along: int, depth: int, width: int, height: int):
    if side == "up":
        return along, depth
    if side == "down":
        return along, height - 1 - depth
    if side == "left":
        return depth, along
    return width - 1 - depth, along


def _window(tile) -> set[tuple[int, int]]:
    x, y = tile
    return {(x + dx, y + dy) for dx in range(-WINDOW_LEFT, WINDOW_RIGHT + 1)
            for dy in range(-WINDOW_UP, WINDOW_DOWN + 1)}


def _flood(grid, start_tiles, closed) -> set[tuple[int, int]]:
    height, width = len(grid), len(grid[0])
    seen = {tile for tile in start_tiles if tile not in closed}
    stack = list(seen)
    while stack:
        x, y = stack.pop()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen or not (0 <= nx < width and 0 <= ny < height):
                continue
            if grid[ny][nx] not in ".G" or (nx, ny) in closed:
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return seen


def _stands(tile, reach, closed) -> bool:
    return any((tile[0] + dx, tile[1] + dy) in reach
               and (tile[0] + dx, tile[1] + dy) not in closed for dx, dy in DIRS)


# -- outdoor layout --------------------------------------------------------


def _layout_outdoor(rng: random.Random, area: Area, start_home: bool) -> None:
    is_route = area.kind in ("route", "branch")
    for attempt in range(2000):
        grow = attempt // 150
        if is_route:
            vertical = (area.entry or next(iter(area.sides))) in ("up", "down")
            across = rng.randint(16, 22) + grow
            along = rng.randint(26, 38) + 2 * grow
            if area.kind == "branch":
                along = rng.randint(18, 24) + 2 * grow
            width, height = (across, along) if vertical else (along, across)
        else:
            width = rng.randint(24, 30) + 2 * grow
            height = rng.randint(20, 24) + 2 * grow
            if any(site.explore for site in area.sites):
                width, height = width + 8, height + 6
            width += 3 * max(0, len(area.sites) - 3)
        if _try_outdoor(rng, area, width, height, start_home):
            return
    raise RuntimeError(f"no layout for {area.name}")


def _try_outdoor(rng, area: Area, width: int, height: int,
                 start_home: bool) -> bool:
    grid = [["#" if x < 2 or x >= width - 2 or y < 2 or y >= height - 2 else "."
             for x in range(width)] for y in range(height)]
    reserved: set[tuple[int, int]] = set()
    tiles: dict[int, tuple[int, int]] = {}
    sign_tiles: dict[tuple[int, int], str] = {}
    gaps: dict[str, int] = {}
    catch_grass: set[tuple[int, int]] = set()
    entry_tiles: list[tuple[int, int]] = []
    exit_tiles: list[tuple[int, int]] = []
    for side in ("up", "down", "left", "right"):
        if side not in area.sides:
            continue
        gap = area.sides[side]
        length = width if side in ("up", "down") else height
        start = rng.randint(4, length - 4 - gap)
        gaps[side] = start
        for along in range(start, start + gap):
            for depth in range(4):
                x, y = _edge(side, along, depth, width, height)
                if depth < 2:
                    grid[y][x] = "."
                reserved.add((x, y))
            tile = _edge(side, along, 0, width, height)
            (entry_tiles if side == area.entry else exit_tiles).append(tile)

    # Route bands: a wall across the route with an opening; a gate person
    # stands in a one-tile opening and leaves it once their flag is set. A
    # battle gate's trainer stands in the wall beside it and stays when beaten
    # (trainers battle only when talked to: trainer sight is not ported).
    bands: list[tuple[int, str, Person | None]] = []
    if area.kind in ("route", "branch") and area.entry:
        side = area.entry
        vertical = side in ("up", "down")
        across = width if vertical else height
        along = height if vertical else width
        kinds = []
        if area.gate is not None:
            kinds.append(("gate", area.gate))
        kinds += [("open", None)] * rng.randint(0 if kinds else 1, 2)
        rng.shuffle(kinds)
        positions = []
        for _ in kinds:
            options = [d for d in range(6, along - 6)
                       if all(abs(d - other) >= 5 for other in positions)]
            if not options:
                return False
            positions.append(rng.choice(options))
        for depth, (kind, person) in zip(positions, kinds):
            for c in range(2, across - 2):
                x, y = _edge(side, c, depth, width, height)
                grid[y][x] = "#"
                reserved.add((x, y))
            if kind == "open":
                size = rng.randint(2, 4)
                low = rng.randint(2, across - 2 - size)
                opening = list(range(low, low + size))
            else:
                low = rng.randint(3, across - 5)
                opening = [low]
            for c in opening:
                x, y = _edge(side, c, depth, width, height)
                grid[y][x] = "."
                for d in (depth - 1, depth + 1):
                    reserved.add(_edge(side, c, d, width, height))
            if area.catch_grass and area.grass:
                for c in opening:
                    for d in (depth - 1, depth + 1):
                        if 0 <= d < along:
                            catch_grass.add(_edge(side, c, d, width, height))
            open_tile = _edge(side, opening[0], depth, width, height)
            if kind == "gate":
                person.blocks = open_tile
                tiles[id(person)] = open_tile
                for trainer in area.trainers:  # at most one, with the gate
                    stand = _edge(side, opening[0] + 1, depth, width, height)
                    grid[stand[1]][stand[0]] = "."
                    for d in (depth - 1, depth + 1):
                        reserved.add(_edge(side, opening[0] + 1, d, width, height))
                    trainer.facing = side  # toward the way the player comes
                    tiles[id(trainer)] = stand
            bands.append((depth, kind, person))
        bands.sort(key=lambda band: band[0])

    # Buildings, explore sites last so the windows they avoid are known.
    arrivals = list(entry_tiles)
    doors: dict[int, tuple[int, int]] = {}
    for site in sorted(area.sites, key=lambda site: site.explore):
        for _ in range(120):
            tall = site.kind in ("gym", "center", "home")
            bw = rng.randint(5 if tall else 4, 7)
            bh = 4 if tall else rng.randint(3, 4)
            if width - 3 - bw < 3 or height - 5 - bh < 3:
                return False
            x0 = rng.randint(3, width - 3 - bw)
            y0 = rng.randint(3, height - 5 - bh)
            ring = {(x, y) for x in range(x0 - 1, x0 + bw + 1)
                    for y in range(y0 - 1, y0 + bh + 1)}
            door = (rng.randint(x0 + 1, x0 + bw - 2), y0 + bh - 1)
            below = (door[0], door[1] + 2)
            if any(grid[y][x] != "." or (x, y) in reserved for x, y in ring | {below}):
                continue
            if site.explore and any(door in _window(tile) for tile in arrivals):
                continue
            break
        else:
            return False
        for x in range(x0, x0 + bw):
            for y in range(y0, y0 + bh):
                grid[y][x] = "#"
        grid[door[1]][door[0]] = "D"
        reserved |= ring | {below}
        doors[id(site)] = door
        if site.gate is not None:
            stand = (door[0], door[1] + 1)
            site.gate.blocks = stand
            tiles[id(site.gate)] = stand
        if site.kind == "home":
            arrivals.append((door[0], door[1] + 1))
        if site.sign is not None:
            x = x0 - 1 if rng.random() < 0.5 else x0 + bw
            tile = (x, y0 + bh - 1)
            grid[tile[1]][tile[0]] = "#"
            sign_tiles[tile] = site.sign

    def free_tile(need_south: bool = False):
        for _ in range(200):
            x = rng.randint(2, width - 3)
            y = rng.randint(2, height - 4)
            if grid[y][x] != "." or (x, y) in reserved:
                continue
            if need_south and (grid[y + 1][x] != "." or (x, y + 1) in reserved):
                continue
            return x, y
        return None

    for text in area.signs:
        tile = free_tile(need_south=True)
        if tile is None:
            return False
        grid[tile[1]][tile[0]] = "#"
        reserved |= {tile, (tile[0], tile[1] + 1)}
        sign_tiles[tile] = text
    for _ in range(rng.randint(2, 6) if area.kind != "town" else rng.randint(0, 4)):
        tile = free_tile()
        if tile is None:
            continue
        size = rng.choice((1, 1, 2))
        for x in range(tile[0], min(tile[0] + size, width - 2)):
            for y in range(tile[1], min(tile[1] + size, height - 2)):
                if grid[y][x] == "." and (x, y) not in reserved:
                    grid[y][x] = "#"
    for person in area.people:
        tile = free_tile()
        if tile is None:
            return False
        reserved.add(tile)
        tiles[id(person)] = tile
    if area.grass:
        for _ in range(rng.randint(2, 4)):
            gw, gh = rng.randint(3, 8), rng.randint(2, 5)
            x0, y0 = rng.randint(2, width - 2 - gw), rng.randint(2, height - 2 - gh)
            for x in range(x0, x0 + gw):
                for y in range(y0, y0 + gh):
                    if grid[y][x] == "." and (x, y) not in reserved \
                            and (x, y) not in tiles.values():
                        grid[y][x] = "G"

    if area.catch_grass and area.grass:
        # Dense grass across the whole route: any scripted walk through it
        # meets wild POKéMON, so catching is reachable in ordinary play.
        for y in range(height):
            for x in range(width):
                if grid[y][x] == "." and (x, y) not in tiles.values():
                    grid[y][x] = "G"

    # Checks: everything reachable with every blocker open, and each band
    # closed until it is opened, in order.
    static = {tile for person_id, tile in tiles.items()
              if person_id not in {id(band[2]) for band in bands if band[2] is not None}
              and person_id not in {id(site.gate) for site in area.sites if site.gate}}
    starts = entry_tiles or [(doors[id(site)][0], doors[id(site)][1] + 1)
                             for site in area.sites if site.kind == "home"]
    if not starts:
        return False
    reach = _flood(grid, starts, static)
    if any(tile not in reach for tile in entry_tiles + exit_tiles):
        return False
    for site in area.sites:
        door = doors[id(site)]
        if (door[0], door[1] + 1) not in reach:
            return False
    for tile in sign_tiles:
        if (tile[0], tile[1] + 1) not in reach:
            return False
    for person_id, tile in tiles.items():
        if not _stands(tile, reach, static - {tile}):
            return False
    opened: set = set()
    for depth, kind, person in bands:
        if kind == "open":
            continue
        closed = set(static)
        for _, _, other in bands:
            if other is None or id(other) in opened:
                continue
            closed = closed | {other.blocks}
        reach = _flood(grid, starts, closed)
        if any(tile in reach for tile in exit_tiles):
            return False
        if not _stands(tiles[id(person)], reach, closed):
            return False
        if any(not _stands(tiles[id(trainer)], reach, closed - {tiles[id(trainer)]})
               for trainer in area.trainers):
            return False
        opened.add(id(person))
    for site in area.sites:
        if site.gate is not None:
            reach = _flood(grid, starts, static | {site.gate.blocks})
            if not _stands(site.gate.blocks, reach, static):
                return False
    area.grid = grid
    area.gaps = gaps
    area.tiles = tiles
    area.sign_tiles = sign_tiles
    for site in area.sites:
        site.door = doors[id(site)]
    return True


# -- interiors -------------------------------------------------------------


def _layout_interior(rng: random.Random, site: Site):
    """Rows, mat tiles, person tiles and sign tiles for one building."""
    if site.kind == "center":
        frame = CENTER_FRAME
    elif site.kind == "gym":
        frame = GYM_FRAME
    elif site.kind == "home":
        frame = HOME_FRAME
    else:
        frame = rng.choice(HOUSE_FRAMES)
    width, height, centre = frame
    mat_row = height - 2
    for _ in range(500):
        grid = [["#" if x in (0, width - 1) or y in (0, 1, height - 1) else "."
                 for x in range(width)] for y in range(height)]
        mats = [(centre - 1, mat_row), (centre, mat_row), (centre + 1, mat_row)]
        for x, y in mats:
            grid[y][x] = "D"
        reserved = set(mats) | {(centre + dx, mat_row - 1) for dx in (-1, 0, 1)}
        if site.kind == "home":
            reserved.add(HOME_RESPAWN)
        tiles: dict[int, tuple[int, int]] = {}
        signs: dict[tuple[int, int], str] = {}
        fixed = []
        if site.kind == "center":
            grid[2] = ["#"] * width
            nurse = site.people[0]
            tiles[id(nurse)] = (centre, 3)
            fixed.append(nurse)
            reserved |= {(centre, 3), (centre, 4), (centre - 1, 3), (centre + 1, 3)}
        if site.kind == "gym":
            leader = site.people[0]
            tiles[id(leader)] = (centre, 3)
            fixed.append(leader)
            reserved |= {(centre, 3), (centre, 4)}
            for dx in (-2, 2):
                tile = (centre + dx, height - 4)
                grid[tile[1]][tile[0]] = "#"
                signs[tile] = site.sign_statue
                reserved |= {tile, (tile[0], tile[1] + 1)}
            if site.trainer is not None:
                # The guard stands in the band's one opening until the
                # trainer beside it, facing the door, is beaten.
                band = 8
                for x in range(1, width - 1):
                    grid[band][x] = "#"
                grid[band][centre] = "."
                grid[band][centre + 1] = "."
                tiles[id(site.guard)] = (centre, band)
                site.guard.blocks = (centre, band)
                tiles[id(site.trainer)] = (centre + 1, band)
                site.trainer.facing = "down"
                reserved |= {(centre + dx, band + dy) for dx in (0, 1)
                             for dy in (-1, 0, 1)}
        free = [(x, y) for y in range(2, mat_row - 1) for x in range(1, width - 1)]
        rng.shuffle(free)
        free = [tile for tile in free if grid[tile[1]][tile[0]] == "."
                and tile not in reserved]
        if site.kind in ("house", "home") and site.sign_room:
            x = rng.randint(1, width - 2)
            if grid[2][x] == "." and (x, 2) not in reserved:
                signs[(x, 1)] = site.sign_room
                reserved.add((x, 2))
        blocks = {"house": rng.randint(1, 3), "home": rng.randint(1, 3),
                  "center": rng.randint(0, 2), "gym": rng.randint(2, 6)}[site.kind]
        for _ in range(blocks):
            if not free:
                break
            x, y = free.pop()
            size = (1, 1) if site.kind == "gym" else rng.choice(((2, 2), (1, 2), (2, 1)))
            for bx in range(x, min(x + size[0], width - 1)):
                for by in range(y, min(y + size[1], mat_row - 1)):
                    if grid[by][bx] == "." and (bx, by) not in reserved:
                        grid[by][bx] = "#"
        free = [tile for tile in free if grid[tile[1]][tile[0]] == "."
                and tile not in reserved]
        for person in site.people:
            if person in fixed:
                continue
            if not free:
                break
            tiles[id(person)] = free.pop()
        if len(tiles) < len(site.people) + 2 * (site.trainer is not None):
            continue
        static = {tile for person_id, tile in tiles.items()}
        start = (centre, mat_row)
        closed = set(static)
        reach = _flood_room(grid, start, closed)
        if site.trainer is not None:
            # The leader is out of reach until the trainer is beaten.
            if _stands(tiles[id(site.people[0])], reach, closed):
                continue
            if not _stands(tiles[id(site.trainer)], reach, closed):
                continue
            static.discard(site.guard.blocks)
            reach = _flood_room(grid, start, static)
        if not all(_stands(tile, reach, static) for tile in tiles.values()):
            continue
        if not all((x, y + 1) in reach for x, y in signs):
            continue
        rows = tuple("".join(row) for row in grid)
        return rows, mats, tiles, signs
    raise RuntimeError(f"no layout for {site.name}")


def _flood_room(grid, start, closed) -> set[tuple[int, int]]:
    """Room floor reachable from the mat, not crossing other mat tiles."""
    height, width = len(grid), len(grid[0])
    seen = {start}
    stack = [start]
    while stack:
        x, y = stack.pop()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen or not (0 <= nx < width and 0 <= ny < height):
                continue
            if grid[ny][nx] != "." or (nx, ny) in closed:
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return seen


# -- the quest chain -----------------------------------------------------


class _Chain:
    """Builds people and records the block order and progress steps."""

    def __init__(self, rng: random.Random, names: Names) -> None:
        self.rng = rng
        self.names = names
        self.log: list[tuple[int, int, str]] = []
        self.steps: list[str] = []

    def block(self, index: int, name: str) -> None:
        self.log.append((index, len(self.log), name))

    def order(self) -> list[str]:
        return [name for _, _, name in sorted(self.log)]

    def person(self, role: str, **kwargs) -> Person:
        name = kwargs.pop("name", None) or self.names.person()
        values = dict(lines=[], gives=None, needs_flag=None, sets_flag=None,
                      blocks=None, is_trainer=False)
        values.update(kwargs)
        return Person(name=name, role=role, **values)

    def speaker(self, name: str) -> str:
        """Story people in the game speak with a name prefix; others do not."""
        return name if self.rng.random() < 0.5 else ""

    def flavour(self) -> Person:
        person = self.person("flavour")
        person.lines = say(self.rng.choice(FLAVOUR))
        return person


def _species_name(species: int) -> str:
    from ..data import SPECIES
    return SPECIES[species]["name"]


# Seeds held out for evaluation (docs/eval-v3.md): no training data may
# come from a world or battle scenario with one of these seeds.
EVAL_SEEDS = range(900_000, 1_000_000)


def training_seeds(seeds: list[int]) -> list[int]:
    """``seeds`` unchanged, or ValueError if any is held out for evaluation."""
    held = [seed for seed in seeds if seed in EVAL_SEEDS]
    if held:
        raise ValueError(f"seeds {held[:5]}... are held out for evaluation "
                         f"({EVAL_SEEDS.start}-{EVAL_SEEDS.stop - 1})")
    return seeds


_CATCH_COUNTER_SPECIES: dict[tuple[int, str], tuple[int, ...]] = {}


def _catch_counter_species(leaders: tuple[int, ...], counter: str) -> tuple[int, ...]:
    """Catchable wild species of ``counter`` type that know a damaging move of
    that type by WORLD_MAX_LEVEL, so the hinted counter type actually attacks
    the gym leader super-effectively instead of only sharing its label."""
    key = (leaders, counter)
    if key not in _CATCH_COUNTER_SPECIES:
        from ..data import SPECIES
        found = []
        for species in CATCH_WILD_SPECIES:
            if counter not in SPECIES[species]["types"]:
                continue
            moves = level_up_moves(species, WORLD_MAX_LEVEL)
            if any(MOVES[move]["power"] > 0
                   and MOVES[move]["type"] == counter for move in moves):
                found.append(species)
        _CATCH_COUNTER_SPECIES[key] = tuple(found)
    return _CATCH_COUNTER_SPECIES[key]


def _catch_plan(rng: random.Random) -> dict:
    """Pick a gym type (a type a ported wild species has as primary type),
    the starter it beats, a counter type that hits every leader species for
    at least 2x and wild species of that counter type that have a damaging
    move of the counter type by WORLD_MAX_LEVEL. The starter must not share a
    type with them (the catch rule will not catch a duplicate type). Uses its
    own RNG so the rest of a catch-enabled world keeps the base generator's
    draws."""
    from ..data import SPECIES
    types = sorted({kind for species in ENEMY_SPECIES
                    for kind in SPECIES[species]["types"]})
    candidates = []
    for gym_type in types:
        leaders = tuple(species for species in ENEMY_SPECIES
                        if SPECIES[species]["types"][0] == gym_type)
        if not leaders:
            continue
        starters = tuple(
            species for species in STARTER_SPECIES
            if type_multiplier(gym_type, SPECIES[species]["types"]) >= 2)
        if not starters:
            continue
        counters = []
        for counter in types:
            if not all(type_multiplier(counter, SPECIES[species]["types"]) >= 2
                       for species in leaders):
                continue
            wild = _catch_counter_species(leaders, counter)
            if not wild:
                continue
            wild_types = {kind for species in wild
                          for kind in SPECIES[species]["types"]}
            ok_starters = tuple(
                species for species in starters
                if not (set(SPECIES[species]["types"]) & wild_types)
                and type_multiplier(counter, SPECIES[species]["types"]) <= 1)
            if ok_starters:
                counters.append((counter, wild, ok_starters))
        if counters:
            candidates.append((gym_type, leaders, starters, counters))
    if not candidates:
        raise ValueError("no catch-enabled gym/starter/counter combination")
    gym_type, leaders, starters, counters = rng.choice(candidates)
    counter, wild, ok_starters = rng.choice(counters)
    return {"gym_type": gym_type, "leaders": leaders,
            "starter": rng.choice(ok_starters), "counter": counter,
            "wild": wild}


def generate_world(seed: int, battle_gates: bool = False,
                   first_stage_starter: bool = True,
                   worldgen_version: int = WORLDGEN_VERSION,
                   catchable: bool = False,
                   catch_enabled: bool = False,
                   catch_balls: int | None = None) -> SimWorld:
    """One world. ``battle_gates`` adds trainer battle gates (needs Track A's
    battles); without it the only battle is the gym leader's, the goal.
    ``first_stage_starter=False`` draws the start party from all of
    PLAYER_SPECIES, as worlds did before 2026-12-09, so recorded planner data
    without the flag replays exactly. ``worldgen_version=1`` generates as the
    code did before version 2 (no required second-mon gift, the leader always
    has two mons), so recorded lines replay exactly; the default is the
    current version. ``catchable=True`` (only with POKELLMON_SIM_CATCH=1)
    puts Poke Balls in the start bag and marks the world's wild species
    caught in the Pokedex (its registration screen is not ported); off, the
    world is unchanged. ``catch_enabled=True`` (or ``worldgen_version=3``)
    makes a catch-enabled world (needs POKELLMON_SIM_CATCH=1): a starter weak
    to the gym type, a gym-type hint NPC, a guaranteed POKé BALL gift of
    ``catch_balls`` (default 5) before the first gym, and wild tables with a
    counter-type species. Off, nothing about a world changes."""
    if (catch_enabled or worldgen_version >= CATCH_WORLDGEN_VERSION) \
            and not sim_catch_enabled():
        raise ValueError("catch-enabled worlds need POKELLMON_SIM_CATCH=1")
    catch = catch_enabled or worldgen_version >= CATCH_WORLDGEN_VERSION
    if catch:
        worldgen_version = CATCH_WORLDGEN_VERSION
        if catch_balls is None:
            catch_balls = CATCH_BALLS
        if catch_balls < 0:
            raise ValueError(f"catch_balls must be >= 0, got {catch_balls}")
    catch_rng = random.Random(f"catch:{seed}") if catch else None
    catch_plan = _catch_plan(catch_rng) if catch else None
    rng = random.Random(seed)
    names = Names(rng)
    chain = _Chain(rng, names)
    v2 = worldgen_version >= 2
    starter = None
    if v2:
        # Drawn before the chain so the required gift can avoid its species.
        starter = rng.choice(STARTER_SPECIES if first_stage_starter
                             else PLAYER_SPECIES)
    if catch:
        starter = catch_plan["starter"]
    n_towns = rng.choice((2, 3, 3, 4))

    towns: list[Area] = []
    routes: list[Area] = []
    numbers = rng.sample(range(50, 100), 2 * n_towns)
    for index in range(n_towns):
        word = names.town()
        suffix = "City" if index == n_towns - 1 or rng.random() < 0.3 else "Town"
        towns.append(Area("town", 2 * index, f"{word} {suffix}", word=word))
    exit_side = rng.choice(("up", "left", "right"))
    for index in range(n_towns - 1):
        town, nxt = towns[index], towns[index + 1]
        route = Area("route", 2 * index + 1, f"Route {numbers.pop()}",
                     entry=OPPOSITE[exit_side], grass=True, level=2 + index,
                     catch_grass=catch)
        gap = rng.choice((2, 2, 3, 4))
        town.sides[exit_side] = gap
        route.sides[OPPOSITE[exit_side]] = gap
        route.links.append((OPPOSITE[exit_side], town))
        town.links.append((exit_side, route))
        gap = rng.choice((2, 2, 3, 4))
        route.sides[exit_side] = gap
        nxt.sides[OPPOSITE[exit_side]] = gap
        nxt.entry = OPPOSITE[exit_side]
        route.links.append((exit_side, nxt))
        nxt.links.append((OPPOSITE[exit_side], route))
        routes.append(route)
        exit_side = rng.choice([side for side in ("up", "down", "left", "right")
                                if side != nxt.entry])
    branches: list[Area] = []

    def branch(town: Area) -> Area | None:
        free = [side for side in ("up", "down", "left", "right")
                if side not in town.sides]
        if not free or any(area.kind == "branch" for _, area in town.links):
            return None
        side = rng.choice(free)
        area = Area("branch", town.index, f"Route {numbers.pop()}",
                    entry=OPPOSITE[side], grass=rng.random() < 0.6,
                    level=2 + town.index // 2, catch_grass=catch)
        gap = rng.choice((2, 3))
        town.sides[side] = gap
        area.sides[OPPOSITE[side]] = gap
        town.links.append((side, area))
        area.links.append((OPPOSITE[side], town))
        branches.append(area)
        return area

    def house(town: Area, explore: bool = False) -> Site:
        site = Site("house", "", explore=explore)
        site.sign_room = rng.choice(ROOM_SIGNS) if rng.random() < 0.5 else None
        town.sites.append(site)
        return site

    def place(person: Person, town: Area, explore: bool) -> str:
        """Put a key person in a town (house or outdoors) or on a branch;
        returns where, for clue text."""
        if explore and rng.random() < 0.5:
            area = branch(town)
            if area is not None:
                area.people.append(person)
                chain.block(town.index, "explore")
                return f"past the {SIDE_WORDS[OPPOSITE[area.entry]]} exit of {town.label()}"
        if explore:
            site = house(town, explore=True)
            site.people.append(person)
            chain.block(town.index, "explore")
            return f"in a house somewhere in {town.label()}"
        if rng.random() < 0.7:
            site = house(town)
            site.people.append(person)
            site.sign = f"{person.name}'s house" if rng.random() < 0.5 else None
            return f"in a house in {town.label()}"
        town.people.append(person)
        return f"in {town.label()}"

    # Gates and their keys, in chain order.
    gym_town = towns[-1]
    sites = [("route", route) for route in routes] + [("gym", gym_town)]
    gate_count = min(len(sites), rng.choice((1, 2, 2, 3, 3)))
    gate_sites = sorted(rng.sample(sites, gate_count), key=lambda item: item[1].index)
    if v2:
        # The first gate is on the first route, so the required gift below is
        # held before every battle gate and before the gym.
        if not any(where is routes[0] for _, where in gate_sites):
            gate_sites = sorted([("route", routes[0])] + gate_sites[:-1],
                                key=lambda item: item[1].index)
    gym_gate: Person | None = None
    mon_gifts = 0
    for number, (kind, where) in enumerate(gate_sites):
        gid = f"g{number}"
        holders = [town for town in towns
                   if town.index < where.index or (kind == "gym" and town is where)]
        if v2 and number == 0:
            key_kind = ("balls" if catch and catch_balls > 0 else "mon")
        else:
            key_kind = rng.choice(("item", "mon", "fetch", "fetch3"))
        giver_town = rng.choice(holders)
        giver = chain.person("giver")
        gate = chain.person("gate", sets_flag=f"open:{gid}")
        voice = chain.speaker(giver.name)
        got = f"got:{gid}"
        giver.sets_flag = got
        if key_kind == "balls":
            # Keep the base world's RNG draws for the replaced mon gift (the
            # species and level choice) so the surrounding world stays the
            # v2 layout and stays solvable by the same planner.
            pool = [candidate for candidate in STARTER_SPECIES
                    if candidate != starter] or list(STARTER_SPECIES)
            rng.choice(pool)
            rng.randint(4, 6)
            giver.role = "catch_giver"
            giver.gives = f"item:{POKE_BALL_NAME}:{catch_balls}"
            # Restore the v2 second-mon gift alongside the balls: an extra
            # partner gift on the same catch giver (catch RNG only, so the
            # base world layout and RNG draws stay unchanged).
            counter_types = {kind for species in catch_plan["wild"]
                             for kind in SPECIES[species]["types"]}
            partner_pool = [
                candidate for candidate in STARTER_SPECIES
                if candidate != starter
                and not (set(SPECIES[candidate]["types"]) & counter_types)
                and type_multiplier(catch_plan["counter"],
                                    SPECIES[candidate]["types"]) <= 1]
            if not partner_pool:
                partner_pool = [candidate for candidate in STARTER_SPECIES
                                if candidate != starter] or list(STARTER_SPECIES)
            partner = catch_rng.choice(partner_pool)
            partner_level = catch_rng.randint(4, 6)
            giver.extra_gift = f"mon:{_species_name(partner)}:{partner_level}"
            mon_gifts += 1
            giver.lines = say("Oh, a TRAINER! Take these POKé BALLS for the wild POKéMON ahead.",
                              speaker=voice)
            giver.after = say("Throw a POKé BALL at a wild POKéMON to catch it!")
            need = f"the POKé BALLS from {giver.name}"
        elif key_kind == "item":
            item = rng.choice(CATCH_GIFT_ITEMS if catch else GIFT_ITEMS)
            giver.gives = f"item:{item}"
            giver.lines = say("Oh, a TRAINER! You look like you could use this.",
                              speaker=voice)
            giver.after = say(f"Use that {item} well!")
            need = f"the {item} from {giver.name}"
        elif key_kind == "mon":
            if v2 and number == 0:
                # The required partner gift: a first-stage species that is
                # not the starter's, at a plausible early level.
                pool = [candidate for candidate in STARTER_SPECIES
                        if candidate != starter] or list(STARTER_SPECIES)
                species = rng.choice(pool)
                level = rng.randint(4, 6)
            else:
                species = rng.choice(PLAYER_SPECIES)
                level = rng.randint(4, 7)
            mon = _species_name(species)
            giver.gives = f"mon:{mon}:{level}"
            giver.lines = say(f"I have a {mon} that needs a good TRAINER.",
                              speaker=voice)
            giver.asks = wrap(f"Would you like to have my {mon}?")[0]
            giver.declined = say("Oh... Come back if you change your mind.")
            giver.accepted = say(f"My {mon} looks happy already!")
            giver.after = say(f"Take good care of my {mon}!")
            need = f"{giver.name}'s {mon}"
        else:
            item = rng.choice(FETCH_ITEMS)
            giver.gives = f"item:{item}"
            giver.after = say(f"Please take that {item} where it needs to go.")
            need = f"the {item} {giver.name} has"
        if key_kind == "mon":
            mon_gifts += 1
        where_giver = place(giver, giver_town, rng.random() < 0.4)
        chain.block(giver_town.index,
                    "receive" if key_kind in ("item", "mon", "balls") else "fetch")
        chain.steps.append(got)
        gate.needs_flag = got
        if key_kind == "fetch3":
            receiver = chain.person("receiver", needs_flag=got,
                                    sets_flag=f"gave:{gid}", takes=giver.gives)
            receiver_town = rng.choice(holders)
            giver.lines = say(f"Could you take this {item} to {receiver.name}?",
                              speaker=voice)
            receiver.waiting = say(f"I'm waiting for a {item} from {giver.name}.")
            receiver.lines = say(f"The {item} from {giver.name}! Thank you!",
                                 f"I'll tell the people here to let you pass.")
            receiver.after = say("Thanks again for the delivery!")
            place(receiver, receiver_town, False)
            chain.block(receiver_town.index, "deliver")
            chain.steps.append(f"gave:{gid}")
            gate.needs_flag = f"gave:{gid}"
            need = f"a word from {receiver.name}"
        elif key_kind == "fetch":
            gate.takes = giver.gives
            giver.lines = say(f"Could you take this {item} to the person who "
                              f"blocks the way? They're waiting for it.",
                              speaker=voice)
            need = f"the {item} {giver.name} has"
        hint = rng.random() < 0.5
        blocked = ("Sorry, you can't go to the GYM yet." if kind == "gym"
                   else "Sorry, the road ahead is closed.")
        gate.waiting = say(blocked, f"Come back with {need}." if hint
                           else "Come back when you've done what's needed.")
        gate.lines = say("Oh, you did it! Go right ahead!")
        gate.after = gate.lines
        if kind == "gym":
            gym_gate = gate
        else:
            where.gate = gate
        chain.block(where.index, "deliver" if key_kind == "fetch" else "gate")
        if key_kind == "fetch":
            chain.block(where.index, "gate")
        chain.steps.append(f"open:{gid}")
        if rng.random() < 0.5:
            clue_town = rng.choice(holders)
            text = f"{giver.name} lives {where_giver}."
            if rng.random() < 0.5:
                clue = chain.person("clue")
                clue.lines = say(text, "Go and see them.")
                clue_town.people.append(clue)
            else:
                clue_town.signs.append(f"NOTICE\n{text}")
            chain.block(clue_town.index, "clue")

    # Battle gates (trainers) on routes without a gate, and in the gym.
    gym_trainer = gym_guard = None

    def battle_guard(trainer: Person, flag: str) -> Person:
        """The gate person beside a trainer: opens once the trainer is beaten."""
        guard = chain.person("gate", needs_flag=trainer.sets_flag, sets_flag=flag)
        guard.waiting = say("Sorry, you can't pass yet.",
                            f"Beat {trainer.name} first!")
        guard.lines = say("You beat that TRAINER! Go right ahead!")
        guard.after = guard.lines
        return guard

    if battle_gates:
        for number, route in enumerate(routes):
            if route.gate is None and rng.random() < 0.5:
                trainer = chain.person("trainer", is_trainer=True,
                                       sets_flag=f"beat:r{number}")
                trainer.lines = say("You want to get past? Battle me first!")
                trainer.after = say("You beat me fair and square.")
                trainer.defeat = tuple(say("Aww! You beat me!"))
                route.trainers.append(trainer)
                chain.block(route.index, "battle")
                chain.steps.append(trainer.sets_flag)
                route.gate = battle_guard(trainer, f"open:b{number}")
                chain.block(route.index, "gate")
                chain.steps.append(route.gate.sets_flag)
        if rng.random() < 0.5:
            gym_trainer = chain.person("trainer", is_trainer=True,
                                       sets_flag="beat:gym")
            gym_trainer.lines = say("To reach our LEADER, beat me first!")
            gym_trainer.after = say("Go on, the LEADER is waiting.")
            gym_trainer.defeat = tuple(say("I lost! The LEADER is stronger!"))
            chain.block(gym_town.index, "battle")
            chain.steps.append(gym_trainer.sets_flag)
            gym_guard = battle_guard(gym_trainer, "open:gym")
            chain.block(gym_town.index, "gate")
            chain.steps.append(gym_guard.sets_flag)

    # Healing: a Pokemon Center in every town after the first.
    for town in towns:
        if town.index == 0 and rng.random() >= 0.25:
            continue
        site = Site("center", f"{town.name} {CENTER_SUFFIX}")
        nurse = chain.person("nurse", heals=True)
        nurse.lines = say("Welcome to our POKéMON CENTER!")
        nurse.asks = "Would you like me to heal your\nPOKéMON back to perfect health?"
        nurse.declined = say("We hope to see you again!")
        site.people.append(nurse)
        town.sites.append(site)
        chain.block(town.index, "heal")

    # Distractors.
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(("house", "person", "sign", "branch"))
        town = rng.choice(towns)
        if kind == "branch":
            area = branch(town)
            if area is None:
                kind = "house"
            else:
                area.people.append(chain.flavour())
        if kind == "house":
            site = house(town)
            site.people.append(chain.flavour())
            if rng.random() < 0.5:
                site.people.append(chain.flavour())
        elif kind == "person":
            town = rng.choice(towns + routes)
            town.people.append(chain.flavour())
        elif kind == "sign":
            town.signs.append(rng.choice(FLAVOUR_SIGNS))
        chain.block(town.index, "distractor")

    # The home, town signs, route signs and a few people in every town.
    home = Site("home", HOME_NAME)
    home.sign_room = rng.choice(ROOM_SIGNS)
    if rng.random() < 0.5:
        home.people.append(chain.flavour())
    towns[0].sites.insert(0, home)
    for town in towns:
        town.signs.append(f"{town.label()}\n{rng.choice(SLOGANS)}")
        for _ in range(rng.randint(0, 2)):
            town.people.append(chain.flavour())
    for route in routes:
        ends = [other for _, other in route.links]
        route.signs.append(f"{route.label()}\n{ends[0].label()} - {ends[1].label()}")
    for area in branches:
        area.signs.append(f"{area.label()}")

    # The gym and its leader: the goal.
    gym = Site("gym", f"{gym_town.word} Gym", gate=gym_gate)
    leader = chain.person("leader", is_trainer=True, gives=BADGE, sets_flag=BADGE)
    leader.lines = say(f"I'm {leader.name}, the LEADER of this GYM!",
                       "Show me what you and your POKéMON can do!")
    leader.after = say("That BADGE is proof you beat me. Wear it proudly!")
    leader.defeat = tuple(say("I took you for granted. You win!"))
    gym.people.append(leader)
    gym.trainer = gym_trainer
    gym.guard = gym_guard
    gym.sign_statue = f"{gym_town.label()} POKéMON GYM\nLEADER: {leader.name}"
    gym.sign = f"{gym_town.label()} POKéMON GYM"
    gym_town.sites.append(gym)
    chain.block(gym_town.index, "gym")
    chain.steps.append(BADGE)

    if catch:
        # A new name drawn from the catch stream and a seat in the home, so
        # no outdoor layout draw moves from the v2 world's.
        hint_name = Names(catch_rng).person()
        while hint_name in names.used:
            hint_name = Names(catch_rng).person()
        names.used.add(hint_name)
        hint = chain.person("catch_hint", name=hint_name)
        kind = catch_plan["counter"]
        hint.lines = say(
            f"A {kind} type would do well against this gym!",
            "Catch wild POKéMON to build a stronger team.")
        home.people.append(hint)

    # Layout, keys, names.
    group = SIM_GROUPS[seed % len(SIM_GROUPS)]
    areas = towns + routes + branches
    start_home = rng.random() < 0.6
    for area in areas:
        _layout_outdoor(rng, area, start_home and area is towns[0])
    number = 0
    for area in areas:
        area.key = (group, number)
        number += 1
    for area in areas:
        counts = {}
        houses = [site for site in area.sites if site.kind == "house"]
        for site in area.sites:
            site.key = (group, number)
            number += 1
            if site.kind == "house":
                counts["house"] = counts.get("house", 0) + 1
                site.name = (f"{area.name} house" if len(houses) == 1
                             else f"{area.name} house {counts['house']}")

    maps: dict[tuple[int, int], dict] = {}
    people: dict = {}
    signs: dict = {}
    arrivals: dict = {}
    kinds: dict = {}
    encounters: dict = {}
    rates: dict = {}
    heal = []
    respawns: dict = {}
    top = max(route.level for route in routes)
    leader_base_level = top + (1 if catch else 2)

    def raw_of(name: str) -> str:
        return f"Sim{seed}_" + re.sub(r"[^A-Za-z0-9]", "", name.title())

    def add_map(key, name, rows, warps, connections, persons, sign_tiles,
                outdoor_doors, kind) -> None:
        collision = tuple("".join("1" if ch == "#" or (ch == "D" and (x, y) in outdoor_doors)
                                  else "0" for x, ch in enumerate(row))
                          for y, row in enumerate(rows))
        ordered = sorted(persons, key=lambda item: (item[0][1], item[0][0]))
        for local_id, (tile, person) in enumerate(ordered, 1):
            person.local_id = local_id
            people[(key, tile[0], tile[1])] = person
        for tile, text in sorted(sign_tiles.items()):
            signs[(key, tile[0], tile[1])] = say(text)
        maps[key] = {
            "name": name,
            "raw": raw_of(name),
            "id": "MAP_" + re.sub(r"[^A-Z0-9]+", "_", raw_of(name).upper()),
            "width": len(rows[0]),
            "height": len(rows),
            "collision": collision,
            "terrain": tuple(rows),
            "warps": warps,
            "connections": connections,
            # Static object events only: a gate person who leaves is an object
            # event in the state while present (as the Viridian old man is
            # handled dynamically), never a permanent blocker.
            "objects": tuple(tile for tile, person in ordered
                             if person.blocks is None),
            "signs": tuple(sorted(sign_tiles)),
        }
        kinds[key] = kind

    for area in areas:
        rows = ["".join(row) for row in area.grid]
        height, width = len(rows), len(rows[0])
        warps = []
        doors = set()
        for site in area.sites:
            warps.append({"x": site.door[0], "y": site.door[1], "to": site.key,
                          "behavior": DOOR_BEHAVIOR})
            doors.add(site.door)
        connections = []
        for side, other in area.links:
            here = area.gaps[side]
            there = other.gaps[OPPOSITE[side]]
            connections.append({"direction": side, "offset": here - there,
                                "to": other.key})
        persons = []
        for person in area.people + ([area.gate] if area.gate else []) + area.trainers:
            persons.append((area.tiles[id(person)], person))
        for site in area.sites:
            if site.gate is not None:
                persons.append((area.tiles[id(site.gate)], site.gate))
        add_map(area.key, area.name, rows, warps, connections, persons,
                area.sign_tiles, doors, area.kind)
        if area.grass:
            if catch:
                # Keep a hinted-type wild mon honest: only put species of the
                # hinted type in the table when they have a damaging move of
                # that type (the counter species), so the hint never points
                # at a type that cannot attack.
                hint = catch_plan["counter"]
                pool = tuple(
                    species for species in CATCH_WILD_SPECIES
                    if hint not in SPECIES[species]["types"]
                    or species in catch_plan["wild"])
            else:
                pool = ENEMY_SPECIES
            chosen = rng.sample(pool, rng.randint(3, 5))
            table = []
            for slot, rate in enumerate(LAND_SLOT_RATES):
                species = chosen[slot % len(chosen)]
                low = area.level + rng.randint(0, 1)
                table.append((species, low, low + rng.randint(0, 2), rate))
            if catch:
                # Early grass leads with a catchable counter species of the
                # hinted type at a level that can fight the gym leader; the
                # other 2-4 species are the usual varied wild pool. Only the
                # catch RNG stream is used, so the base world layout, its RNG
                # draws and solvability stay unchanged.
                counter_species = catch_rng.choice(catch_plan["wild"])
                others = [species for species in chosen
                          if species != counter_species]
                if len(others) < 2:
                    others = [species for species in CATCH_WILD_SPECIES
                              if species != counter_species][:2]
                counter_low = max(2, min(WORLD_MAX_LEVEL,
                                         leader_base_level))
                counter_high = min(WORLD_MAX_LEVEL, counter_low + 1)
                # The hinted counter species fills the top three slots (rates
                # 20, 20 and 10: half of wild encounters, a reasonable rate
                # to find it on the route); the other 2-4 species keep the
                # remaining slots and their own level ranges.
                fixed = []
                other_index = 0
                for slot, rate in enumerate(LAND_SLOT_RATES):
                    _, olow, ohigh, _ = table[slot]
                    if slot < 3:
                        species, low, high = (counter_species, counter_low,
                                              counter_high)
                    else:
                        species = others[other_index % len(others)]
                        other_index += 1
                        low, high = olow, ohigh
                    fixed.append((species, low, high, rate))
                table = fixed
            encounters[area.key] = table
            rates[area.key] = ENCOUNTER_RATE
        for site in area.sites:
            room, mats, tiles, sign_tiles = _layout_interior(rng, site)
            mat_warps = [{"x": x, "y": y, "to": area.key,
                          "behavior": MAT_BEHAVIOR if index == 1 else MAT_SIDE_BEHAVIOR}
                         for index, (x, y) in enumerate(mats)]
            persons = [(tiles[id(person)], person) for person in site.people]
            if site.trainer is not None:
                persons.append((tiles[id(site.trainer)], site.trainer))
                persons.append((tiles[id(site.guard)], site.guard))
            add_map(site.key, site.name, room, mat_warps, [], persons,
                    sign_tiles, set(), site.kind)
            arrivals[(area.key, site.door[0], site.door[1])] = (site.key,) + mats[1]
            for x, y in mats:
                arrivals[(site.key, x, y)] = (area.key,) + site.door
            if site.kind == "center":
                heal.append((site.key,) + tiles[id(site.people[0])])
                respawns[site.key] = (site.key,) + CENTER_RESPAWN
            if site.kind == "home":
                home_key, home_mats, home_tiles = site.key, mats, tiles

    if start_home:
        free = [(x, y) for y, row in enumerate(maps[home_key]["terrain"])
                for x, ch in enumerate(row)
                if ch == "." and (x, y) not in home_tiles.values()
                and maps[home_key]["collision"][y][x] == "0"
                and (x, y) != (home_mats[1][0], home_mats[1][1] - 1)]
        x, y = rng.choice(free)
        start = (home_key, x, y)
    else:
        door = home.door
        start = (towns[0].key, door[0], door[1] + 1)

    quest = Quest(chain.order(), chain.steps)
    species = (starter if v2 else
               rng.choice(STARTER_SPECIES if first_stage_starter
                          else PLAYER_SPECIES))
    bag, caught = {}, set()
    if catch:
        # Catch-enabled worlds hand the balls over as a gift (no shops or
        # money exist); the starter is the only species already in the dex.
        bag = {}
        caught = {starter}
    elif catchable and sim_catch_enabled():
        # A world that can catch: balls in the start bag (as the start party
        # is given) and its wild species already in the Pokedex, so a catch
        # does not run the dex registration screen (not ported).
        bag = {"poke_balls": [{"item": POKE_BALL_ITEM, "name": POKE_BALL_NAME,
                               "quantity": CATCH_BALLS_START}]}
        caught = {entry[0] for table in encounters.values() for entry in table}
    world = SimWorld(seed=seed, maps=maps, start=start, people=people,
                     signs=signs, encounters=encounters, heal=heal,
                     quest=quest, arrivals=arrivals,
                     start_party=[(species, 5)], encounter_rates=rates,
                     battle_gates=battle_gates, kinds=kinds,
                     bag=bag, caught_species=caught,
                     respawn=(home_key,) + HOME_RESPAWN, respawns=respawns,
                     worldgen_version=worldgen_version,
                     catch_enabled=catch,
                     catch_balls=(catch_balls if catch else 0),
                     gym_type=(catch_plan["gym_type"] if catch else ""),
                     gym_hint_type=(catch_plan["counter"] if catch else ""))
    quest.world = world
    trainers = [(trainer, route.level + 1) for route in routes
                for trainer in route.trainers]
    if gym_trainer is not None:
        trainers.append((gym_trainer, top + 1))
    # The party the quest path guarantees at the gym: the starter plus every
    # required mon gift. The leader's team never exceeds it, so the gym stays
    # a fight the player can win with what the path gives them.
    guaranteed = len(world.start_party) + mon_gifts
    _give_parties(random.Random(f"trainers:{seed}"), trainers, leader,
                  leader_base_level,
                  leader_count=min(2, guaranteed) if v2 else 2)
    if catch:
        leader.party = tuple(
            (catch_rng.choice(catch_plan["leaders"]), level, iv)
            for _species, level, iv in leader.party)
    levels = ([high for table in encounters.values() for _, _, high, _ in table]
              + [level for _, level in world.start_party]
              + [level for person in world.people.values()
                 for _, level, _ in person.party]
              + [int(person.gives.split(":")[2]) for person in world.people.values()
                 if (person.gives or "").startswith("mon:")])
    if max(levels) > WORLD_MAX_LEVEL:
        raise ValueError(f"world {seed} has a mon at level {max(levels)}, "
                         f"past WORLD_MAX_LEVEL {WORLD_MAX_LEVEL}")
    return world


def _give_parties(rng: random.Random, trainers: list[tuple[Person, int]],
                  leader: Person, leader_level: int,
                  leader_count: int = 2) -> None:
    """Class, AI flags, items and a party of 1-2 mons for every trainer and
    ``leader_count`` (default two) for the leader, from ENEMY_SPECIES. A
    separate generator, so worlds without battle gates keep their layouts."""

    def party(level: int, count: int) -> tuple[tuple[int, int, int], ...]:
        return tuple((rng.choice(ENEMY_SPECIES), level + index, TRAINER_IV)
                     for index in range(count))

    for trainer, level in trainers:
        trainer.trainer_class, trainer.female = rng.choice(TRAINER_CLASSES)
        trainer.ai_flags = TRAINER_AI_FLAGS
        trainer.items = ()
        trainer.party = party(level, rng.randint(1, 2))
    leader.trainer_class, leader.female = "LEADER", False
    leader.ai_flags = LEADER_AI_FLAGS
    leader.items = ()
    leader.party = party(leader_level, leader_count)


# -- registering a world with the harness -----------------------------------

_MISSING = object()
_BACKUPS: dict[int, dict] = {}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def register(world: SimWorld) -> None:
    """Add the world's maps to ``maps.MAPS`` (in place) and refresh the
    import-time caches built from it: ``maps.ALIASES``, ``state.MAP_NAMES``,
    ``oracle.MAPS_BY_NAME`` (in place) and ``llm.MAP_NAMES`` (a tuple, so
    rebound). Names the world shares with real maps ("Player's house 1F")
    point at the world until ``unregister``."""
    from .. import llm, maps as maps_module, oracle, state
    clash = [key for key in world.maps if key in maps_module.MAPS]
    if clash:
        raise ValueError(f"map keys already registered: {clash[:3]}")
    backup = {"aliases": {}, "by_name": {}, "llm": llm.MAP_NAMES}
    for key in sorted(world.maps):
        data = world.maps[key]
        maps_module.MAPS[key] = data
        state.MAP_NAMES[key] = data["name"]
        name = data["name"]
        backup["by_name"].setdefault(name, oracle.MAPS_BY_NAME.get(name, _MISSING))
        oracle.MAPS_BY_NAME[name] = key
        for alias in (_norm(name), _norm(data["raw"]), _norm(data["id"])):
            backup["aliases"].setdefault(alias, maps_module.ALIASES.get(alias, _MISSING))
            maps_module.ALIASES[alias] = key
    llm.MAP_NAMES = tuple({data["name"] for data in maps_module.MAPS.values()})
    _BACKUPS[id(world)] = backup


def unregister(world: SimWorld) -> None:
    """Undo ``register``: every table is as it was before."""
    from .. import llm, maps as maps_module, oracle, state
    backup = _BACKUPS.pop(id(world))
    for key in world.maps:
        maps_module.MAPS.pop(key, None)
        state.MAP_NAMES.pop(key, None)
    for name, value in backup["by_name"].items():
        if value is _MISSING:
            oracle.MAPS_BY_NAME.pop(name, None)
        else:
            oracle.MAPS_BY_NAME[name] = value
    for alias, value in backup["aliases"].items():
        if value is _MISSING:
            maps_module.ALIASES.pop(alias, None)
        else:
            maps_module.ALIASES[alias] = value
    llm.MAP_NAMES = backup["llm"]
