"""Build the FireRed/Emerald game text corpus and name tables for the leak filter.

Downloads text-only files from pret/pokefirered and pret/pokeemerald via the
GitHub tree API + raw.githubusercontent.com (no ROMs, no binaries), extracts
every .string in map scripts / text files, decodes pret control codes, and
writes:

  states/corpus/game_text.jsonl       game, file, label, text
  states/corpus/real_names.json       {people, places, key_items, badges, teams}
  states/corpus/allowed_mechanics.json {items, species, moves, types, hms, places}

Raw downloads are cached under scratch/decode_src/full/.
"""
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "scratch", "decode_src", "full")
OUT_DIR = os.path.join(ROOT, "states", "corpus")
REPOS = {"firered": "pokefirered", "emerald": "pokeemerald"}
UA = {"User-Agent": "pokellmon-corpus-builder"}


def fetch(url, dest=None, tries=3, timeout=40):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            data = urllib.request.urlopen(req, timeout=timeout).read()
            if dest:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                tmp = dest + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, dest)
            return data.decode("utf-8", "replace")
        except Exception as e:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def get_tree(repo, game):
    cache = os.path.join(CACHE, f"_tree_{game}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    url = f"https://api.github.com/repos/pret/{repo}/git/trees/master?recursive=1"
    d = json.loads(fetch(url, timeout=60))
    os.makedirs(CACHE, exist_ok=True)
    json.dump(d, open(cache, "w"))
    return d


def cached_raw(repo, path, game):
    dest = os.path.join(CACHE, game, path)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return open(dest, encoding="utf-8", errors="replace").read()
    url = f"https://raw.githubusercontent.com/pret/{repo}/master/{path}"
    return fetch(url, dest)


def wanted_paths(paths):
    out = []
    for p in paths:
        if re.match(r"^data/maps/[^/]+/(scripts|text)\.inc$", p):
            out.append(p)
        elif re.match(r"^data/text/[^/]+\.inc$", p):
            out.append(p)
        elif p in (
            "src/data/region_map/region_map_sections.json",
            "src/data/trainers.h",
            "src/data/items.h",
            "src/data/items.json",
            "src/data/text/species_names.h",
            "src/data/text/move_names.h",
        ):
            out.append(p)
    return sorted(set(out))


# ---------------------------------------------------------------- text parsing
BRACE_MAP = {
    "PLAYER": "PLAYER",
    "RIVAL": "RIVAL",
    "PKMN": "POKéMON",
    "POKEBLOCK": "POKéBLOCK",
}


def decode_text(raw):
    s = raw
    s = s.replace("\\e", "é")
    s = s.replace("\\n", " ").replace("\\l", " ").replace("\\p", " ")
    s = s.replace("$", "")

    def brace(m):
        inner = m.group(1).strip()
        key = inner.split()[0] if inner else ""
        return BRACE_MAP.get(key, "")

    s = re.sub(r"\{([^}]*)\}", brace, s)
    s = re.sub(r"\\[A-Za-z]", "", s)
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)::?\s*(?:@.*)?$")
STRING_RE = re.compile(r'\.string\s+"([^"]*)"')


def parse_inc(text):
    items = []
    label = None
    pieces = []

    def flush():
        if label and pieces:
            t = decode_text("".join(pieces))
            if t:
                items.append((label, t))

    for raw in text.splitlines():
        line = raw.strip()
        m = LABEL_RE.match(line)
        if m:
            flush()
            label = m.group(1)
            pieces = []
            continue
        ms = STRING_RE.search(line)
        if ms and label is not None:
            pieces.append(ms.group(1))
    flush()
    return items


# ---------------------------------------------------------------- names
def add_name(container, name):
    if not name:
        return
    name = name.strip()
    if not name or set(name) <= set("?"):
        return
    container.add(name.upper() if len(name.split()) == 1 else name.upper())


def extract_trainer_names(text):
    names = set()
    for m in re.finditer(r'\.trainerName\s*=\s*_\(\s*"([^"]*)"\s*\)', text):
        n = m.group(1).strip()
        if not n or set(n) <= set("?"):
            continue
        if len(n) > 24 or "\n" in n:
            continue
        names.add(n)
    return names


def extract_emerald_key_items(text):
    names = set()
    for m in re.finditer(r"\[ITEM_[A-Z0-9_]+\]\s*=\s*\{(.*?)\n\s*\},", text, re.S):
        block = m.group(1)
        if "POCKET_KEY_ITEMS" not in block:
            continue
        mn = re.search(r'\.name\s*=\s*_\(\s*"([^"]*)"\s*\)', block)
        if mn and mn.group(1) and set(mn.group(1)) > set("?"):
            names.add(mn.group(1))
    return names


def extract_firered_items(text):
    key, other = set(), set()
    try:
        d = json.loads(text)
    except Exception:
        return key, other
    for it in d.get("items", []):
        n = (it.get("english") or "").strip()
        if not n or set(n) <= set("?"):
            continue
        if n.startswith("HM") or n.startswith("TM"):
            other.add(n)
            continue
        if it.get("pocket") == "POCKET_KEY_ITEMS" or it.get("importance") == 1:
            key.add(n)
        else:
            other.add(n)
    return key, other


def extract_quoted(text):
    return [m.group(1).strip() for m in re.finditer(r'_\(\s*"([^"]*)"\s*\)', text)]


def extract_h_names(text):
    return [m.group(1).strip() for m in re.finditer(r'#define\s+\w+\s+_\(\s*"([^"]*)"\s*\)', text)]


# Curated additions that are not cleanly available from the name tables.
EXTRA_PLACES = [
    "SILPH CO.", "SILPH CO", "S.S. ANNE", "SS ANNE", "S.S. TIDAL", "SS TIDAL",
    "MT. MOON", "MT MOON", "POKéMON TOWER", "POKEMON TOWER", "INDIGO PLATEAU",
    "VICTORY ROAD", "SEAFOAM ISLANDS", "ROCK TUNNEL", "POWER PLANT",
    "DIGLETT'S CAVE", "CERULEAN CAVE", "SAFARI ZONE", "CINNABAR MANSION",
    "POKéMON MANSION", "DRAGON'S DEN", "ICE PATH", "WHIRL ISLANDS",
    "SKY PILLAR", "CAVE OF ORIGIN", "SPROUT TOWER", "MT. PYRE", "MT PYRE",
    "MT. CHIMNEY", "MT CHIMNEY", "PETALBURG WOODS", "RUSTURF TUNNEL",
    "METEOR FALLS", "GRANITE CAVE", "FIERY PATH", "JAGGED PASS", "SHOAL CAVE",
    "NEW MAUVILLE", "ABANDONED SHIP", "ANCIENT TOMB", "DESERT RUINS",
    "ISLAND CAVE", "ARTISAN CAVE", "ALTERING CAVE", "VICTORY ROAD",
    "POKéMON LEAGUE", "POKEMON LEAGUE", "INDIGO PLATEAU", "SILPH COMPANY",
    "GAME CORNER", "CELADON GAME CORNER", "MAUVILLE GAME CORNER",
]

EXTRA_PEOPLE = [
    "OAK", "BIRCH", "ELM", "MR. FUJI", "MR FUJI", "BILL", "DAISY", "DELIA",
    "BROCK", "MISTY", "LT. SURGE", "LT SURGE", "ERIKA", "KOGA", "SABRINA",
    "BLAINE", "GIOVANNI", "LANCE", "LORELEI", "BRUNO", "AGATHA", "BLUE",
    "RED", "ARCHIE", "MAXIE", "STEVEN", "WALLACE", "NORMAN", "WALLY",
    "BRENDAN", "PROFESSOR OAK", "PROFESSOR BIRCH", "PROFESSOR ELM",
    "PROF. OAK", "PROF. BIRCH", "PROF. ELM", "TEAM ROCKET", "TEAM MAGMA",
    "TEAM AQUA", "AQUA", "MAGMA", "ROCKET",
]

EXTRA_KEY_ITEMS = [
    "OAK'S PARCEL", "OAKS PARCEL", "PARCEL", "SILPH SCOPE", "POKé FLUTE",
    "POKE FLUTE", "DEVON GOODS", "DEVON SCOPE", "SS TICKET", "S.S. TICKET",
    "MYSTIC TICKET", "AURORA TICKET", "EON TICKET", "TRI PASS", "OLD AMBER",
    "HELIX FOSSIL", "DOME FOSSIL", "ROOT FOSSIL", "CLAW FOSSIL", "OLD SEA MAP",
    "LETTER", "MACH BIKE", "ACRO BIKE", "BICYCLE", "COIN CASE", "SILPH CO. KEY",
    "SILPH KEY", "CARD KEY", "LIFT KEY", "SECRET KEY", "BASEMENT KEY",
    "STORAGE KEY", "BIKE VOUCHER", "TOWN MAP", "POKéDEX", "POKéNAV",
    "WAILMER PAINT", "SCANNER", "GO-GOGGLES", "BLUE ORB", "RED ORB", "METEORITE",
    "POKéMON BOX LINK", "TEACHY TV", "VS SEEKER", "DOWSING MACHINE",
    "FAME CHECKER", "EXP. SHARE", "POWDER JAR", "SQUIRT BOTTLE", "SPRAYduck",
    "OAK'S LETTER", "LETTER TO STEVEN", "STEVEN'S LETTER", "BIRCH'S BAG",
]

BADGES = [
    "BOULDER BADGE", "CASCADE BADGE", "THUNDER BADGE", "RAINBOW BADGE",
    "SOUL BADGE", "MARSH BADGE", "VOLCANO BADGE", "EARTH BADGE",
    "STONE BADGE", "KNUCKLE BADGE", "DYNAMO BADGE", "HEAT BADGE",
    "BALANCE BADGE", "FEATHER BADGE", "MIND BADGE", "RAIN BADGE",
]

HMS = ["CUT", "FLY", "SURF", "STRENGTH", "FLASH", "WHIRLPOOL", "ROCK SMASH",
       "WATERFALL", "DIVE", "ROCK CLIMB"]
TYPES = [
    "NORMAL", "FIRE", "WATER", "ELECTRIC", "GRASS", "ICE", "FIGHTING", "POISON",
    "GROUND", "FLYING", "PSYCHIC", "BUG", "ROCK", "GHOST", "DRAGON", "DARK",
    "STEEL", "FAIRY",
]
MECHANIC_PLACES = (
    ["POKéMON CENTER", "POKEMON CENTER", "POKéMON MART", "POKEMON MART",
     "POKéMART", "POKEMART", "MART", "GYM", "POKéMON GYM", "POKEMON GYM",
     "POKéMON LEAGUE", "POKEMON LEAGUE", "POKé BALL", "POKE BALL", "GREAT BALL",
     "ULTRA BALL", "MASTER BALL", "POTION", "SUPER POTION", "HYPER POTION",
     "MAX POTION", "FULL RESTORE", "REVIVE", "ANTIDOTE", "PARALYZE HEAL",
     "AWAKENING", "BURN HEAL", "ICE HEAL", "FULL HEAL", "ETHER", "MAX ETHER",
     "ELIXIR", "MAX ELIXIR", "RARE CANDY", "REPEL", "SUPER REPEL", "MAX REPEL",
     "ESCAPE ROPE", "FRESH WATER", "SODA POP", "LEMONADE", "MOOMOO MILK",
     "ORAN BERRY", "SITRUS BERRY", "CHERI BERRY", "PECHA BERRY", "RAWST BERRY",
     "POKéMON", "POKEMON", "TRAINER", "GYM LEADER", "ELITE FOUR"]
)


# Ambiguous single English words that are also player/trainer names or key
# items: matching them case-insensitively would reject invented scenarios
# ("a BLUE ribbon", "I hope", "tea", "parcel", "scanner", ...).
EXCLUDED_AMBIGUOUS = {
    "BLUE", "RED", "MAY", "DAWN", "DUSTY", "HOPE", "ROSE", "BILL", "MARK",
    "PAT", "RICH", "DREW", "GRACE", "EARL", "ART", "DON", "GUY", "SUE", "KAY",
    "ANN", "DAN", "BEN", "ED", "AL", "BEAU", "BECK", "COLE", "DALE", "DEAN",
    "JACK", "AQUA", "MAGMA", "ROCKET",
    "UNDERWATER", "TEA", "LETTER", "PARCEL", "RUBY", "SAPPHIRE", "SCANNER",
    "METEORITE", "BICYCLE", "GOOD ROD", "OLD ROD", "SUPER ROD",
    "POKéMON LEAGUE", "POKEMON LEAGUE", "POKÉMON LEAGUE",
    "POKéMON CENTER", "POKEMON CENTER", "POKÉMON CENTER",
    "POKéMON MART", "POKEMON MART", "POKÉMON MART", "MART", "GYM",
}


def clean_name_list(names, drop_ambiguous=False):
    out = set()
    for n in names:
        n = re.sub(r"\{[^}]*\}", "", n)
        n = re.sub(r"\s+", " ", n).strip()
        if not n or set(n) <= set("?"):
            continue
        if drop_ambiguous and n.upper() in EXCLUDED_AMBIGUOUS:
            continue
        out.add(n)
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files_by_game = {}
    for game, repo in REPOS.items():
        tree = get_tree(repo, game)
        paths = [x["path"] for x in tree["tree"] if x["type"] == "blob"]
        files_by_game[game] = wanted_paths(paths)

    jobs = []
    for game, repo in REPOS.items():
        for p in files_by_game[game]:
            jobs.append((game, repo, p))
    print(f"downloading {len(jobs)} text files ...", flush=True)

    def work(job):
        game, repo, p = job
        try:
            return job, cached_raw(repo, p, game)
        except Exception as e:
            return job, ("ERROR", str(e))

    contents = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, (job, text) in enumerate(ex.map(work, jobs), 1):
            if isinstance(text, tuple):
                print("FAILED", job, text[1], file=sys.stderr)
                continue
            contents[job] = text
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    # ---- corpus
    rows = []
    seen = set()
    for (game, repo, p), text in sorted(contents.items()):
        if not (p.startswith("data/maps/") or p.startswith("data/text/")):
            continue
        for label, t in parse_inc(text):
            key = (game, p, label, t)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"game": game, "file": p, "label": label, "text": t})

    corpus_path = os.path.join(OUT_DIR, "game_text.jsonl")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {g: sum(1 for r in rows if r["game"] == g) for g in REPOS}
    print("corpus:", len(rows), counts)

    # ---- mechanics from tables
    allowed_items, allowed_species, allowed_moves = set(), set(), set()
    places, people, key_items = set(EXTRA_PLACES), set(EXTRA_PEOPLE), set(EXTRA_KEY_ITEMS)
    key_items_from_table = set()

    for game, repo in REPOS.items():
        base = os.path.join(CACHE, game)
        rms = os.path.join(base, "src/data/region_map/region_map_sections.json")
        if os.path.exists(rms):
            d = json.load(open(rms, encoding="utf-8"))
            for sec in d.get("map_sections", []):
                nm = sec.get("name")
                if nm:
                    add_name(places, nm)
        tr = os.path.join(base, "src/data/trainers.h")
        if os.path.exists(tr):
            for n in extract_trainer_names(open(tr, encoding="utf-8").read()):
                add_name(people, n)
        if game == "emerald":
            ih = os.path.join(base, "src/data/items.h")
            if os.path.exists(ih):
                key_items_from_table |= extract_emerald_key_items(open(ih, encoding="utf-8").read())
        else:
            ij = os.path.join(base, "src/data/items.json")
            if os.path.exists(ij):
                k, o = extract_firered_items(open(ij, encoding="utf-8").read())
                key_items_from_table |= k
                allowed_items |= o
        for fname, bucket in (
            ("src/data/text/species_names.h", allowed_species),
            ("src/data/text/move_names.h", allowed_moves),
        ):
            fp = os.path.join(base, fname)
            if os.path.exists(fp):
                bucket.update(clean_name_list(extract_quoted(open(fp, encoding="utf-8").read())))

    key_items |= key_items_from_table
    # Allowed mechanics: non-key items, species, moves, types, HMs, common places.
    allowed_items = clean_name_list(allowed_items)
    # Drop placeholder / non mechanic strings
    allowed_items = {
        x for x in allowed_items
        if x.upper() not in {"????????", "NONE", "POKéMON", "POKEMON"}
        and not x.upper().startswith(("HM", "TM"))
    }
    # Remove key item names that accidentally landed in the non-key bucket.
    allowed_items -= {x for x in allowed_items if x in key_items}
    allowed_species = clean_name_list(allowed_species) - {"????????"}
    allowed_moves = clean_name_list(allowed_moves) - {"????????"}

    allowed_mechanics = {
        "items": sorted(allowed_items),
        "species": sorted(allowed_species),
        "moves": sorted(allowed_moves),
        "types": sorted(TYPES),
        "hms": sorted(HMS),
        "mechanics_terms": sorted(set(MECHANIC_PLACES)),
    }

    # Remove mechanics-only names from the real-name lists (they are allowed).
    mechanics_norm = set()
    for v in allowed_mechanics.values():
        for x in v:
            mechanics_norm.add(x)
    for field in (places, key_items, people):
        field -= mechanics_norm
    # People table sometimes has generic "TRAINER"/"GRUNT"/classes; keep personal names.
    people = clean_name_list(people, drop_ambiguous=True)
    places = clean_name_list(places, drop_ambiguous=True)
    key_items = clean_name_list(key_items, drop_ambiguous=True)

    real_names = {
        "people": sorted(people),
        "places": sorted(places),
        "key_items": sorted(key_items),
        "badges": sorted(set(BADGES)),
        "teams": sorted({"TEAM ROCKET", "TEAM MAGMA", "TEAM AQUA"}),
    }

    json.dump(allowed_mechanics, open(os.path.join(OUT_DIR, "allowed_mechanics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(real_names, open(os.path.join(OUT_DIR, "real_names.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("names:", {k: len(v) for k, v in real_names.items()})
    print("mechanics:", {k: len(v) for k, v in allowed_mechanics.items()})


if __name__ == "__main__":
    main()
