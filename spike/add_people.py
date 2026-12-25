"""Fill a save's remembered people from the pages its own run had shown.

    .venv/bin/python spike/add_people.py SAVE_STEM NEW_STEM RUN_TAG[,RUN_TAG]

Saves made before people were remembered (WorldMemory.people) lack them. Only
CHECKLIST lines the player had already been shown are used, up to the save's
step, by the same rule: the last spot, dropped once that spot was on screen
without them.
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pokellmon.maps import MAPS  # noqa: E402
from pokellmon.world import (WINDOW_DOWN, WINDOW_LEFT, WINDOW_RIGHT,  # noqa: E402
                             WINDOW_UP)

stem, new, tags = sys.argv[1:4]
folder = ROOT / "states/resume"
data = json.loads((folder / f"{stem}.json").read_text())
keys = {info["name"]: key for key, info in MAPS.items()}
people: dict[tuple, dict[str, list[int]]] = {}
for tag in tags.split(","):
    for line in (ROOT / f"states/pilot/{tag}.jsonl").open():
        row = json.loads(line)
        if row["step"] > data["step"]:
            break
        page = row.get("prompt") or ""
        place = re.search(r"^Location: (.+) \((\d+), (\d+)\)$", page, re.M)
        if not place or "== CHECKLIST ==" not in page:
            continue
        name, x, y = place[1], int(place[2]), int(place[3])
        block = page.split("== CHECKLIST ==")[1].split("\n== ")[0]
        shown = {m[1]: [int(m[2]), int(m[3])] for m in re.finditer(
            r"^N(\d+)  \S.*?\((\d+),(\d+)\)", block, re.M)}
        spots = people.setdefault(keys[name], {})
        for who, (px, py) in list(spots.items()):
            if (who not in shown and -WINDOW_LEFT <= px - x <= WINDOW_RIGHT
                    and -WINDOW_UP <= py - y <= WINDOW_DOWN):
                del spots[who]
        spots.update(shown)
data["world"]["people"] = {f"{k[0]},{k[1]}": v for k, v in people.items()}
(folder / f"{new}.json").write_text(json.dumps(data))
shutil.copy(folder / f"{stem}.state", folder / f"{new}.state")
print(data["step"], {MAPS[k]["name"]: v for k, v in people.items()})
