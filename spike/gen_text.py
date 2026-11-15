"""Generate src/pokellmon/text_data.py from pret's charmap.txt.

Run after fetching scratch/pret/charmap.txt:
    .venv/bin/python spike/gen_text.py

Only text characters and text symbols are kept. Sound, music, font and palette
macros in the charmap are not dialogue text. Single-byte Latin entries win over
duplicate kana entries (the English game uses the Latin glyphs).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARMAP = ROOT / "scratch/pret/charmap.txt"
OUT = ROOT / "src/pokellmon/text_data.py"

TEXT_SYMBOLS = {
    "PK": "Pk",
    "PKMN": "Pokemon",
    "POKEBLOCK": "Pokeblock",
    "LV": "Lv",
    "UP_ARROW": "^",
    "DOWN_ARROW": "v",
    "LEFT_ARROW": "<",
    "RIGHT_ARROW": ">",
    "SUPER_ER": "",
    "SUPER_E": "",
    "SUPER_RE": "",
    "STRING": "{STRING}",
}

SKIP_PREFIXES = (
    "SE_", "MUS_", "FONT_", "PALETTE", "COLOR_", "DYNAMIC_", "LIGHT_",
    "BG_", "CRY_", "PLAY_", "SOUND", "TEMPO", "VOLUME", "PAN", "PRIORITY",
    "EMOJI_", "UNK",
)


def unescape(value: str) -> str:
    return (value.replace("\\n", "\n").replace("\\l", "\n")
            .replace("\\p", "\n\n").replace("\\'", "'").replace("\\\\", "\\"))


def main() -> None:
    entries: dict[bytes, str] = {}
    for line in CHARMAP.read_text(encoding="utf-8").splitlines():
        line = line.split("@")[0].strip()
        if "=" not in line:
            continue
        left, right = line.split("=", 1)
        left, right = left.strip(), right.strip()
        try:
            key = bytes(int(part, 16) for part in right.split())
        except ValueError:
            continue
        if left.startswith("'") and left.endswith("'"):
            text = unescape(left[1:-1])
            if len(key) == 1:
                entries.setdefault(key, text)  # first Latin entry wins
            else:
                entries[key] = text
        elif left in TEXT_SYMBOLS:
            entries.setdefault(key, TEXT_SYMBOLS[left])
        elif left.startswith(SKIP_PREFIXES):
            continue
        # other named macros are control codes, not text

    lines = [
        '"""Generated from pret charmap.txt by spike/gen_text.py. Do not edit."""',
        "",
        "TEXT_CHARS = {",
    ]
    for key in sorted(entries, key=lambda item: (len(item), item)):
        lines.append(f"    {key!r}: {entries[key]!r},")
    lines += ["}", "", ""]
    OUT.write_text("\n".join(lines))
    print(f"{OUT}: {len(entries)} entries")


if __name__ == "__main__":
    main()
