"""Decode the current on-screen text from pret-backed buffers.

Addresses from pret `BPRE.ld`:
  gStringVar4          0x02021D18  field message buffer
  gDisplayedStringBattle 0x0202298C battle message buffer

The tables come from pret `charmap.txt` via `spike/gen_text.py`.
"""

from __future__ import annotations

from .emu import Emu
from .text_data import TEXT_CHARS

FIELD_TEXT = 0x02021D18
BATTLE_TEXT = 0x0202298C
FIELD_SIZE = 0x200
BATTLE_SIZE = 0x400
MAX_KEY = max(len(key) for key in TEXT_CHARS)

# The font renders these fullwidth punctuation marks; normalise for text.
PUNCTUATION = str.maketrans({
    "！": "!", "？": "?", "。": ".", "、": ",", "…": "...", "ー": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def decode_message(data: bytes) -> str:
    out: list[str] = []
    index = 0
    while index < len(data):
        if data[index] == 0xFF:  # end of string
            break
        for size in range(min(MAX_KEY, len(data) - index), 0, -1):
            key = bytes(data[index:index + size])
            if key in TEXT_CHARS:
                out.append(TEXT_CHARS[key])
                index += size
                break
        else:
            out.append("?")
            index += 1
    return "".join(out).translate(PUNCTUATION).strip()


def read_current_text(emu: Emu, in_battle: bool, text_state: int) -> tuple[str | None, str | None]:
    """Return the current box text and its source, or (None, None)."""
    if not text_state:
        return None, None
    if in_battle:
        text = decode_message(emu.read_bytes(BATTLE_TEXT, BATTLE_SIZE))
        source = "battle"
    else:
        text = decode_message(emu.read_bytes(FIELD_TEXT, FIELD_SIZE))
        source = "field"
    return (text or None), source


class TextTracker:
    """Return a box's text once, then only when it changes or reopens."""

    def __init__(self) -> None:
        self.last_text: str | None = None
        self.last_active = False

    def update(self, state: dict) -> str | None:
        text = state.get("text")
        active = bool(state.get("text_active"))
        new = bool(text) and (not self.last_active or text != self.last_text)
        self.last_text = text
        self.last_active = active
        return text if new else None
