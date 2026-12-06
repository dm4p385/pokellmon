"""Decode the current on-screen text from pret-backed buffers.

Addresses from pret `BPRE.ld`:
  gStringVar4            0x02021D18  field message buffer
  gDisplayedStringBattle 0x0202298C  battle message buffer

The message printer is `sTextPrinters[0]` in pret `src/text_printer.c`
(`sTempTextPrinter` sits immediately before it). The array is static, so its
runtime address was located by scanning EWRAM for a printer whose
``currentChar`` points into the text buffers.
"""

from __future__ import annotations

from .emu import Emu
from .text_data import TEXT_CHARS

FIELD_TEXT = 0x02021D18
BATTLE_TEXT = 0x0202298C
FIELD_SIZE = 0x400
BATTLE_SIZE = 0x400
TEXT_PRINTERS = 0x02020034  # sTextPrinters[0]
PRINTER_CURRENT_CHAR = 0x00
PRINTER_ACTIVE = 0x1B  # TextPrinter.active: 1 while letters are still typing
PRINTER_STATE = 0x1C
# RENDER_STATE_WAIT and RENDER_STATE_CLEAR: the page is typed, waiting for A.
PRINTER_WAITING = (1, 2)
PRINTER_SIZE = 0x24  # sizeof(struct TextPrinter)
SCREEN_PRINTER = 1   # the printer full-screen messages (the blackout's) use
MAX_KEY = max(len(key) for key in TEXT_CHARS)

# 0xFC is the line-scroll control (\l). It is not a glyph, but it is valid
# message data; emit a newline instead of marking the page undecodable.
CONTROL = {0xFC: "\n"}

# The font renders these fullwidth punctuation marks; normalise for text.
PUNCTUATION = str.maketrans({
    "！": "!", "？": "?", "。": ".", "、": ",", "…": "...", "ー": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def decode_page(data: bytes) -> tuple[str, bool]:
    """Decode one page and report whether every byte was decodable.

    A page with any unknown glyph or control byte is invalid. The journal
    drops invalid pages rather than storing ``?`` placeholders.
    """
    out: list[str] = []
    valid = True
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
            value = data[index]
            if value in CONTROL:
                out.append(CONTROL[value])
            else:
                out.append("?")
                valid = False
            index += 1
    text = "".join(out).translate(PUNCTUATION).strip()
    return text, valid


def decode_message(data: bytes) -> str:
    return decode_page(data)[0]


def _visible_page(emu: Emu, buffer: int, size: int) -> tuple[str, int, bool]:
    raw = emu.read_bytes(buffer, size)
    current = emu.read_u32(TEXT_PRINTERS + PRINTER_CURRENT_CHAR)
    state = emu.read_u8(TEXT_PRINTERS + PRINTER_STATE)
    offset = current - buffer
    if not 0 <= offset <= len(raw):
        text, _valid = decode_page(raw)
        return text, 1, False

    page = raw[:offset].count(b"\xfb") + 1
    start = raw.rfind(b"\xfb", 0, offset) + 1
    end = offset
    if state == 2 and page > 1:
        # The printer is waiting at a page break; the screen still shows the
        # previous page until the player advances.
        page -= 1
        end = raw.rfind(b"\xfb", 0, start)
        start = raw.rfind(b"\xfb", 0, end) + 1
    text, valid = decode_page(raw[start:end])
    return text, page, valid


def read_current_text(emu: Emu, in_battle: bool,
                      text_state: int
                      ) -> tuple[str | None, str | None, int | None, bool]:
    """Return the visible page text, source, 1-based page and validity."""
    if not text_state:
        return None, None, None, False
    if in_battle:
        text, page, valid = _visible_page(emu, BATTLE_TEXT, BATTLE_SIZE)
        source = "battle"
    else:
        text, page, valid = _visible_page(emu, FIELD_TEXT, FIELD_SIZE)
        source = "field"
    return (text or None), source, page, valid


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
