"""Explorer for FireRed save states.

Examples:
    .venv/bin/python spike/explore.py bedroom
    .venv/bin/python spike/explore.py fixture_bag \
        --rom "scratch/fixture/Pokemon FireRed.gba"
    .venv/bin/python spike/explore.py --diff sign_open sign_closed
    .venv/bin/python spike/explore.py --bytes 0x02024284 0x40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokellmon.emu import Emu  # noqa: E402
from pokellmon.state import read_state  # noqa: E402

DEFAULT_ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"


def spans(a: bytes, b: bytes, limit: int = 20) -> list[tuple[int, int]]:
    out = []
    start = None
    for index in range(min(len(a), len(b))):
        if a[index] != b[index]:
            if start is None:
                start = index
        elif start is not None:
            out.append((start, index))
            start = None
    if start is not None:
        out.append((start, min(len(a), len(b))))
    return out[:limit]


def hexdump(data: bytes, base: int) -> None:
    for offset in range(0, len(data), 16):
        chunk = data[offset:offset + 16]
        hexes = " ".join(f"{byte:02x}" for byte in chunk)
        print(f"{base + offset:08x}  {hexes:<47}  {''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", nargs="?", help="state name in states/")
    parser.add_argument("--rom", default=str(DEFAULT_ROM))
    parser.add_argument("--states", default=str(ROOT / "states"))
    parser.add_argument("--diff", nargs=2, metavar=("A", "B"), help="diff RAM between two states")
    parser.add_argument("--bytes", nargs=2, metavar=("ADDR", "LEN"), help="hex dump memory")
    parser.add_argument("--hash", action="store_true", help="print the full-RAM hash")
    args = parser.parse_args()

    emu = Emu(args.rom, load_save=True, states_dir=args.states)

    if args.diff:
        first, second = args.diff
        emu.load_state(first)
        a = (emu.region("wram"), emu.region("iwram"))
        emu.load_state(second)
        b = (emu.region("wram"), emu.region("iwram"))
        for index, name in enumerate(("wram", "iwram")):
            changed = spans(a[index], b[index])
            print(f"{name}: {len(changed)} span(s) shown")
            base = 0x02000000 if name == "wram" else 0x03000000
            for start, end in changed:
                print(f"  {base + start:#010x}-{base + end:#010x}  ({end - start} bytes)")
        return

    if args.bytes:
        address = int(args.bytes[0], 0)
        length = int(args.bytes[1], 0)
        hexdump(emu.read_bytes(address, length), address)
        return

    if not args.state:
        parser.error("state name or --diff/--bytes required")
    emu.load_state(args.state)
    data = read_state(emu)
    data["frame"] = emu.frame_counter
    if args.hash:
        data["ram_hash"] = emu.ram_hash()
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
