"""Headless mGBA wrapper for the FireRed spike.

Only the operations the spike needs: load a ROM, step frames, press buttons,
save/load states, read memory and take screenshots.

This is a seed for the harness's emulator layer, not the harness.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import mgba.core
import mgba.image
import mgba.log
from mgba._pylib import ffi, lib
from mgba.vfs import open as vfs_open

# mGBA key bits, in the order mGBA expects them.
KEYS = {
    "a": 0,
    "b": 1,
    "select": 2,
    "start": 3,
    "right": 4,
    "left": 5,
    "up": 6,
    "down": 7,
    "r": 8,
    "l": 9,
}

# Bus address, size and pointer field for regions we read in bulk.
RAM_REGIONS = {
    "wram": (0x02000000, 0x40000),
    "iwram": (0x03000000, 0x8000),
}


class Emu:
    def __init__(self, rom: str | Path, *, load_save: bool = False,
                 states_dir: str | Path = "states", quiet: bool = True,
                 strict: bool = False) -> None:
        self.rom = Path(rom)
        self.states_dir = Path(states_dir)
        self.states_dir.mkdir(parents=True, exist_ok=True)
        self.strict = strict
        if quiet:
            mgba.log.silence()

        core = mgba.core.load_path(str(self.rom))
        if core is None:
            raise RuntimeError(f"mGBA could not load {self.rom}")
        self.core = core
        # Read-only per-frame hook for the Step 3b live view. It must not
        # step frames, take snapshots or write memory.
        self.frame_hook = None
        # Audio is drained by the live view; the buffers are output only.
        self.audio_channels = None
        self.audio_rate = 0

        # The game's .sav sits beside the ROM. autoload_save() reads and later
        # writes that file, so only ever point this at a scratch copy.
        if load_save and not self.core.autoload_save():
            raise RuntimeError(f"mGBA could not load the save beside {self.rom}")

        # This build only renders into a buffer attached before reset; calling
        # set_video_buffer() afterwards is silently ignored.
        width, height = self.core.desired_video_dimensions()
        self.screen = mgba.image.Image(width, height)
        self.core.set_video_buffer(self.screen)
        self.core.reset()

    # -- time -------------------------------------------------------------

    def step(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.core.run_frame()
            if self.frame_hook is not None:
                self.frame_hook(self.core.frame_counter)

    run = step

    @property
    def frame_counter(self) -> int:
        return self.core.frame_counter

    # -- input ------------------------------------------------------------

    @staticmethod
    def _bits(keys: str | Iterable[str]) -> list[int]:
        if isinstance(keys, str):
            keys = [keys]
        bits = []
        for key in keys:
            try:
                bits.append(KEYS[key.lower()])
            except KeyError:
                raise ValueError(f"unknown key {key!r}, expected one of {sorted(KEYS)}")
        return bits

    def hold(self, keys: str | Iterable[str]) -> None:
        self.core.set_keys(raw=sum(1 << bit for bit in self._bits(keys)))

    def release(self, keys: str | Iterable[str]) -> None:
        self.core.clear_keys(raw=sum(1 << bit for bit in self._bits(keys)))

    def press(self, keys: str | Iterable[str], frames: int = 2) -> None:
        """Hold keys for `frames` frames, then release them."""
        self.hold(keys)
        self.step(frames)
        self.release(keys)

    # -- memory -----------------------------------------------------------

    def _guard(self, operation: str) -> None:
        if self.strict:
            raise RuntimeError(
                f"strict mode: {operation} is not allowed during a run")

    def read_u8(self, address: int) -> int:
        return self.core.memory.u8[address]

    def write_u8(self, address: int, value: int) -> None:
        self._guard("a memory write")
        self.core._core.busWrite8(self.core._core, address, value)

    def write_u16(self, address: int, value: int) -> None:
        self._guard("a memory write")
        self.core._core.busWrite16(self.core._core, address, value)

    def read_u16(self, address: int) -> int:
        return self.core.memory.u16[address]

    def read_u32(self, address: int) -> int:
        return self.core.memory.u32[address]

    def read_bytes(self, address: int, size: int) -> bytes:
        for name, (base, length) in RAM_REGIONS.items():
            if base <= address and address + size <= base + length:
                pointer = getattr(self.core._native.memory, name)
                return bytes(ffi.buffer(pointer, length)[address - base:address - base + size])
        return bytes(self.core.memory.u8[address:address + size])

    def region(self, name: str) -> bytes:
        base, size = RAM_REGIONS[name]
        return self.read_bytes(base, size)

    def ram_hash(self) -> str:
        digest = hashlib.sha256()
        for name in RAM_REGIONS:
            digest.update(self.region(name))
        return digest.hexdigest()

    # -- states -----------------------------------------------------------

    def save_state(self, name: str) -> Path:
        # Python VFile state loading deadlocks in this build, so use the raw
        # core state format for both directions.
        return self.save_state_to(self.states_dir / f"{name}.state")

    def save_state_to(self, path: str | Path) -> Path:
        """Write a raw state file to an explicit path (setup/evidence only)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.core.save_raw_state()
        path.write_bytes(bytes(ffi.buffer(state)))
        return path

    def snapshot(self) -> bytes:
        self._guard("a snapshot")
        state = self.core.save_raw_state()
        return bytes(ffi.buffer(state))

    def restore(self, data: bytes) -> None:
        self._guard("a restore")
        state = ffi.new("unsigned char[]", data)
        if not self.core.load_raw_state(state):
            raise RuntimeError("could not restore snapshot")

    def load_state(self, name: str) -> None:
        self.load_state_from(self.states_dir / f"{name}.state")

    def load_state_from(self, path: str | Path) -> None:
        path = Path(path)
        state = ffi.new("unsigned char[]", path.read_bytes())
        if not self.core.load_raw_state(state):
            raise RuntimeError(f"mGBA could not load {path}")

    def _write_png(self, path: Path) -> Path:
        # The bundled mgba.image.save_png() targets a newer libmgba than the
        # one built here, so use the 0.10.x C signatures directly.
        with path.open("wb") as fileobj:
            if not self._png_to(vfs_open(fileobj)):
                raise RuntimeError(f"could not write {path}")
        return path

    def _png_to(self, vfile) -> bool:
        png = lib.PNGWriteOpen(vfile.handle)
        info = lib.PNGWriteHeader(png, self.screen.width, self.screen.height)
        ok = lib.PNGWritePixels(png, self.screen.width, self.screen.height,
                                self.screen.stride, self.screen.buffer)
        lib.PNGWriteClose(png, info)
        return ok

    def png_bytes(self) -> bytes:
        """Encode the current video frame as PNG without touching a file."""
        import io

        buffer = io.BytesIO()
        vfile = vfs_open(buffer)
        if not self._png_to(vfile):
            raise RuntimeError("could not encode the current frame")
        return buffer.getvalue()

    # -- audio ------------------------------------------------------------

    def enable_audio(self, rate: int = 48000):
        """Attach to the core's audio output and resample it to `rate`."""
        self.audio_channels = self.core.get_audio_channels()
        self.audio_channels.set_rate(rate)
        self.audio_channels.clear()
        self.audio_rate = rate
        return self.audio_channels

    def read_audio(self) -> bytes:
        """Drain available interleaved s16le samples. Read-only."""
        if self.audio_channels is None:
            return b""
        samples = self.audio_channels.available
        if samples <= 0:
            return b""
        data = self.audio_channels.read(samples)
        return bytes(ffi.buffer(data))

    def screenshot(self, name: str) -> Path:
        return self._write_png(self.states_dir / f"{name}.png")

    def live(self) -> Path:
        """Publish the current frame for the browser viewer."""
        temp = self.states_dir / "live.tmp.png"
        self._write_png(temp)
        final = self.states_dir / "live.png"
        temp.replace(final)
        return final


if __name__ == "__main__":
    import sys

    emu = Emu(sys.argv[1], states_dir="states")
    emu.step(60)
    print("frame", emu.frame_counter, "ram", emu.ram_hash()[:16])
    print("screenshot", emu.screenshot("smoke"))
