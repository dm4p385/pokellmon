"""The game's random number generator (pret src/random.c).

`Random()` advances `gRngValue = gRngValue * 1103515245 + 24691` (32-bit) and
returns the high 16 bits. The real game also calls it twice every frame while
a battle is on screen (VBlank); the simulator does not model frames, so only
the draws the battle logic itself makes are taken from this generator. See
docs/design/sim-fidelity-ledger.md.
"""

from __future__ import annotations

MULTIPLIER = 0x41C64E6D  # 1103515245, ISO_RANDOMIZE1
INCREMENT = 0x6073       # 24691
MASK = 0xFFFFFFFF
# Modular inverse of MULTIPLIER mod 2**32, for stepping backwards.
INVERSE_MULTIPLIER = pow(MULTIPLIER, -1, 1 << 32)


class Rng:
    def __init__(self, seed: int) -> None:
        self.seed = seed & MASK

    def next(self) -> int:
        """Random(): advance once and return the high 16 bits."""
        self.seed = (self.seed * MULTIPLIER + INCREMENT) & MASK
        return self.seed >> 16

    def next32(self) -> int:
        """Random32() = Random() | (Random() << 16): the first draw is the low
        half (order checked on the ROM by sim_battle_check `make_wild_matches_emulator`)."""
        low = self.next()
        return low | (self.next() << 16)


def advance(seed: int, steps: int = 1) -> int:
    for _ in range(steps):
        seed = (seed * MULTIPLIER + INCREMENT) & MASK
    return seed


def previous(seed: int) -> int:
    return ((seed - INCREMENT) * INVERSE_MULTIPLIER) & MASK
