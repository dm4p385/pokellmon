# Emulator spike: findings

Date: 2026-11-14. Time box: about one day. Cost: $0.
ROM: `rom/Pokemon - FireRed Version (USA, Europe).gba`, SHA-1
`41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`, matching pret's `firered.sha1`
exactly (US v1.0).

## Gate result

**Passed.** Map, x/y, party species and HP, and the in-battle signal are all
readable and were checked against screenshots or before/after events.
Field dialogue and inventory are readable as well; inventory is item ids and
quantities, so names need a lookup table. Brock's badge flag is
source-verified and has a positive control, but its flip was not observed at
runtime (see Limitations).

## Evidence levels used below

- **runtime-verified**: observed in this build, usually with two states around
  an event or against a screenshot.
- **source-verified**: taken from pret/pokefirered for this exact ROM revision,
  not observed in the emulator.
- **positive control**: set in a completed save, but no before state exists, so
  the moment it flips is not proven.

## Start state

The pre-registered start is `states/bedroom.state`, rebuilt by
`spike/make_start_state.py` from a cold boot:

- frame 7204, map `(4, 1)` Player's house 2F, position `(6, 6)`, party empty,
  all milestone flags clear.
- file SHA-256
  `0aabb45dbff4f2e4a43beada4caead090cb6e36d164aaea44703b06d50f00cfb`
- RAM hash
  `06d99d6a698c1ff43e76c3c62d62e16a599be849c73c9a0a10e30a6089cded32`

The regeneration is byte-for-byte repeatable; two runs produced the same file
hash and RAM hash.

## Environment and build quirks

The `mgba` Python binding is hand-built against mGBA 0.10.5. Three quirks were
found and worked around in `src/pokellmon/emu.py`:

1. The video buffer must be attached **before** `reset()`. Calling
   `set_video_buffer()` after reset is silently ignored and screenshots stay
   black.
2. `load_state()` with a Python `VFile` deadlocks in native code. Raw states
   (`save_raw_state` / `load_raw_state`) work and round-trip exactly.
3. `mgba.image.save_png()` targets a newer libmgba signature. Screenshots call
   the 0.10.x C API directly.

A fourth, non-build quirk: the game's live party is **not** in the save block.
`SaveBlock1.playerParty` stayed empty after the starter was received, while the
live array at `0x02024284` had the mon. Treat the save-block copy as a saved
snapshot; read the live array during play. The live array also has no usable
count at `0x02024280`; occupied slots are found by the box `hasSpecies` bit.

## Addresses and fields

| Field | Address / offset | Evidence | Notes |
|---|---|---|---|
| `gSaveBlock1Ptr` | `0x03005008` | runtime-verified | pointed at `0x02025538`; save blocks relocate |
| `gSaveBlock2Ptr` | `0x0300500C` | runtime-verified | pointed at `0x02024594` |
| map group / num | SaveBlock1 + `0x04` / `0x05` | runtime-verified | 5 maps checked |
| x / y | SaveBlock1 + `0x00` / `0x02` | runtime-verified | matches screenshots |
| player name | SaveBlock2 + `0x00` | runtime-verified | Gen 3 text encoding |
| rival name | SaveBlock1 + `0x3A4C` | runtime-verified | |
| party (live) | `0x02024284`, `0x64` bytes x 6 | runtime-verified | 7 species decoded |
| party level | mon + `0x54` | runtime-verified | Bulbasaur 5 -> 6 after battle |
| party HP / max HP | mon + `0x56` / `0x58` | runtime-verified | 21/21, later 23/23 |
| flags | SaveBlock1 + `0x0EE0`, 1 bit each | runtime-verified | starter and rival |
| vars | SaveBlock1 + `0x1000`, `u16` each | source-verified | used for lab scene |
| bag pockets | +`0x310`, `0x3B8`, `0x430`, `0x464`, `0x54C` | runtime-verified | item id plain, quantity XOR key |
| bag quantity key | SaveBlock2 + `0xF20`, low 16 bits | runtime-verified | fixture key `0xEF9C` |
| in battle | `0x03003529` bit 1 | runtime-verified | `gMain` at `0x030030F0`; set in battle, clear after |
| text state | `0x02021849` | runtime-verified | `0` none, `2` field dialogue, `0x2A` battle text |
| `gBattleMons` | `0x02023BE4` | runtime-verified | **stale after battle**; do not use as battle flag |

## Party decoding

`struct Pokemon` is `0x64` bytes. The box data at `+0x00` is encrypted:

1. Read `personality` (`u32` at `+0x00`) and `otId` (`u32` at `+0x04`).
2. XOR the 12 `u32` words at `+0x20` with `personality ^ otId`.
3. Look up `personality % 24` in pret's substruct order table. The growth
   substruct index selects one of the four 12-byte substructs; species is the
   first `u16` of that substruct.
4. Nickname is at `+0x08`, up to 10 bytes of Gen 3 text, terminated by `0xFF`.

Level, HP and max HP are **not** encrypted. Species, level and HP were checked
on Bulbasaur and on a six-mon level-100 fixture party (Charizard, Venusaur,
Blastoise, Nidoking, Pidgeot, Pikachu).

## Signals

- **In battle**: `gMain` is at `0x030030F0`; `inBattle` is bit 1 of the byte at
  `0x03003529`. It was set for the whole rival battle and clear afterwards.
  `gBattleMons` at `0x02023BE4` holds the battle party but is not cleared, so it
  is not a reliable battle flag.
- **Text active**: `0x02021849` is `0` with no text, `2` while a field dialogue
  box is open, and `0x2A` during battle text. It stayed `0` for the START menu,
  the bag, and the diploma screen. Its source identity is not confirmed, so
  treat it as an observed text-active signal, not as `sMessageBoxType`.
- **Bag**: the five pockets are arrays of `{u16 itemId, u16 quantity}`. Item ids
  are plain; quantity is XORed with the low 16 bits of the SaveBlock2
  encryption key. The fixture bag decoded as MAX REPEL 80, FULL RESTORE 99,
  MAX ELIXIR 99, ESCAPE ROPE 95, RARE CANDY 90, matching the screenshot.

## Milestone signals

| Milestone | Predicate | Evidence |
|---|---|---|
| Starter chosen | `FLAG_SYS_POKEMON_GET` = `0x828` | runtime-verified false -> true |
| Rival battle completed | `FLAG_BEAT_RIVAL_IN_OAKS_LAB` = `0x258` | runtime-verified false -> true on winning; source shows it is set on a loss too (`EndRivalBattle`) |
| Viridian reached | map `(3, 1)` | source-verified map id; decoder runtime-verified on other maps |
| Pewter reached | map `(3, 2)` | source-verified map id; not visited |
| Brock beaten | `FLAG_BADGE01_GET` = `0x820` | source-verified + positive control |

There are no "visited Viridian" or "visited Pewter" event flags in pret, so M2
and M3 must be map observations, not flags. pret's Pewter gym script sets
`FLAG_DEFEATED_BROCK` (`0x4B0`) and `FLAG_BADGE01_GET` (`0x820`) in
`PewterCity_Gym_EventScript_DefeatedBrock`, the trainer-defeat callback.

## Determinism

From `states/bedroom.state`, the same input sequence (right 45 frames, up 64
frames) produced the identical full-RAM hash in 4/4 runs, at frame 944 after
loading the title state. Full WRAM + IWRAM hashing; an earlier hash bug
(`ffi.buffer(ptr)` without a length hashed only pointer-sized slices) was found
and fixed.

## Fixture save

Used only for decoder coverage and the Brock positive control:

- Source: `ReignOfComputer/RoCs-PC`, `06 - Gen III - FRLG Collection/Save Data/Pokemon Fire Red.sav`
  on GitHub.
- SHA-1 `8ae53ee76df087b28415c03104a064b7fc6685f6`, 131072 bytes.
- Player `RoC`, rival `Kenny`, 34:34 play time, 386 Pokédex, 8 badges, party of
  six level-100 mons, in Celadon Condominiums 3F.
- All flags `0x820`-`0x827` and `FLAG_DEFEATED_BROCK` (`0x4B0`) are set.

It does not prove when the Brock flag flips; it only proves that an end-game
save is consistent with `0x820` being the first badge. The save's provenance
beyond the repository is unknown, so it is a decoder and positive-control
fixture only, not training data and not evidence of legitimate progression.
A pre-Brock save would close the timing gap. GameFAQs and Speedrun.com block
automated fetches, and no clean pre-Brock save was found.

## Named states

All are gitignored. Normal states use
`scratch/rom/Pokemon - FireRed Version (USA, Europe).gba`; fixture states use
`scratch/fixture/Pokemon FireRed.gba`.

| State | Frame | Map | Position | Party | Notes |
|---|---|---|---|---|---|
| `title` | 870 | menu | - | 0 | title screen |
| `intro_oak` | 1764 | intro | - | 0 | Oak speech |
| `rival_name` | 5500 | intro | - | 0 | rival naming |
| `bedroom` | 7204 | Player's house 2F | 6,6 | 0 | canonical start candidate |
| `pallet_town` | 8045 | Pallet Town | 6,10 | 0 | first overworld state |
| `oaks_lab` | 8485 | Oak's lab | 6,8 | 0 | before Oak trigger |
| `starter_scene` | 12759 | Oak's lab | 6,4 | 0 | scene 2, choose a ball |
| `adv_3` | 13421 | Oak's lab | 8,5 | 0 | Bulbasaur yes/no, YES selected |
| `lab_after_starter` | 19993 | Oak's lab | 8,5 | 1 | `0x828` true |
| `rival_battle` | 21909 | Oak's lab | 5,8 | 1 | battle intro, in battle |
| `fight_78` | 29709 | Oak's lab | 5,8 | 1 | battle finished here (won); `0x258` true |
| `post_battle_free` | 31729 | Oak's lab | 5,10 | 1 | free movement restored |
| `sign_before` | 8113 | Pallet Town | 9,10 | 0 | facing the town sign |
| `sign_open` | 8273 | Pallet Town | 9,10 | 0 | text state 2 |
| `sign_closed` | 8365 | Pallet Town | 9,10 | 0 | text state 0 |
| `fixture_free` | 3138 | Celadon Condominiums 3F | 3,9 | 6 | endgame fixture |
| `fixture_bag` | 3554 | Celadon Condominiums 3F | 3,9 | 6 | bag open, items decoded |
| `fixture_dialogue` | 2132 | Celadon Condominiums 3F | 3,9 | 6 | NPC dialogue, text state 2 |

## Limitations and unverified items

- Brock's flag flip was not observed at runtime. Source and positive control
  agree, but a pre-Brock save is still the missing evidence.
- Viridian and Pewter were not visited. Their map ids come from pret.
- The text-active byte's source identity is inferred, not confirmed.
- Menus have no dedicated memory flag yet; START, bag and diploma all read as
  text state 0 and must be distinguished another way.
- Wild battles and trainer battles other than the rival were not tested.
- Party decoding is verified on 7 species, not all 386.
- Save-file parsing was not implemented; the fixture was loaded through mGBA.
- Addresses are for US v1.0 only. Other revisions will differ.

## Reproduce

```sh
PYTHONPATH=src .venv/bin/python -m pokellmon.emu \
  "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"

.venv/bin/python spike/make_start_state.py

.venv/bin/python spike/explore.py bedroom \
  --rom "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"

.venv/bin/python spike/explore.py fixture_bag \
  --rom "scratch/fixture/Pokemon FireRed.gba"

.venv/bin/python spike/explore.py --diff sign_open sign_closed \
  --rom "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
```

The ROM, saves, states and `scratch/` are gitignored and must not be published.
The pre-registered milestones are in `docs/milestones.md`.
