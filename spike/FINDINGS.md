# Emulator spike: findings

Date: 2026-11-14. Time box: about one day. Cost: $0.
ROM: `rom/Pokemon - FireRed Version (USA, Europe).gba`, SHA-1
`41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc`, matching pret's `firered.sha1`
exactly (US v1.0).

## Gate result

**Passed.** Map, x/y, party species and HP, and the in-battle signal are all
readable and were checked against screenshots or before/after events.
Field dialogue and inventory are readable as well; inventory is item ids and
quantities, so names need a lookup table. A situation classifier now separates
free movement, dialogue, yes/no choice boxes, START/party/bag menus, battle,
the action menu and the move list on all 35 named states. A wild battle was
checked through intro, action menu, move list, faint, run and return. The tool
layer handles fight, run, advance and choose with hash-checked error paths, and
an offline battle eval runs against recorded states. Map data, `walk_to`,
`walk_to_map`, `interact` and `face` now pass the four T3 gate routes.
Brock's badge flag is source-verified and has a positive control, but its flip
was not observed at runtime (see Limitations).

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
| START menu cursor | `0x0203ADE6` | runtime-verified | `start_menu.c` `sStartMenuCursorPos`; found by scanning EWRAM for the byte that cycles with the d-pad |
| field party cursor | `0x0203B0A9` | runtime-verified | `party_menu.c` `gPartyMenu.slotId`; 0-based slot, `7` = CANCEL |
| in battle | `0x03003529` bit 1 | runtime-verified | `gMain` at `0x030030F0`; set in battle, clear after |
| text activity | `0x02021849` | runtime-verified | `0` none, `2` field dialogue, `0x2A` battle text, `11` party menu; identity unknown |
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
- **Text activity**: `0x02021849` is `0` with no text, `2` while a field
  dialogue box is open, `0x2A` during battle text, and `11` in the party menu.
  It is **not** `sMessageBoxType`: the symbol map in a FireRed hack lists
  `sMessageBoxType` at `0x0203709C`, but that byte read `2` before the sign text
  and `0` while it was open, so that address does not hold here. The identity of
  `0x02021849` remains unknown. It is used only as an auxiliary text-activity
  signal, never as the field-message-box state.
- **Bag**: the five pockets are arrays of `{u16 itemId, u16 quantity}`. Item ids
  are plain; quantity is XORed with the low 16 bits of the SaveBlock2
  encryption key. The fixture bag decoded as MAX REPEL 80, FULL RESTORE 99,
  MAX ELIXIR 99, ESCAPE ROPE 95, RARE CANDY 90, matching the screenshot.

## Situation classifier

`read_state()` returns `situation`, using these signals:

| Signal | Address | Evidence |
|---|---|---|
| `sStartMenuWindowId` | `0x0203ABE0` | address from a FireRed symbol map with matching globals; behaviour runtime-verified (`0xFF` closed, `1` open) |
| `gMain.callback2` | `0x030030F4` | source-backed struct field; runtime-verified values |
| `gBattleCommunication[0]` | `0x02023E82` | `MULTIUSE_STATE`; `1` action menu, `2` move list; runtime-verified |
| `inBattle` | `0x03003529` bit 1 | runtime-verified |
| `gWindows` | `0x020204B4` | 32 windows, 12 bytes each; active 6x4 window marks a choice box |
| text activity | `0x02021849` | runtime-verified behaviour; identity unknown |
| `gBattleMainFunc` | `0x03004F84` | diagnostic only; the action menu and move list share the same value |

Rules, in order:

1. map `(0, 0)` -> `non_gameplay`.
2. `inBattle`:
   - `gBattleCommunication[0] == 1` -> `battle_menu`.
   - `gBattleCommunication[0] == 2` -> `battle_moves`.
   - otherwise -> `battle`.
3. `sStartMenuWindowId != 0xFF`:
   - `callback2 == 0x0811EBA1` -> `party_menu`.
   - `callback2 == 0x08107EE1` -> `bag_menu`.
   - otherwise -> `menu`.
4. text activity `!= 0`:
   - an active 6x4 window -> `choice`.
   - otherwise -> `dialogue`.
5. otherwise -> `free`.

Verified labels: 35 named states, each against its screenshot. `adv_3` (starter
yes/no) and `dialogue_yesno` (nickname yes/no) now label `choice`; `battle_menu`
is FIGHT/BAG/POKeMON/RUN and `battle_moves` is the move list. `menu_start`,
`menu_party` and `fixture_bag` label `menu`, `party_menu` and `bag_menu`.

Transition checks: closing the START menu sets the window back to `0xFF` and
labels `free`; closing the bag or party returns to the START menu (window still
`1`) and labels `menu`, matching the screenshots. `sStartMenuCallback` persists
after close, so it is not used for the open/closed decision.

### Early-game choice rule

- At `choice`, A selects the current default and B selects NO/cancel. Do not
  treat it as "press A to advance".
- Starter confirmation: `choice`, party 0, `FLAG_SYS_POKEMON_GET` false -> A
  selects YES.
- Nickname prompt: `choice`, party 1, `FLAG_SYS_POKEMON_GET` true -> B selects
  NO and returns to the game. A enters the naming screen.
- Generic yes/no prompts may differ; the situation spec should encode a
  per-prompt policy, or script the starter sequence end to end.

Caveats: the choice detector is structural (an active 6x4 window), verified on
the starter and nickname prompts; another dialogue with a 6x4 window could
false-positive. `gBattleCommunication` was verified on the rival battle, not on
wild battles or every trainer class. A full-screen menu such as the diploma
labels `free`; that is outside the early-game action set.

## Wild battle check (T0)

A wild Pidgey was fought on Route 1 from `post_battle_free`. All labels held:

| State | Situation | `gBattleCommunication[0]` | Notes |
|---|---|---|---|
| `wild_intro` | `battle` | 0 | Pidgey Lv3, 16/16; battle intro |
| `wild_menu` | `battle_menu` | 1 | FIGHT/BAG/POKeMON/RUN |
| `wild_moves` | `battle_moves` | 2 | Tackle/Growl, PP 35/35 |
| `wild_faint` | `battle` | 4 | enemy HP 0/16, move text |
| `wild_run_menu` | `battle_menu` | 1 | RUN selected on a second Pidgey |
| `wild_run` | `battle` | 4 | "Got away safely!" |
| `wild_free` | `free` | 4 | back on Route 1 |
| `wild_run_free` | `free` | 4 | back on Route 1 after running |

Wild and rival battles use the same action/move menu states. Faint and run text
stay `battle`; no new label was needed. The "use next POKeMON?" prompt was not
exercised because the party only has Bulbasaur. No `choice` prompt appeared in
the wild battle, so the 6x4 heuristic has no new counterexample.

## Battle state (T1)

`gBattleMons` is at `0x02023BE4`; the player is slot 0 and the enemy is the next
`0x58`-byte slot. `BattlePokemon` offsets:

| Field | Offset |
|---|---|
| species | `0x00` |
| moves (4 x u16) | `0x0C` |
| PP (4 x u8) | `0x24` |
| HP | `0x28` |
| level | `0x2A` |
| max HP | `0x2C` |
| status1 | `0x4C` |

Own moves and PP also decode from the party box attacks substruct
(`SUBSTRUCT_ORDER[personality % 24][1]`): moves at substruct `+0`, PP at `+8`.
The party `status` field is at `+0x50`.

Checked values:

| State | Player | Enemy |
|---|---|---|
| `rival_battle` | Bulbasaur Lv5 21/21, Tackle 35/35, Growl 40/40 | Charmander Lv5 18/18 |
| `battle_moves` | Bulbasaur Lv5 17/21, Tackle 33/35 | Charmander Lv5 10/18 |
| `wild_moves` | Bulbasaur Lv6 23/23, Tackle 35/35 | Pidgey Lv3 16/16 |
| `wild_run_menu` | Bulbasaur Lv6 10/23, Tackle 31/35 | Pidgey Lv2 13/13 |
| `wild_faint` | Bulbasaur Lv6 10/23 | Pidgey Lv3 0/16 |

Screenshots match species, level, player HP, enemy HP bar and PP. The enemy
slot layout and PP fields are confirmed on the rival and wild states. Status was
`OK` everywhere; nonzero status logic is source-verified only. Enemy moves are
deliberately not read (hidden information). PP Ups are decoded from the
growth substruct's `ppBonuses` byte and added to max PP (pret
`CalculatePPWithBonus`); the battle player's max PP uses the matching party
mon's bonuses.

`src/pokellmon/data.py` is generated from pret by `spike/gen_data.py`: 411
species (name, types), 355 moves (name, type, power, PP, accuracy, effect), 374
item names, and 110 type-chart entries with `type_multiplier()` and
`stab_multiplier()`.

## Tool layer and offline eval (T2)

`src/pokellmon/tools.py` provides `fight`, `switch`, `use_item`, `run` and
`advance`, plus `choose` for yes/no. Success returns an `ok: ...` string with
the observed effect; an illegal call returns an `error: ...` string before
touching the emulator; `spike/tool_check.py` verifies that the RAM hash is
unchanged.

Verified legal flows:

- `advance` on battle text and field dialogue
- `fight` from the action menu and from the move list
- `run` in a wild battle, returning "Got away safely!"
- `choose` yes on the starter prompt and no on the nickname prompt

The move list is a 2-column grid: slot 1 top-left, 2 top-right, 3 bottom-left,
4 bottom-right. `fight` navigates RIGHT for slots 2/4 and DOWN for 3/4, then
reads the PP after the turn. `tool_check.py` calls every available slot and
asserts only that slot's PP dropped:

- slot 1 -> Tackle PP 35 -> 34, enemy HP 16 -> 11
- slot 2 -> Growl PP 40 -> 39, enemy HP unchanged

This also fixes the earlier silent-success bug where `fight(2)` used slot 1.

`switch` and `use_item` were verified on a synthetic fixture party: the endgame
save's five level-100 party members and a Potion were copied into a normal
Route 1 save state. `switch(2)` made Venusaur active and carried its HP;
`use_item("POTION", target="active")` healed it and took the quantity 5 -> 4;
`use_item("POTION", target=1)` healed a damaged bench Bulbasaur (10 -> 23).
The in-battle party screen opens a SHIFT / SUMMARY / CANCEL submenu, so `switch`
presses A twice; the bag opens a USE / CANCEL submenu. The battle party and bag
screens are now classified as `party_menu` and `bag_menu` (both previously read
as `battle_moves`), and `_settle_battle` advances the post-item party screen and
looks up the acting Pokémon by identity when a move ends the battle.

Traded high-level Pokémon ignore orders without badges ("VENUSAUR ignored
orders!"), so the synthetic field state also sets the eight badge flags; with
them the copied party obeys. This is a test fixture, not normal progression.

`spike/eval_battle.py` replays the three recorded states plus
`fixture_venusaur_moves` and `fixture_nidoking_moves`. These were captured after
the Condominiums stair fix took the endgame fixture to Route 7, where a wild
Growlithe (level 18, 52 HP) was encountered. Venusaur's oracle is Strength
(slot 2) and Nidoking's is Thunder (slot 4). The first-move stub now scores
5/5 legal and 3/5 oracle agreement, so it no longer matches the oracle on every
state. A Nidoking Thunder can miss, but PP consumption still proves the tool
call. Growlithe can use Roar to end a wild battle on the switch turn; the
captures used a 3-frame (Venusaur) and 19-frame (Nidoking) delay to change the
AI's choice.

## Buttons-only tool layer (Task A)

Run inputs are button presses only. `Emu(..., strict=True)` raises on
`write_u8`, `write_u16`, `snapshot` and `restore`; `tools.py` and
`navigation.py` contain no such calls, and `spike/tool_check.py` asserts that
the guard fires.

`face` turns in place with a one-frame direction press after a 30-frame settle.
A one-frame press while the avatar is mid-step walks instead, which is why the
settle is there. The position is checked after the press; a move is an error.

`spike/make_fixtures.py` rebuilds the two memory-written test fixtures
(`synth_menu`, `synth_switch2b`) outside strict mode. They are used only by
`spike/tool_check.py`; the route and scored runs do not use them.

Strict-mode results (2026-11-15): `nav_check` T3 gate PASS, `tool_check` all
pass, `eval_battle` legal 5/5 and agreement 3/5, determinism replays match
(frames 29909 and 12717). The Condominiums route 3F -> 2F -> 1F -> Celadon City
-> Route 7 also ran strict.

## Navigation (T3)

Map data is generated by `spike/gen_maps.py` from pret `map_groups.json`, each
map's `map.json` and layout `map.bin`, into `src/pokellmon/maps.py`. It covers
16 early maps: Pallet Town and its house/lab, Route 1, Viridian City, Route 2,
Viridian Forest, Pewter City and Gym, Celadon City, the four Condominiums
floors (1F, 2F, 3F, roof), and Route 7. Collision uses map.bin bits 10-11;
warp/door tiles are allowed as path targets even when their collision bit is
set. Static object positions come from `map.json`; the Pallet sign lady is
added dynamically at `(12, 2)` after the starter.

`src/pokellmon/navigation.py`:

- `walk_to(x, y)`: BFS on the collision grid, replanning up to eight times when
  a ledge or temporary blocker stops a step; handles field dialogue and wild
  battles.
- `walk_to_map(name)`: direct warps and connections. Warp entry is chosen from
  the warp tile's metatile behavior: doors and cave doors are approached from a
  walkable neighbour, arrows and directional stairs are entered from the one
  side that triggers them. The direction is held while the map id is polled
  every frame, so the tool stops on the warp frame instead of overshooting.
  Failed attempts re-plan from the new position; there is no rollback.
  Connections use the pret offset to pick edge tiles.
- `interact()`: presses A and reports dialogue, choice, battle, or map change.
- `face(direction)`: locates the player object event by its virtual coordinates
  (`state x+7, y+7`) and writes the facing nibble; the position does not change.

Gate results from `spike/nav_check.py` (all pass, screenshots `states/nav_*`):

| Path | Result |
|---|---|
| Lab to Pallet Town | entered Pallet at (16, 13) |
| Pallet Town to lab door | reached (16, 14) |
| Pallet Town to Oak's lab | entered lab at (6, 12) |
| Oak's lab walk | reached (6, 5) |
| Pallet Town to Route 1 | entered Route 1 at (13, 39) |
| Route 1 to Viridian City | entered Viridian at (25, 39) |
| Unreachable target | `error: target (0, 0) is blocked` |
| Face up | position unchanged |
| Interact with sign | dialogue opened |

Route 1's path crosses tall grass, so the navigator runs from wild battles and
continues. The determinism replays still match the committed hashes.

Caveats: the table covers 16 maps; caves, water, multi-map routing and trainer
battles are untested. Object positions are static except the sign lady, so a
moving NPC can cause a replan. `walk_to_map` handles one map hop per call, so
reaching Route 7 from 3F needs 2F, 1F, Celadon City, then Route 7. Wild battles
on the way are run from, not fought.

The Condominiums stair tiles are directional warps (`MB_UP_RIGHT_STAIR_WARP`
`0x6C`, `MB_DOWN_LEFT_STAIR_WARP` `0x6F`). pret's `TryArrowWarp` only accepts
them when the player enters moving east or west; approaching from below (north)
does nothing. The navigator now stands on the paired stair tile and steps
sideways while polling the map id. Verified fixture route (screenshots
`states/fixroof_*` and `states/fix2_*`):

| Step | Result |
|---|---|
| 3F to roof | entered roof (10, 10) at (10, 2) |
| roof to 3F | entered 3F (10, 9) at (12, 2) |
| 3F to 2F | entered 2F (10, 8) at (11, 2) |
| 2F to 1F | entered 1F (10, 7) at (12, 2) |
| 1F to Celadon City | entered (3, 6) at (30, 11) |
| Celadon City to Route 7 | entered (3, 25) at (0, 2) |

## Route evidence (Task B)

Runtime evidence used saved checkpoints rather than one continuous
playthrough. Checkpoints under `states/` (gitignored):

| Checkpoint | Observed |
|---|---|
| `route_04_starter` | Oak's lab; `FLAG_SYS_POKEMON_GET` true; Bulbasaur level 5 |
| `route_05_rival` | `FLAG_BEAT_RIVAL_IN_OAKS_LAB` true; Bulbasaur level 6, healed |
| `route_06_viridian` | Viridian City `(3, 1)` at `(25, 39)` |
| `route_06b_oldman_block` | Viridian at `(21, 12)`, old man var 0 |
| `route_07_mart_parcel` | Viridian Mart `(5, 3)`, Oak's Parcel in the key items |
| `route_08_parcel_delivered` | `FLAG_SYS_POKEDEX_GET` true, old man var 1, 5 Poké Balls |
| `route_09_route2` | Route 2 `(3, 20)` at `(11, 79)` after delivery |
| `debug_forest` | Viridian Forest `(1, 0)` |
| `debug_pewter` | Pewter City `(3, 2)` |
| `route_17_gym` | Pewter Gym `(6, 2)` |
| `debug_healed` | Viridian Pokémon Center heal; party full |
| `debug_brock_done` | Pewter Gym `(6, 6)`; `0x820` and `0x4B0` true; Bulbasaur level 14 |

The parcel is required. While `VAR_MAP_SCENE_VIRIDIAN_CITY_OLD_MAN` is 0, the
tile at `(22, 11)` is a coord event running
`ViridianCity_EventScript_RoadBlocked` ("This is private property"), which locks
the player and walks them back down. The old man's object is at `(21, 11)`, but
the coord event is the real gate. A collision-grid-only bypass looked possible;
the runtime check proved it is not. `walk_to_map("Route 2")` fails before the
parcel and succeeds after delivery.

### Continuous run

The corrected run started from `states/bedroom.state`, used `Emu(strict=True)`
and only buttons/tools, and reached the Brock flag in one go. Result: 1,394
calls, 31 battles, 243.7 s; final Pewter Gym `(6, 6)`, flags
`starter/pokedex/rival_completed/defeated_brock/brock_beaten` all true,
Bulbasaur level 14 with 38 HP; final RAM
`8b6b57c1d727bc107e0212ce70c5e4e71574877a45706e77972d26ee322fff2a`.
The log is `spike/routes/route_to_brock.jsonl` (1,394 rows). Replay: exact
match on map, position, flags, party level/HP and RAM hash (`8b6b57c1...2fff2a`).

Stage calls: intro to rival 88; rival to Viridian 4; parcel 112; Route 2 5;
grind and heals 1,089; forest to Pewter 19; Pewter heal 23; gym and Brock 52.
Total 1,394. The grind was 30 wild battles with seven Viridian Center heals;
the forest trainer and Liam took Bulbasaur to level 14 for Brock.

Earlier attempts failed for driver reasons, not buttons-only/game reasons: the
first tried Route 2 → Center in one hop and looped; the second compared
`MAP_NAMES` strings and skipped the nurse. One of them whited out at the
player's house 1F `(8, 5)` with the party healed. Both are fixed in the
committed driver. The earlier 16,899-call log is not a budget.

The Brock checkpoint used level 13-14 after Liam and the forest trainer. All
route runs used `Emu(strict=True)`; no memory writes or snapshots.

### Route call breakdown

`spike/route_breakdown.py` reads the 1,394-row route log. "Situation when
issued" is the previous row's situation (the state before the call). Model
decisions are `walk_to`, `walk_to_map`, `interact`, `fight`, `switch`,
`use_item`, `run` and `choose`; `face` is executor; `advance`, `press_a`,
`wait` and `hold_step` are auto/raw; `load_state`, `checkpoint` and `route_end`
are metadata.

| Split | Count | Share |
|---|---:|---:|
| Free movement | 418 | 30.0% |
| Dialogue text | 673 | 48.3% |
| Battle text | 211 | 15.1% |
| Battle menu | 90 | 6.5% |
| Choice prompt | 2 | 0.1% |
| Model decisions | 192 | 13.8% |
| Auto/raw text and waits | 1,166 | 83.6% |
| Executor `face` | 13 | 0.9% |
| Metadata | 23 | 1.6% |

Model decisions by tool: `fight` 88, `walk_to_map` 65, `walk_to` 24,
`interact` 13, `choose` 2. Raw waits and holds: `wait` 290 plus `hold_step`
278 = 568 (40.7% of all calls); the rest of the auto class is `advance` 517
and `press_a` 81.

The grind and heal stage (1,089 calls): navigation to grass 621 (57.0%),
fights 270 (24.8%), heal trips 198 (18.2%), runs 0. The route fought all 31
battles rather than running; the cost model is dominated by auto text/waits,
and a model exploring under fog of war will make more decisions than the 192
here.

## Text decoding (T5)

`src/pokellmon/text.py` reads the current message from pret-backed buffers:

- `gStringVar4` `0x02021D18` for field dialogue, signs and choices.
- `gDisplayedStringBattle` `0x0202298C` for battle text.

Both addresses are in pret `BPRE.ld`. The Gen 3 character table is generated
from `charmap.txt` by `spike/gen_text.py` into `text_data.py` (254 entries). It
handles `\n`, `\l`, `\p`, `PK`/`PKMN`/`LV`, accents and normalises fullwidth
punctuation. Sound, music, font and palette macros are filtered because their
byte sequences overlap letter glyphs; single-byte Latin entries win over
duplicate kana entries (`é` at `0x1B`).

`read_state()` returns `text` (the visible page, or `None` when no text is
active), `text_source` (`field`, `sign` or `battle`), `text_page` and
`text_valid`. A sign is detected by checking the player's facing tile against
the map's sign list. The message printer
is `sTextPrinters[0]` at `0x02020034` (pret `src/text_printer.c`; the static
array address was located by scanning EWRAM). Its `currentChar` selects the
text printed on the current page; when the printer is waiting at a page break
(state 2), the previous page is still on screen and is returned.
`TextTracker.update(state)` returns the text once, then only when it changes or
the box reopens. `decode_page()` reports whether every byte decoded; unknown
glyphs or control bytes set `text_valid` false. The journal stores only a
message box from `dialogue`, `choice` or `battle` and rejects invalid pages, so
menu text and the move-list glyphs never enter the journal.

Evidence from `spike/text_check.py` (PASS; screenshots `states/text_*`):

| State | Decoded |
|---|---|
| Sign | `PALLET TOWN\nShades of your journey await!` |
| NPC choice | `Do you want to give a nickname to\nthis BULBASAUR?` |
| Old man page 1 | `I absolutely forbid you from\ngoing through here!` |
| Old man page 2 | `This is private property!` |
| Mart clerk | `Hey!\nYou came from PALLET TOWN?` |
| Parcel request | `You know PROF. OAK, right?` (page 1) |
| Battle | `AAAAAAAAAA used\nTACKLE!` |
| Wild intro | `Wild PIDGEY appeared!` |
| Move list (menu) | `TYPE/...NORMAL` with `text_valid=False` |

The same state decoded twice gives the same text; the tracker returns the box
once, then the next box. Page checks: old man page 1 returns only the first
page and page 2 returns `This is private property!`; the parcel request page 1
returns `You know PROF. OAK, right?` and not the later order text; the move-list
menu is invalid and is not a message box. Caveats: a `\l` scroll page is not
separately cropped; battle menus with active text return the move description
and the journal rejects them by situation; Japanese kana and emoji glyphs are
not decoded; `gStringVar4` can hold stale text when `text_state` is 0 and
`read_state` returns `None` then.

## Journal (H2)

`src/pokellmon/journal.py` stores `JournalEntry(step, map, x, y, source, page,
text)`. `Journal.add(state, step)` adds only when a text box is active, its
page is valid (`text_valid`), the situation is a message box (`dialogue`,
`choice` or `battle`), and the page text is new; identical text is deduplicated.
If the same page is still printing (same map/position/source/page and the new
text extends the previous one), the last entry is updated in place instead of
adding a duplicate. Menu pages and pages with undecodable characters are
rejected.

The instruction vocabulary is frozen:

```
need | must | have to | deliver | take this | take it | bring | can't
```

No event-specific words are added. Retrieval is deterministic: +3 if the entry
is from the current map, +2 if the text matches the frozen instruction pattern,
and +1 decaying as `1/(1+age/10)`. The two most recent instruction entries from
any map are pinned into the result, newest first, and remain in the top five
until newer instructions replace them. There is no completion or "resolved"
detection. The remaining slots are filled by score, then newer step, then later
index; the result is capped at 5 entries and 300 estimated tokens
(`len(text)//4`). Field retrieval excludes entries whose source is `battle`.

Evidence from `spike/journal_check.py` (PASS):

| Check | Result |
|---|---|
| Sign source | `PALLET TOWN...` stored as `sign` |
| Message boxes | old man, Mart, parcel, item, Oak and battle text added |
| Menu rejected | `menu_start` (`EXIT`, situation `menu`) adds no entry |
| Undecodable rejected | move-list page has `text_valid=False`; adds no entry |
| Route 1 | parcel instruction in position 1 of 5 after step 6 |
| Pallet Town | parcel instruction in position 1 of 5 after step 6 |
| Oak's lab, parcel received | parcel instruction in position 1 of 5 after step 6 |
| Delivery offer | `must be talented` pinned 1, parcel instruction pinned 2 |
| Delivery thanks | `must be talented` pinned 1, parcel instruction pinned 2 |
| Battle field retrieval | no `battle` source in the field result |
| Battle pin filter | newer battle instruction excluded from field pins |
| Stable order | every retrieval called twice gives identical `(score, text)` |
| Token cap | 44-51 estimated tokens for the top 5, under 300 |
| Dedupe | adding `text_parcel` again leaves 11 entries |

Caveats: dedupe is by exact page text; two different boxes with identical text
collapse to one entry. Token counts use characters/4 until a tokenizer is
approved. The source `sign` is inferred from the player's facing tile. The two
newest instructions are pinned even when their score is below a current-map
entry, so the result is not a pure score order.

## Observation (H3)

`src/pokellmon/observation.py` defines `Observation(goal, subgoals, plan,
situation, tools, location, position, party, bag, badges, local_map, known,
failures, journal, recent, strategy, enemy, prompt_version, caps, plan_obj)`.
`from_state()` builds
it from `read_state()`, `WorldMemory` and `Journal`; `render()` reads only the
dataclass fields and makes no model calls. `prompt_version` is
`0.3-provisional`. The system block carries the executor text and the tool
schema for the tools offered in the current situation; Step 2b added the
strategy paragraph and the advisory-subgoal rule.

The renderer emits blocks: system text with the version and the tool schema
for the tools offered now, goal with strategy, subgoals and the advisory plan,
situation and party/bag/badges/enemy, local map with frontier and exits, known
visited maps and failures, journal text, and recent steps. Caps follow
harness-spec section 4: system 400, goal 250, situation 300, local map 500,
known 150, journal 300, recent 250, total 2,150. Token counts are
`len(text)//4`; an overflowing block drops its trailing lines; recent steps
keep the newest.

Information rule: enemy HP is an integer percentage; enemy moves and PP are not
in the observation; party moves/PP are the player's own; location is the
current map (visited); exits to unvisited maps say `unvisited exit`.

Party lines show `NICK (SPECIES)` when the nickname differs from the species
name; the route starter's nickname is `BULBASAUR`, so it renders as
`BULBASAUR`. Moves show real max PP including PP Ups: the `ppBonuses` byte in
the growth substruct holds two bits per move slot, and
`pp_with_bonus(base, bonuses, index)` follows pret `CalculatePPWithBonus`
(`base + base*20*bonus/100`).

Evidence from `spike/observation_check.py` (PASS) and
`spike/observation_samples.txt` (10 prompts, 22,791 chars):

| State | Kind | Total tokens |
|---|---|---:|
| `route_00_bedroom` | free | 529 |
| `route_06_viridian` | navigation | 543 |
| `debug_grind5` | forest | 547 |
| `debug_after_brock` | gym | 545 |
| `wild_menu` | battle menu | 530 |
| `battle_moves` | move list | 508 |
| `battle_text` | battle text | 514 |
| `sign_open` | dialogue | 501 |
| `dialogue_yesno` | choice | 492 |
| `menu_start` | menu | 604 |

Block token ranges: system 187-252, goal 33, situation 24-165, local map
151-174, known 14-19, journal 3-19, recent 37. Every block is under its cap
and every total is under 2,150. `wild_menu` prints `Enemy: PIDGEY Lv3 HP 100%` and no
enemy move; `sign_open` prints only the visible sign page; `route_00_bedroom`
shows `unvisited exit` for the stair warp. `wild_menu` renders
`AAAAAAAAAA (BULBASAUR) Lv6 ...`; the screenshot `states/wild_menu_step1.png`
shows the same `AAAAAAAAAA` name in the battle HUD. A synthetic box with
TACKLE 3 PP Ups and GROWL 1 PP Up parses as `TACKLE 3/56` and `GROWL 1/48`;
the route starter with no PP Ups keeps `TACKLE 0/35`, `GROWL 0/40`,
`LEECH SEED 0/10`, `VINE WHIP 0/10`.

Caveats: the `observation_check.py` samples still pass an empty plan, so their
strategy block says `- none yet`; the H4 evidence in `prompt_check.py` renders
a Plan object with a strategy, check statuses and advisory subgoals. Recent
steps and failures are caller-supplied, not yet wired into the runner. The
local map is the H1 15x10 render; token counts are characters/4; map names for
exits are from visited maps, while names learned only from on-screen text are
not yet merged; the `menu_start` sample is from the fixture save. D3 (the
no-plan prompt arm) is parked by the user, so only the plan arm exists.

## Plans, prompts and output parsing (H4, plan schema v2)

`src/pokellmon/plan.py` holds the plan structures. A `Subgoal` has `text`,
`check`, optional `arg` and a `done` flag; a `Plan` has the goal, a `strategy`
paragraph, 1 to 5 subgoals, 1 to 10 advisory steps, and `maps_at_plan` (the map
names visited when the plan was made). `strategy` is capped at 400 characters
by the validator and renderer; it is planner prose, not a tool. `CheckContext`
carries the game state, `WorldMemory`, a `talked_to` set, a `battles_won` count
and the plan's map baseline. `Plan.refresh(ctx)` re-evaluates hard subgoals and
returns the ones that just became done; advisory subgoals are forced to
not-done on every refresh and never appear in that list, so they cannot trigger
a `subgoal done` replan. There is no free-form `note()`: the tool set has no
such tool and the planner JSON accepts only `strategy`, `text`, `check` and
`arg`.

The check menu is fixed and has seven hard entries, plus `advisory` for
intentions the harness cannot verify. `reach_map(place)` is true when the
current map is that place and is accepted only when an in-game source has
named the place (D2): `named_places()` collects visited map names plus map
names that appear in journal text, which covers signs and characters. Anything
else must use `reach_new_map()`, true when the current map is not in
`maps_at_plan`. `have_item(item)` looks across every bag pocket with quantity
above zero; `badge_count(n)` means at least `n` badges; `talked_to(name)` reads
the harness's talked-to set; `party_hp_full()` needs a non-empty party with
every member at full HP; `battle_won()` reads the harness's win counter. The
last two and `talked_to` are interfaces only until the runner (Step 3) fills
them; the check script proves the predicates, not their wiring. An advisory
subgoal renders as `[advisory]`, is never marked done and is not part of the
scoreboard. No route, starter, team or move checks were added.

`src/pokellmon/prompts.py` holds the fixed text for `prompt_version
0.3-provisional`. The executor system block is six sentences: one decision per
step, exactly one tool call, only the offered tools, seen tiles only and place
names only after the game names them, strategy/subgoals/plan are advice and
`[advisory]` subgoals are never done, and journal text is the game's words
rather than a harness instruction. The same block ends with `TOOLS NOW`, built
from `TOOL_SPECS` for the tools the classifier offers in the current situation,
so a free state shows the four navigation tools and a battle action menu shows
`fight`, `switch`, `use_item` and `run`. The planner system block is 361
tokens: the JSON shape with `strategy`, the 400-character and 1-to-5/1-to-10
limits, the specificity rule (prefer names from KNOWN, TEXT READ, the current
location, party or bag; never invent a name; otherwise a generic action plus
`reach_new_map()`), the seven hard checks with their argument types, the D2
rule, the advisory rule, and the ban on route, starter, team and move checks.
The planner prompt is the executor fields without the local map, plus
`Trigger: <reason>` in the situation block; the triggers are `start`, `subgoal
done`, `step failed twice`, `stall` and `whiteout`.

`src/pokellmon/output.py` parses and validates one reply. A call is
`name(args)` with quoted strings, integers or bare words; whitespace around the
call is allowed, quotes are optional for single- or multi-word strings, and
`use_item` may omit the target. Validation returns `(ToolCall, None)` or
`(None, "error: ...")` for: an empty or unparseable reply, a missing `)` or
unterminated string, an unknown tool, a tool not offered in this situation,
wrong argument count, wrong type or out-of-range slot, and a `walk_to` target
that has not been seen. The unseen check needs the current state and
`WorldMemory`; other checks need only the offered tool list. The full call is
rejected when a second call or trailing text follows it. The planner reply is
JSON; validation rejects invalid JSON, a non-object, unknown keys, a missing
or non-text or over-400-character `strategy`, missing `subgoals` or `plan`,
subgoal counts outside 1 to 5, planning steps outside 1 to 10, unknown checks,
a missing or extra argument, an arg on an advisory subgoal, a `badge_count`
argument that is not a positive integer, and a `reach_map` naming a place no
in-game source has named. A 10-step plan is accepted; an 11-step plan is
rejected with `error: plan must have 1 to 10 entries, got 11`.

Evidence from `spike/prompt_check.py` (PASS). It reads the same 10 states as
the observation check and writes `spike/prompt_samples.txt` (67,251 chars)
with the token table, the full check tables and 22 prompts (10 executor, 10
planner, one specific post-parcel plan, one advisory plan).

Token counts per block, plan arm (characters/4):

| State | system | goal | situation | map | known | journal | recent | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `route_00_bedroom` | 252 | 91 | 24 | 158 | 16 | 3 | 37 | 588 |
| `route_06_viridian` | 252 | 91 | 36 | 158 | 19 | 3 | 37 | 602 |
| `debug_grind5` | 252 | 91 | 46 | 155 | 16 | 3 | 37 | 605 |
| `debug_after_brock` | 252 | 91 | 49 | 151 | 14 | 3 | 37 | 604 |
| `wild_menu` | 236 | 91 | 46 | 156 | 14 | 3 | 37 | 588 |
| `battle_moves` | 196 | 91 | 47 | 172 | 14 | 3 | 37 | 566 |
| `battle_text` | 195 | 91 | 45 | 172 | 14 | 12 | 37 | 572 |
| `sign_open` | 195 | 91 | 24 | 174 | 15 | 17 | 37 | 559 |
| `dialogue_yesno` | 197 | 91 | 35 | 152 | 14 | 19 | 37 | 550 |
| `menu_start` | 187 | 91 | 165 | 156 | 18 | 3 | 37 | 662 |

Every block is under its cap and every total is under 2,150; the planner
system block is 361 tokens and the planner totals are 558 to 683. The tool
schema is checked against the callables: every tool in `TOOL_SPECS` resolves to
`Navigator` or `Tools`, the parameter and required counts match, every offered
tool has a spec, and neither class has a `note` method. The malformed table has
19 executor cases and 20 planner cases, each with its exact `error:` string;
examples: unknown tool `note("hello")` returns `error: unknown tool 'note';
offered now: walk_to, walk_to_map, interact, face`; a tool from the wrong
situation returns `error: run is not offered in situation 'free'; ...`;
`walk_to(19, 0)` on the bedroom world returns `error: walk_to target (19, 0)
has not been seen`; two calls return `error: more than one tool call; reply
with exactly one`; a plan without `strategy` returns `error: planner reply is
missing 'strategy'`; a 500-character strategy returns `error: planner reply
strategy must be at most 400 characters, got 500`; an unknown check returns
`error: subgoal 1 check 'note' is not one of the allowed checks: reach_map,
reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won,
advisory`; an advisory subgoal with an arg returns `error: subgoal 1 check
advisory takes no arg, got 'now'`.

The specific post-parcel plan is `have_item("OAK'S PARCEL")` plus a delivery
check `talked_to("PROF. OAK")`, with a 64-character strategy and four steps.
Rendered on `lab_parcel_received`, the prompt shows `[done] Get OAK'S PARCEL`,
`[open] Deliver it to PROF. OAK` and the strategy paragraph; the goal block is
84 tokens and the total is 563. An advisory plan on `debug_brock_done` renders
`[advisory] Catch a Pidgey` and `[done] Earn a badge`; `Plan.refresh` returns
only the hard badge subgoal as newly done, the advisory subgoal stays not-done,
and a second refresh returns nothing. A 10-step plan is accepted and every one
of the ten numbered steps appears in the rendered prompt; an 11-step plan is
rejected.

The subgoal predicates were exercised on real states: named start map true,
start map not new false, empty party not full, no badge false, no potion false,
met and unmet `talked_to`, one battle won, advisory never done, a new map
reached from the `maps_at_plan` baseline, `badge_count(1)` true on
`debug_brock_done`, held item `TEACHY TV` true there, and `party_hp_full` true
on `debug_after_brock` and false on the battle-worn `debug_brock_done` party
(35/40).

Caveats: D3 (no-plan ablation) is parked by the user, so no no-plan prompt or
token row exists. The strategy is advisory: the harness never verifies it and
the specificity rule is a prompt rule, not a validator. `named_places()` only
sees visited maps and journal text; it does not know about a name the game
printed on a place label that was never journalled. `talked_to` and
`battle_won` have no producer until Step 3, and `reach_map`/`reach_new_map`
statuses are sticky only once the runner records them, which Step 2b does not
do. A long strategy plus ten long steps can reach the 250-token goal-block cap,
which drops trailing lines; the 10-step test uses short steps and all ten
render. Parser errors report the first fault in reading order.

## Runner (H5)

`src/pokellmon/policy.py` defines the `Policy` interface: `act(obs) ->
ToolCall`, `plan(obs) -> Plan` and `peek()` for scripted policies. `AutoPolicy`
presses A on text; the runner handles AUTO itself, so an auto step is never a
model call. `ScriptedPolicy` replays a call list, `ReplayPolicy` replays a
recorded runner log (auto rows included) and `ExplodingPolicy` fails if an
AUTO-only check asks for a decision. Scripted policies declare `is_model =
False`; a real policy counts `act`/`plan` against the budget.

`src/pokellmon/runner.py` follows harness-spec section 1: read state, update
fog-of-war memory, add new journal text, classify; take AUTO for `dialogue` and
`battle` text (press A, log `auto: true`, no model call); plan at start only
(Step 4 owns the other triggers) and set `maps_at_plan` to the maps visited at
adoption; render the Observation, ask the policy for one call, execute it with
tools or navigation, append history, refresh hard subgoals and record progress.
Budget counters for model calls and tokens are in `RunConfig` and checked
before each policy call. Only a policy with `is_model = true` contributes to
`model_calls`, `tokens_in` and `tokens_out`; a scripted or replay run has zero
budget tokens. The summary also reports `rendered_prompts` and
`rendered_prompt_tokens`, a separate diagnostic total across every rendered
decision prompt, plus `model_calls_needed` (the high-level calls a model policy
would have supplied).

The step log is JSON lines with the section 8 fields: `step, frame, situation,
auto, policy, prompt_version, prompt_tokens, obs_hash, call, result,
latency_ms, tokens_out, planner_called, plan_hash`, plus `raw`,
`progress` and the full `prompt` when `store_prompts` is on. A planner call
adds `planner_prompt`, `planner_tokens`, `planner_latency_ms` and
`planner_raw`. `obs_hash` is SHA-256 of the rendered prompt and `plan_hash` of
the plan dictionary. The manifest records the policy, start state path and
SHA-256, start RAM hash, harness commit, prompt version, model, adapter hash,
seed (idle-frame offset), sampling parameters, budget caps, the plan as adopted
(not its final statuses), resume provenance and memory SHA-256, plus the final
summary.

Progress events are logged per step and never used for a decision in Step 3:
`new_map`, `map_change`, `new_item`, `new_badge`, `new_journal`, `battle_result`
(`won`/`lost` from observable HP and map change; a wipe or a move to a Pokémon
Center is a loss), `hp_change`, `level_change` and `subgoal_done`.

Memory serialisation: `Runner.save_memory(stem)` writes `<stem>.state` and
`<stem>.json`. The JSON holds world map memory (seen tiles, objects, dynamic
NPCs, visited maps), journal entries and seen text, the plan (strategy, steps,
hard and advisory subgoals with statuses, `maps_at_plan`), failed targets,
talked-to set, recent steps, counters, step number, policy cursor and prompt
version. `load_memory` restores them; advisory subgoals are forced to
not-done on load. It is setup-only: the loop never saves, loads, snapshots or
restores. `Emu.save_state_to` and `load_state_from` are the explicit setup
paths.

Replay: `ReplayPolicy` supplies every recorded call, including the auto rows.
The runner's AUTO branch consumes the auto rows, so a replay makes no model
call. The plan comes from the manifest, not from a fresh planner call.

Live-view hooks for Step 3b: `Emu.frame_hook` is called after every frame inside
`step()` and may only read. The runner can write one event per step to
`events.jsonl`, carrying the goal, strategy, plan, subgoal statuses, tools,
call and result, prompt and raw output, retrieved journal, fog-of-war grid,
counters and progress. Step 3 does not build the page.

Evidence from `spike/runner_check.py` (PASS, `spike/runner_check.txt`):

- AUTO: one `sign_open` step, `auto=1`, `model_calls=0`, row
  `dialogue/advance()` returned `ok: advanced dialogue -> free`.
- Scripted run from `route_06_viridian`: 18 rows, 13 auto, 5 model calls
  needed, 0 model calls made, 0 budget model tokens, 3,091 rendered prompt
  tokens across those 5 decisions, final Viridian City
  `(25, 39)`, RAM `7eba6ee75c1bafc3...`. Progress covered `new_map`,
  `map_change`, `new_item` (`OAK'S PARCEL`), `new_journal` and `subgoal_done`.
  The manifest has the prompt version, a real commit, seed 0, start RAM hash,
  a 64-character start state hash, the three budget keys and the plan as
  adopted with no done statuses; 18 events carry the grid, journal and
  subgoals.
- Replay from the manifest plan: 18 rows, zero mismatches on the compared
  fields (policy and latency excluded), same final RAM hash.
- Memory: saved at step 6, loaded with a fresh policy cursor, 12 continuation
  rows, zero mismatches against the uninterrupted rows 6 to 17, same final
  hash. The loaded plan kept its strategy and 3 steps, the hard `have_item`
  subgoal was done after the full run, and an advisory subgoal saved with
  `done: true` loaded as `[advisory]` with `done: false`.
- Progress unit cases: `new_map`, `new_badge`, `new_item`, `new_journal`,
  `battle_result` won and lost, `hp_change`, `level_change`, all as expected.
- Frame hook: 12,962 calls, one per frame and consecutive, same final RAM hash
  as the run without the hook.

Evidence from `spike/route_feed.py` (PASS, `spike/route_feed.txt`): the
1,394-call route has 23 metadata rows (one start load, 21 checkpoints, one end
marker), leaving 1,371 calls fed through the runner. The runner logged 1,371
rows with 594 auto text steps (517 `advance` and 77 `press_a`), 649 wait/hold/A
calls of which 4 `press_a` ran outside AUTO, 13 executor `face` calls, **192
model calls needed and 0 made**, **0 model input and output tokens**, and
533,787 rendered prompt tokens across 777 non-auto rendered prompts (about 687
each; 192 of those 777 are model decisions). The final state is Pewter Gym
`(6, 6)`, level 14, HP 38, RAM `8b6b57c1d727bc10...`, identical to the
recorded route's end hash.

Caveats: `talked_to` is saved and loaded but still has no producer, so it stays
empty. The battle win/loss label is a heuristic from HP and a Centre map change,
not a battle-result flag. Memory continuation is demonstrated with a scripted
policy cursor; a real model's sampling state is not serialised and belongs to
Step 6. `Navigator` still has no seen-tile check; model `walk_to` targets will
be checked by the H4 validator before execution. The route feed's model-call
count is a floor from a walkthrough route whose text advances AUTO can replace;
a model exploring under fog of war will need more. Run logs, states and events
live under `states/runner_check/` and are never committed. The frame hook adds
one Python call per frame; its wall-clock cost was not measured.

## Live view (Step 3b)

`src/pokellmon/liveview.py` is a standard-library HTTP server and a plain HTML
page rebuilt from the approved mockup in `docs/design/`. It is 1920x1080 with
the 1200x800 game feed in a 1224x824 bezel at top left, a 624 px right column
(NOW, GOAL & PLAN, PARTY, TEXT READ, LAST CALLS), the JOURNEY ladder and MAP
MEMORY strip below, and the top bar counters. Fonts are linked from Google
Fonts (Pixelify Sans, Silkscreen, JetBrains Mono); no font files or game
artwork, logos or sprites are in the page. The NOW icon is an abstract 8x8
pixel block generated from the call and result, not a sprite.

The page consumes `GET /frames` (base64 PNG frames, 240x160, about 5 KB each),
`GET /events` (one JSON event per step), `GET /audio` (base64 s16le stereo
chunks, 48 kHz) and `GET /status`; it posts displayed FPS, drops and audio
latency to `/telemetry`. Panels show goal, strategy, plan steps, hard and
advisory subgoals, situation and tools, the current call and result, the last
10 calls with error/ok/interrupted/auto chips, the exact prompt and raw output
in an overlay, retrieved journal text, the fog-of-war grid with seen percent,
the C0-C14/H1-H5 ladder, counters and a separate "debug, not shown to the
model" panel with exact HP and flags. The thinking overlay appears while a
model call runs; per D16 the game keeps running by default (`game_clock="run"`)
and `game_clock="pause"` holds the frame and shows the elapsed seconds. The
running-tool overlay shows the current call and its idle frame count.

Emulator hooks are read-only: `Emu.frame_hook` runs after every frame and only
encodes the screen and drains audio; `Emu.enable_audio` and `read_audio` read
the core's `StereoBuffer`. A `Pacer` sleeps to 60 fps when the view is attached,
so speed changes wall-clock time only. No frame, snapshot, memory write or
restore is added during a run. Replay is `spike/live_replay.py`: it loads the
run's start state and manifest plan, replays recorded calls to a requested
step, regenerates frames and audio, and returns the log's prompt and raw
output. Play runs the same 1x hook. Seeking resets to the start and replays;
on the 1,394-call route a late seek would be slow.

Evidence:
- Browser run: the continuous route played live at 1x. At step 73 the page
  counters had `server_frames=20,183`, `displayed=17,389`, `received=17,404`,
  `dropped=30` (0.17%), `audio_chunks=17,728`, `underruns=0`; the sampled
  telemetry read 60 FPS, 350 displayed over 359 received and 6 drops. The
  route session reached step 73 (Oak's lab battle menu). Screenshot:
  `states/live/live_route_shot.png` (step 38, Oak's lab battle); recording:
  `states/live/live_route.webm` (30.0 s, 901 frames, 0 dropped frames,
  34.8 encoded fps, source 50.4 fps).
- Audio: 48,216 measured stereo samples per 60 frames gives 48,216 Hz
  (requested 48,000); nonzero samples; WAV
  `states/live/audio_probe.wav` (192,908 bytes). Browser AudioContext reported
  `baseLatency` 5.8 ms and `outputLatency` 16 ms, with 0 underruns over 17,728
  chunks; the page schedules 80 ms ahead and delays video by 80 ms.
- View on/off: the 18-step scenario at 1x took 216.0 s live and ended at
  `7eba6ee75c1bafc373f82c5688f0c3ec4e6a2c49b7231cdc394cc6257269536b`,
  identical to the headless run. A shorter 1-step pair in `live_check` also
  matches (`3bb6a55a194f0d00...`).
- Thinking clock: a fake model policy sleeping 200 ms produced 13 idle frames
  and 13 live frames/audio chunks in `run` mode, and 0 frames and 0 idle frames
  in `pause` mode; one model call each, thinking cleared afterwards.
- Replay: `live_check` seeks a recorded step, reads a non-empty prompt and raw
  output, and reaches the original final hash. The browser replay at step 16
  shows the prompt, raw `walk_to(13, 35)`, parcel journal entries and 27% map
  memory; screenshot `states/live/live_replay_shot.png`.
- `spike/live_check.py` prints `H5 live: PASS` and writes
  `spike/live_check.txt`; it covers the server endpoints, audio probe,
  one-step view pair, thinking clock and replay seek.

Caveats: the browser zoom on this origin is 0.75, so full-page screenshots
show the 1920x1080 page at the top left of a larger image; the page itself is
fixed at 1920x1080 for OBS. The route's cumulative counters cover about 336 s,
and a 5 s sample read 60 FPS; the planned 10 s sample series was interrupted
by the user, so the 2-minute figure is the cumulative segment, not a single
clean series. The WebM is a CDP screencast without audio; the WAV and browser
telemetry are the audio evidence. The live route was stopped at step 73, so
its final hash is not the route end; the scenario pair covers a full-run hash.
The replay journal is rebuilt from replayed states, not from the original
journal object. Replay seeking an arbitrary late step of the continuous route
requires replaying from the start. `talked_to` is still empty. No new
dependencies were added.

### Replay controls, counters and scaling fix (2026-11-17)

The replay page had four defects: the replay bar only appeared with
`?replay=1`; the slider and label stayed at `STEP -`/0 while the server index
advanced; the page was a fixed 1920x1080 box that clipped smaller viewports;
and the replay engine hardcoded zero counters, a fake `start` trigger and no
planner history. Playback also only showed the last frame of a seek and could
wedge when a tool row raised.

Fixed in `src/pokellmon/liveview.py` and `spike/live_replay.py`:

- Replay mode is detected from `/replay/info` on every load; the bar is shown
  without a query parameter and hidden on a live-only server.
- `/replay/info` now carries `index`, `playing` and `error`; the page sets the
  slider value and `STEP n / last` label from it and updates both from every
  event. Play and failure state also sync from `/status`.
- A `#stage` wrapper keeps the 1920x1080 layout and applies
  `min(1, width/1920, height/1080)` with a centered transform, so it scales
  down to the viewport, never up, and is scale 1 at 1920x1080 for OBS. The
  replay bar is inside the stage, so it stays on screen.
- `replay_counters(rows, index, manifest)` computes the real counters from the
  log: model calls include executor and planner calls for a model policy,
  tokens use the recorded server usage with the local estimate as fallback,
  latency/cost come from the rows and manifest, and invalid calls, tool errors
  and battles are separate. Scripted and oracle logs report zero model calls.
- The event carries the recorded planner fields: `planner_called`,
  `planner_trigger`, `planner_reasons`, `planner_rejected`, the adopted
  `planner_plan`, a per-step `planner_history`, and `plan_note`. A rejected
  plan is shown as `NO PLAN ADOPTED` in the replan label and the subgoal panel;
  the strategy line shows the proposal as `PROPOSED (REJECTED): ...` and the
  prompt overlay's planner history repeats the full proposal and error. The
  Qwen start proposal was "Go to the Route 10 sign to find the starter. Choose
  Bulbasaur...", which is pretraining knowledge, not observation. No start plan
  is invented.
- Replay order now matches the runner: planner think frames, then executor
  think frames, then the tool call. The Qwen pilot replays to its exact final
  RAM hash `cb22a78dc5dff293...`, with every row's frame and position matching.
- A seek animates the target row (the hook is set before it runs) and steps
  the planner's think frames without pacing them. The play loop is guarded and
  clears `playing` with `error` on failure. A replay `RLock` serializes
  seek/step/play, and the slider debounces requests, so concurrent seeks can no
  longer interleave on the shared emulator.

`spike/live_check.py` grew four checks: page-source/fit assertions, an event
counter unit test, the Qwen counters (120 calls, 104,292/1,617 tokens, 29 tool
errors, 3 rejected planners, and the first proposed strategy), and a motion check that seeks two positions
(`(6, 6)` to `(6, 8)`) and gets different PNG frames and pushed frames. It
still checks the scenario replay hash. `spike/live_check.txt` prints
`H5 live: PASS`; the full-suite run is recorded below.

Browser evidence (browse tool, fixed server at `http://127.0.0.1:8781/`,
2016x1212 viewport): the bar is `display:flex` with no query parameter; the
label is `STEP 0 / 116`; the stage transform is
`translate(-50%, -50%) scale(1)` and the bar's rect is inside the viewport;
PLAY advances the server to step 4 while the canvas pixels change; +1 and -1
move the slider/label; the slider at 40 shows 44 calls and 37.9K tokens; the
ERRORS filter jumps to step 0 (`walk_to(6, 5)` blocked); PROMPT shows the
1,981-character prompt, raw `walk_to(6, 5)` and the rejected planner history;
DEBUG toggles its overlay; the chips read `QWEN/QWEN3.5-4B` and `LLM · L2`.
The screenshot and a 19 s/283-frame WebM are in the agent's private temp
folder (`live_replay_8781_final.png`, `replay_8781.webm`), not in the repo
because the game frame is ROM-derived.

Caveats: a large slider jump replays the exact idle frames of every earlier
row, so step 40 takes about 3 s and step 116 about 6 s; step ±1 is about 1 s.
The planner think frames are stepped but not paced during a seek (Play does
pace them). The Qwen counter check skips when the local pilot log is absent.
The page was verified at 2016x1212; the scale math is
`min(1, width/1920, height/1080)`, and the bar is inside the scaled stage.

## Planner triggers (H7)

`src/pokellmon/triggers.py` holds the trigger rules as pure functions.
`progress.py` adds a `whiteout` event. The runner detects triggers after each
step and calls the planner at the start of the next step, so the planner sees
the state and history after the triggering action.

| Trigger | Rule and exact reason |
|---|---|
| `start` | first step, no plan yet; reason `start` |
| `subgoal done` | hard subgoals only from `Plan.refresh`; reason `subgoal done: <text>`; advisory subgoals are forced not-done and never appear |
| `step failed twice` | two consecutive model-tool decisions with the same target key and an `error:` result; reason `same target failed twice: <target>` |
| `stall` | one signature 4 or more times in the last 12 model-tool decisions; reason `stall: signature <hash> x<n> in <window> decisions` |
| `whiteout` | a battle-to-Pokémon-Center transition, or a Centre entry during a call other than a `walk_to_map` whose resolved target is that Centre; reason `whiteout: <map>` |
| `progress` | new badge, new key item or TM/HM, first-visit map, or a new journal entry matching the frozen instruction pattern; reasons `new badge: n`, `new key item: <name>`, `new map: <name>`, `new journal instruction: <text>` |

The stall signature is map, position, situation, and a SHA-256 prefix over
party names/HP/max HP and flags (`action_signature`). Only model-tool decisions
enter the stall and repeated-target history; auto text, raw waits and the
executor `face` do not. A stall replan clears the decision history so a second
stall needs a fresh four repeats. `StallGuard` marks the run stalled on the
second stall replan with no progress between; the runner keeps going until the
budget ends and stops issuing stall replans. Progress means a hard subgoal
done, new badge, key item/TM, first-visit map or journal instruction.

The planner prompt uses one of the existing trigger values plus `progress`
(new in Step 4); the plan schema, system text and tool schema are unchanged.
The step row records `planner_trigger` (primary value), `planner_reasons` (all
exact strings), `planner_trigger_step`, `planner_plan` (the adopted plan),
`stalled` and the planner prompt/raw/tokens. Memory saves trigger state
(decision history, attempts, stall guard, pending triggers, replan/whiteout
counters); replay supplies recorded `planner_plan` values in order.

Evidence from `spike/trigger_check.py` (PASS, `spike/trigger_check.txt`):
hard-only subgoal done with the advisory untouched; the same target failing
twice; 4-in-12 stall versus three repeats and 12 distinct decisions; whiteout
versus a normal battle end, including the voluntary-Centre exclusion; new
badge, key item plus new map, journal instruction versus ordinary text/item;
two stall replans without progress stalled, with progress not stalled; runner
start, subgoal done, failed-twice, one-stall and two-stall cases with exact
reasons; a normal recorded route window (steps 2 to 79) with no stall or
repeated-target trigger; and the recorded forest retry segment (steps 1279 to
1311) firing a stall (`signature 1dc03fdc… x4 in 12`) and two repeated
`walk_to_map@1,0:Route 2 Forest North Gate` failures.

The 18-step runner scenario now replans three times: step 2 `progress`
(`new map: map 5,3`), step 9 `subgoal done` (`Get OAK'S PARCEL`) with `new key
item: OAK'S PARCEL`, and step 17 `progress` (`new map: Route 1`). Its replay
and memory continuation stay identical.

The 1,394-call route through the Step 4 runner: 192 action decisions plus 38
planner calls = **230 model calls needed, 0 made, 0 model tokens**; 815
rendered prompts and 559,418 rendered prompt tokens; final Pewter Gym `(6, 6)`,
level 14, HP 38, RAM `8b6b57c1d727bc10...`, identical to the recorded end.
Trigger reasons: 21 `subgoal done`, 12 `progress`, 3 `stall`, 1 `step failed
twice`; no stall-to-stalled because progress intervened. The three stalls are
real route events at steps 1043, 1297 and 1332.

Caveats: there is no saved state inside a Pokémon Center, so the whiteout check
builds the after-state by relabelling a recorded healed state to the Viridian
Centre map; the call-context exclusion is a heuristic. Whiteouts that happen
inside a tool call are not visible as a before/after battle transition; the
call rule covers a Centre entry during a non-Centre call. Stall counts
model-tool decisions, not every logged step. The route feed reports 38 planner
calls in the summary but 37 planner rows, because the final pending trigger is
consumed before the scripted policy exhausts; no step follows to carry the last
planner row. The progress rule is conservative: ordinary items and ordinary
journal text do not replan. A stalled run continues; it is not stopped. The
planner prompt gains the value `progress`, but the plan and prompt text are
unchanged.

## Oracle (H6, Gate 1)

`src/pokellmon/oracle.py` is the oracle arm. Its `act(obs)` and `plan(obs)`
take only the `Observation`; static species, move, type and map-name tables are
general mechanics, not observation reads. The generic rules are named and
decorated with the Observation fields they read; `RULES` is the field-list
contract. `src/pokellmon/oracle_scripts.py` holds the D7 one-off intro and
parcel calls copied from the recorded route; they are marked `oracle_scripted`
and are never training data.

Rules: `battle_move` scores the party's moves with power, type chart and STAB
and returns the best slot; `take_unvisited_exit` and `take_visited_exit` pick
the nearest exit, skipping a destination recorded as failed; `explore_frontier`
walks to the nearest seen frontier; `heal_at_centre` heals below 35% HP at a
known Centre; `grind_after_loss` uses raw `hold_step` in grass after a
whiteout/loss (scripted/no-cue); `raw_recovery_step` is a raw settle step for a
stuck recovery (scripted/no-cue); `advance_text`, `choice_answer` and
`fallback_interact` complete the dispatch. The unnamed Pallet→Route 1 and
Route 1→Viridian connections have no in-prompt destination name; the oracle
uses the static map table for those two crossings, marks them `oracle_no_cue`
and excludes them from training.

Evidence from `spike/oracle_check.py` (PASS, `spike/oracle_check.txt`):

- Field lists: all nine rules plus the planner declare only rendered
  Observation fields (`goal`, `strategy`, `subgoals`, `plan`, `situation`,
  `tools`, `location`, `position`, `party`, `bag`, `badges`, `local_map`,
  `known`, `journal`, `recent`, `enemy`). The source `obs.<field>` accesses are
  a subset of each declaration, and every declared field has a marker in at
  least one of the 10 sample prompts. The scripted rules
  `grind_after_loss` and `raw_recovery_step` use `hold_step`, which is not in
  the model tool schema, and are marked no-cue.
- **Gate 1:** from `states/bedroom.state` the oracle run through the runner
  reaches Viridian City in **103 rows** (C0-C8, H1-H3), final map Viridian City
  `(25, 39)`, RAM `57e4e4ba23cae129...`, no stall, 0 model calls. The D7 intro
  run is 84 scripted rows; the two no-cue connection rows are
  `walk_to_map("Route 1")` and `walk_to_map("Viridian City")`. The same log
  replays to the same RAM hash in 103 rows with no compared-field mismatch.
- The 18-step runner/trigger checks stay green; the oracle's generic plan uses
  `reach_new_map` and the Step 4 triggers replan on new maps.

Longer probe (not in `check_all`, log `states/oracle/pewter_probe2.jsonl`):
2,500 rows in 60 s, highest checkpoint **C10** (Viridian Forest), level 9,
one whiteout to the player's house 1F after a forest loss, no Centre visited.
It did not pass the forest: the house recovery raw steps looped at `(8, 5)`
and `grind_after_loss` had no grass there, so no grinding rows. The ladder
C0-C10 is observed; C11-C14, H4 and H5 are not.

D6 proposal, with the evidence above and the Step 1/2 route: heal when party HP
is below 35% of max, and at a known Centre; after a whiteout or lost battle,
grind to `max(level at loss + 2, 10)` and cap the grind at 14 before the gym.
Do not grind proactively when the observation has no trainer cue; it has no
trainer roster, so the stall detector is the backstop. The route evidence is a
level-8 loss to Liam, level 12 before Viridian Forest and level 14 for Brock;
the oracle reached C10 at level 9 before its forest whiteout.

Caveats: the D7 intro/starter/rival and parcel are scripted and excluded from
training; the two unnamed connection crossings are no-cue static-table lookups
and excluded. The whiteout destination can be the player's house when no
Centre has been visited; `whiteout_from_call` and `progress.is_whiteout` now
accept both. The long probe's recovery loop is a tool/navigation gap at the
house stairs, not a scored Gate 1 failure. The field-list test checks declared
fields and direct `obs.<field>` reads; helper reads are covered by the
declarations. The oracle planner is generic and does not know Pewter or Brock.
The gate uses a policy stop at Viridian, not a runner milestone stop. The
longer probe is manual evidence, not part of `check_all`.

## Model client (H8)

`src/pokellmon/llm.py` is `LLMPolicy`: a standard-library OpenAI-compatible
chat client. It sends one request per decision and never retries. A reply
fails the Step 2 validator (`validate_tool_call` against the current situation
and offered tools) and the policy returns the sentinel `invalid()` while
exposing the `error: ...` string on `rejected`; the runner writes that string as
the step result, so the model sees the rejection in the next observation. The
planner uses `validate_planner_output` with the place names the game has
surfaced; an invalid planner reply keeps the previous plan and is logged as
`planner_rejected`. Transport and HTTP errors raise `ModelRequestError` and stop
the run with the manifest written; nothing is retried.

The runner hands the exact rendered planner prompt (which knows the trigger) to
the policy, so the logged and sent planner prompts are identical. Server
`usage.prompt_tokens` and `usage.completion_tokens` are recorded in
`tokens_in`/`tokens_out` and in the run counters when present; the local token
estimate remains in `prompt_tokens`. `RunConfig` gained a `max_seconds` safety
cap (manifest `budget.max_seconds`) and an `endpoint` field. The client sends
`Authorization: Bearer`, `ngrok-skip-browser-warning: true` and, for Qwen3.5,
`chat_template_kwargs={"enable_thinking": false}` so thinking is off.

`spike/llm_check.py` (PASS, `spike/llm_check.txt`) runs a local fake
OpenAI-compatible server. It verifies the request body (model, temperature 0,
top_p 1, `max_tokens`, one user message, thinking off), auth and ngrok headers,
real usage tokens, one request per decision, malformed and unoffered replies,
the transport-error path, and a two-step runner run where the first reply is
malformed: the row is `invalid()` with the validator's error as `result`, the
server's token counts reach the summary, the exported planner prompt is the one
that was sent, and the manifest records the endpoint and the safety cap.

## Kaggle base-Qwen pilot (Step 6)

The pilot harness is `spike/live_llm.py`: `LLMPolicy` from
`states/bedroom.state` with `game_clock="run"`, the live view at 1x, a
`--max-seconds`/`--max-steps`/`--max-model-calls` safety cap and a `--smoke`
endpoint call. `spike/kaggle/serve_qwen.py` is the private Kaggle script that
installs vLLM, serves `Qwen/Qwen3.5-4B` on port 8000 with an API key and starts
ngrok. Secrets live only in the private temporary kernel copy.

**ngrok domain.** The account's free static development domain is
`<static-ngrok-domain>` (listed with the ngrok API, which
needs an API key: the agent authtoken is rejected with `ERR_NGROK_206`). Two
`ngrok http 8000` probe runs on Kaggle produced different ephemeral
`*.ngrok-free.app` URLs, so the agent does not claim the static domain
implicitly, and the free plan cannot reserve or rename one (`ERR_NGROK_401`;
`PATCH /reserved_domains` rejects `domain`). The static `.dev` host is also
blocked from the dev machine by TLS proxy with an HTML 403, while `*.ngrok-free.app`
reaches ngrok normally. The pilot therefore uses the ephemeral
`*.ngrok-free.app` URL printed by the kernel; it is read from the live
`kaggle kernels logs -f` stream, so no paste service is involved. This is a
deviation from the static-domain instruction forced by the two host blocks.

Pilot evidence follows after the run.

**Run (2026-11-17).** Kaggle T4 x2 (15,360 MiB each), vLLM serving
`Qwen/Qwen3.5-4B` in fp16 with tensor parallelism 2 and an 8,192 token limit,
smoke call 2.7 s (`ready`, 20/2 tokens), then one L2 run from
`states/bedroom.state` with the live view at 1x, `game_clock="run"`,
`real_time=true`, `fps=60`. Safety cap: 120 model requests, 400 steps, 900 s.
The run stopped on the model-call cap after 194.5 s.

| Measure | Value |
|---|---|
| Steps / executor model calls | 117 / 117 (plus 3 planner calls = 120 requests) |
| Valid-call rate | 1.000 (0 rejected replies) |
| Tool error rate | 0.248 (29 of 117; 17 blocked, 12 outside the map) |
| Latency | mean 978.7 ms, median 967.8 ms, p95 1,055.0 ms, max 1,120.2 ms |
| Planner latency | mean 4,762.9 ms (3 calls) |
| Tokens | 104,292 in / 1,617 out; 869.1 in and 13.47 out per request |
| Idle frames (D16) | 6,854 total, mean 58.6, median 58, max 67; 114.2 s at 60 fps |
| Highest checkpoint | C0 (Player's house 2F); no H1-H5 |
| Final state | Player's house 2F `(6, 8)`; 0 battles, 0 auto steps |
| Manifest | `spike/pilot/qwen_base_manifest.json` (start RAM `06d99d6a698c1ff4...`, harness `58a20a6`) |

The model produced well-formed calls but never left the bedroom: every one of
the 117 calls was `walk_to`, oscillating between `(6, 6)`, `(6, 7)` and
`(6, 8)` (56, 34 and 27 rows). It kept trying the stair tile `(6, 5)`, which is
a door/warp and comes back `error: target (6, 5) is blocked`, and tiles
`(6, 9)`/`(6, 10)`, which are outside the map. All three planner replies were
rejected by the Step 2 validator without retry: the start plan used
`"check": "reach_map(arg Route 10)"` and the two stall replans used
`"check": "reach_new_map()"`, so no plan was adopted and the executor prompt
had an empty plan. This is the expected un-finetuned baseline: valid syntax,
no exploration strategy.

A first attempt of the same pilot stopped after 32 steps/75.9 s on a transport
error (`SSL: UNEXPECTED_EOF_WHILE_READING`) from the proxy-mediated ngrok
path; the client does not retry, so the run stopped with its manifest. The
endpoint answered the next request, and the clean rerun above completed. Both
the aborted attempt and the clean run used the same prompt, model and caps.

The raw step log stays in gitignored `states/pilot/qwen_base.jsonl` because the
prompts contain game text; only the stats and manifest are committed.

**Long base-Qwen runs (2026-11-17 evening).** The next serving attempt ran on
Kaggle T4 x2 with vLLM 0.34.0 and the same ephemeral ngrok path. Three changes
made this run possible:

- **Text-only serving.** `--limit-mm-per-prompt '{"image": 0, "video": 0}'`
  stops vLLM from profiling or caching the vision encoder.
- **A linker stub for flashinfer.** Its nvcc JIT links `-lcuda`, but the Kaggle
  image only ships `libcuda.so.1`; a `cuda-stub/libcuda.so` symlink on
  `LIBRARY_PATH`/`LD_LIBRARY_PATH` lets the JIT finish. Without it, engine
  init died after the encoder/flashinfer stage on every attempt.
- **One keep-alive connection.** `LLMPolicy` opened a fresh TLS connection per
  request, and the proxy-mediated path reset the ngrok host after roughly
  60-90 handshakes: all five `*.ngrok-free.app` edge IPs answered `000` and
  recovered only after ~90 s idle. `spike/live_llm.py` now subclasses the
  policy with a single `http.client.HTTPSConnection`, eight retries with
  backoff, and `--timeout-keep-alive 75` on the server. The three runs below
  made 516 executor calls (plus 10 planner requests) with **no transport
  errors**.

| Run | Start | Steps | Calls | Valid | Tool err | Latency mean | Highest | Final | Stop |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `qwen_long3_bedroom_t0` | bedroom | 223 | 223 (+3) | 1.000 | 0.251 | 669 ms | C0 | house 2F `(6, 7)` | tokens |
| `qwen_long3_rival_t0` | route_05_rival | 178 | 176 (+4) | 1.000 | 0.023 | 716 ms | **C6** (new) | Pallet Town `(7, 14)` | calls |
| `qwen_long3_viridian_t0` | route_06_viridian | 117 | 117 (+3) | 1.000 | 0.000 | 725 ms | C8 (already set) | Viridian City `(25, 32)` | calls |

The bedroom start reproduced the pilot's mode collapse at larger scale: all
223 calls were `walk_to`, with 59/56/52 calls pacing `(6, 7)`, `(6, 6)` and
`(6, 8)` and 56 errors on blocked `(6, 5)` or outside `(6, 9)`. The rival
start reached Pallet Town and earned C6 at step 28; the Viridian start walked
52 tiles with zero errors but earned no new checkpoint and never used
`interact`. All three ended in a two-tile loop. The base model can move when
the observation already carries a party, a map and a goal, but it has no
exploration or interaction strategy of its own.

The first run stopped on the runner's default 200,000-token cap after 291 s,
not on the wall-clock cap. The engine start to `SERVER_READY` took about 8
minutes; the Qwen weights are downloaded on every fresh kernel because the
Kaggle dataset upload of the model failed at 90% and left no dataset.

The live view's "GAME RUNNING" counter used `performance.now()` against an
epoch-seconds `thinking_since`, so it showed roughly `-1.79e9 s`; it now uses
`Date.now()` and counts up from zero.



## Named exits and warp use (2026-11-17)

`walk_to_map(name)` used to resolve any map name in the static table, even when
the observation had hidden the destination as `unvisited exit`. A model could
therefore spend pretraining knowledge (“Player’s house 1F”, “Viridian City”)
to take an exit with no in-game cue. At the same time `walk_to` refused warp
tiles, so the bedroom offered only that hidden name or a blocked wall.

Fixed without changing the prompt text or allowing collision traversal:

- `Navigator.walk_to(x, y)` recognises a warp tile and **uses** it: it walks to
  a walkable neighbour with the normal path search (collision, objects and
  other warps still avoided) and holds into the door with `_try_warp`. It
  returns `ok: entered <map>`. A non-warp blocked tile still returns
  `error: target ... is blocked`; the path is unchanged.
- `LLMPolicy.act` gates `walk_to_map(name)`: `named_map()` resolves the name and
  accepts it only when it is in `named_places(obs)` (visited maps from KNOWN,
  the current location, or a name in TEXT READ). Otherwise the reply is
  `invalid()` with `walk_to_map target '...' has not been named; walk to the
  exit tile instead, or visit it first`. The oracle arm keeps its marked
  static fallback.

Evidence:

- `spike/nav_check.py`: from `states/bedroom.state`, `walk_to(10, 2)` returns
  `ok: entered Player's house 1F` (the prompt’s `warp (10, 2) -> unvisited
  exit`); `walk_to(6, 5)` (the sign/wall) still returns `error: ... is
  blocked`. `T3 gate: PASS`.
- `spike/llm_check.py`: `walk_to_map("Player's house 1F")` is rejected while
  only `Player's house 2F` is visited, and accepted once the map is in KNOWN.
  `H8 llm: PASS`.
- `spike/oracle_check.py` (Gate 1), `runner_check.py`, `trigger_check.py` and
  `live_check.py` remain green. The full suite is cited below.

Caveats: the Qwen pilot log predates this fix, so its C0 result and the
`walk_to(6, 5)` / `(6, 9)` / `(6, 10)` errors stand as a pre-fix baseline. The
model still can target an in-map tile outside the rendered window if it
guesses one: `Navigator.walk_to` only checks `world.is_seen` when a world is
attached, and the runner constructs `Navigator(emu)` without one. That is a
separate information-boundary gap, not the exit-name leak fixed here.

## World memory (H1)

`src/pokellmon/world.py` keeps per-map seen tiles, seen objects and signs, and
visited maps. `update(state)` marks the 15x10 player-centred window (7 tiles
left/right, 4 up and 5 down) as seen, but only in-bounds map tiles. Terrain
comes from `maps.py`, generated from pret metatile behaviours: `.` walkable,
`#` blocked, `G` tall grass, `W` water, `I` ice, `D` door/warp. Static map
objects and signs render as `N`/`S`; active object events from `gObjectEvents`
render as `N` at their current positions and refresh every update, so moving
NPCs update. The player is `P`; unseen or out-of-map tiles are `?`.

`render(state)` prints the local window, percent of the map seen, exits seen
(warps/connections whose tile is seen; destination names only for visited maps)
and the nearest frontier: seen walkable tiles next to unseen tiles, with BFS
step counts. `Navigator(emu, world)` rejects `walk_to` targets that are not
seen, as a separate check; path planning is unchanged.

Evidence from `spike/world_check.py` (PASS; screenshots `states/world_*`):

| State | Check |
|---|---|
| `route_00_bedroom` | 10 rows, P at column 7/row 4, stair `D` visible |
| `pallet_town` | house door `D`, sign `S`, NPC `N` visible |
| `route_06_viridian` | bottom-edge `?` rows beyond the map |
| `debug_grind5` | Viridian Forest terrain and player |
| `debug_after_brock` | Pewter Gym terrain, NPCs and signs |
| `world_oldman` | old man at `(21, 11)` and woman at `(20, 12)` as `N` |
| `world_signlady` | sign lady at `(12, 2)` as `N` |
| `world_gymnpcs` | Brock `(6, 5)`, Liam `(5, 8)`, Gym Guy `(7, 12)` as `N` |

- Seen grew from 75 to 135 tiles over four `up` steps in Viridian City.
- Seen target `(25, 35)` returns `ok`; unseen target `(19, 0)` returns
  `error: target (19, 0) has not been seen`.
- After the walk, percent seen is 7.0% and the frontier lists `(25, 31)` at
  4 steps.

Caveats: the window is player-centred; `gCamera` is not read, so out-of-map
border tiles render as `?` rather than the decorative border. Active object
events show current NPC positions; a moving NPC that leaves the window is not
retained (static map objects and signs are retained once seen). `walk_to` has
the seen check; `walk_to_map` targets are exits and are not seen-checked.
Percent seen uses all map tiles, not only reachable tiles. Some route
checkpoints were captured mid-fade (black), so the five samples use settled
states (`pallet_town`, `debug_grind5`, `debug_after_brock`).

## Unified checks

`spike/check_all.py` runs the nav, tool, eval, determinism, text, world,
journal, observation, prompt, runner, live, trigger, oracle, LLM-client and
route-breakdown checks; `--full` also feeds the recorded route through the
runner and replays the continuous route. It refuses to start when `src/` or
`spike/` is dirty (except the generated `check_results.txt`,
`observation_samples.txt`, `prompt_samples.txt`, `runner_check.txt`,
`route_feed.txt`, `live_check.txt`, `trigger_check.txt`, `oracle_check.txt`
and `llm_check.txt`), and records the tested commit and tree. The full run on
2026-11-17 at 19:33 (commit `898d893`, tree
`b6e5b82b011ff531ced7ce436474c3de8b04649a`, `code_clean: True`) wrote
`spike/check_results.txt` with every check PASS, including `runner_check: PASS
H5 runner: PASS`, `live_check: PASS  H5 live: PASS`, `trigger_check: PASS  H7
triggers: PASS`, `oracle_check: PASS  H6 oracle: PASS`, `llm_check: PASS  H8
llm: PASS`, `nav_check: PASS  T3 gate PASS, 11 checks`, `route_feed: PASS
action decisions 192 planner calls 38 model calls needed 230` and
`route_replay: checks: {'map': True, 'position': True, 'flags': True, 'level':
True, 'hp': True, 'ram': True}`. `spike/oracle_check.txt`
and `spike/llm_check.txt` record the Gate 1 and model-client detail. The
checked code uses `Emu(strict=True)` in all emulator checks. If the
memory-written tool fixtures are missing, `check_all` runs
`spike/make_fixtures.py` first as a non-strict setup step.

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

Full WRAM + IWRAM hashes, every 500 frames, from a fixed save state. An earlier
hash bug (`ffi.buffer(ptr)` without a length hashed only pointer-sized slices)
was found and fixed.

- **Battle**: `states/rival_battle.state`, 80 fixed A presses (hold 10 frames,
  wait 90), including the move choice and battle text. 16 interval hashes, final
  frame 29909, final situation `free`.
- **Dialogue/walk**: `states/bedroom.state` through the walk to the Oak trigger
  at `(12, 1)`, then 32 fixed A presses. 11 interval hashes, final frame 12717,
  final situation `dialogue`.
- 5/5 runs in one process matched for both replays, and a sixth run from a fresh
  Python process matched the first run. No divergence, so no region search was
  needed.

Raw hashes: `spike/determinism.json` (5 runs) and
`spike/determinism-fresh.json` (fresh process). Reproduce with
`spike/determinism.py`.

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

| State | Frame | Situation | Map | Position | Party | Notes |
|---|---|---|---|---|---|---|
| `title` | 870 | non_gameplay | menu | - | 0 | title screen |
| `intro_oak` | 1764 | non_gameplay | intro | - | 0 | Oak speech |
| `rival_name` | 5500 | non_gameplay | intro | - | 0 | rival naming |
| `bedroom` | 7204 | free | Player's house 2F | 6,6 | 0 | canonical start |
| `pallet_town` | 8045 | free | Pallet Town | 6,10 | 0 | first overworld state |
| `oaks_lab` | 8485 | free | Oak's lab | 6,8 | 0 | before Oak trigger |
| `starter_scene` | 12759 | free | Oak's lab | 6,4 | 0 | scene 2, choose a ball |
| `adv_3` | 13421 | choice | Oak's lab | 8,5 | 0 | starter yes/no; A selects YES |
| `lab_after_starter` | 19993 | free | Oak's lab | 8,5 | 1 | `0x828` true |
| `rival_battle` | 21909 | battle | Oak's lab | 5,8 | 1 | battle intro |
| `battle_text` | 25029 | battle | Oak's lab | 5,8 | 1 | battle text, not the menu |
| `battle_menu` | 25649 | battle_menu | Oak's lab | 5,8 | 1 | FIGHT/BAG/POKeMON/RUN |
| `battle_moves` | 25809 | battle_moves | Oak's lab | 5,8 | 1 | TACKLE/GROWL move list |
| `fight_78` | 29709 | free | Oak's lab | 5,8 | 1 | battle finished here (won); `0x258` true |
| `post_battle_free` | 31729 | free | Oak's lab | 5,10 | 1 | free movement restored |
| `sign_before` | 8113 | free | Pallet Town | 9,10 | 0 | facing the town sign |
| `sign_open` | 8273 | dialogue | Pallet Town | 9,10 | 0 | text activity 2 |
| `sign_closed` | 8365 | free | Pallet Town | 9,10 | 0 | text activity 0 |
| `dialogue_yesno` | 14251 | choice | Oak's lab | 8,5 | 1 | nickname yes/no; B selects NO |
| `menu_start` | 3260 | menu | Celadon Condominiums 3F | 3,9 | 6 | START menu with description |
| `menu_party` | 3512 | party_menu | Celadon Condominiums 3F | 3,9 | 6 | party screen |
| `fixture_free` | 3138 | free | Celadon Condominiums 3F | 3,9 | 6 | endgame fixture |
| `fixture_bag` | 3554 | bag_menu | Celadon Condominiums 3F | 3,9 | 6 | bag open, items decoded |
| `fixture_dialogue` | 2132 | dialogue | Celadon Condominiums 3F | 3,9 | 6 | NPC dialogue |
| `after_start_close` | 3442 | free | Celadon Condominiums 3F | 3,9 | 6 | START menu closed |
| `after_party_close` | 3694 | menu | Celadon Condominiums 3F | 3,9 | 6 | party closed, back to START |
| `after_bag_close` | 3736 | menu | Celadon Condominiums 3F | 3,9 | 6 | bag closed, back to START |
| `wild_intro` | 33881 | battle | Route 1 | 13,39 | 1 | Pidgey Lv3 intro |
| `wild_menu` | 34221 | battle_menu | Route 1 | 13,39 | 1 | wild action menu |
| `wild_moves` | 34351 | battle_moves | Route 1 | 13,39 | 1 | Tackle/Growl |
| `wild_faint` | 36271 | battle | Route 1 | 13,39 | 1 | Pidgey 0/16 |
| `wild_run_menu` | 38173 | battle_menu | Route 1 | 12,39 | 1 | RUN selected, Pidgey Lv2 |
| `wild_run` | 38303 | battle | Route 1 | 12,39 | 1 | "Got away safely!" |
| `wild_free` | 37121 | free | Route 1 | 13,39 | 1 | back to overworld |
| `wild_run_free` | 38613 | free | Route 1 | 12,39 | 1 | back to overworld |

## Limitations and unverified items

- Brock's flag flip was not observed at runtime. Source and positive control
  agree, but a pre-Brock save is still the missing evidence.
- Viridian and Pewter were not visited. Their map ids come from pret.
- The text-activity byte at `0x02021849` has unknown source identity. It is used
  only as an auxiliary signal, not as `sMessageBoxType`.
- The choice detector is structural: an active 6x4 window. It was verified on
  the starter and nickname prompts; another dialogue with a 6x4 window could
  false-positive.
- `gBattleCommunication` menu states were verified on rival and wild battles;
  other trainer classes are untested.
- The classifier was checked on 35 named states, not on every menu (Pokédex,
  save, options) or every full-screen UI. The diploma screen labels `free`.
- Wild battles were tested against Pidgey, Rattata and Growlithe. Multi-Pokémon
  wild battles, other species, forced switches and the "use next POKeMON?"
  prompt are untested.
- Nonzero status and enemy moves are not covered; status is all `OK` in the
  recorded states. PP Ups are decoded from the party `ppBonuses` byte; the
  synthetic fixture's Cut 48/30 is still a hand-written fixture, not a
  PP-Up-verified save.
- `switch` and `use_item` success paths use a synthetic fixture party and a
  copied Potion; they are not normal play. The endgame fixture route to Route 7
  now works, but its bag has no Potion in the first slots and its first battle
  (Growlithe) can use Roar, so the item success test still uses the copied
  fixture. The badge flags were set in the synthetic field state because traded
  level-100 Pokémon ignore orders without badges.
- The two non-slot-1 oracle states come from the endgame fixture on Route 7
  (Growlithe; Venusaur slot 2, Nidoking slot 4).
- T3 covers 16 maps; caves, water, multi-map routes and trainer battles on the
  way are untested.
- `walk_to` retries around ledges and moving objects; a permanently blocked
  target still returns an error.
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

.venv/bin/python spike/determinism.py --replay both --runs 5

.venv/bin/python spike/gen_data.py
.venv/bin/python spike/tool_check.py
.venv/bin/python spike/eval_battle.py
```

The ROM, saves, states and `scratch/` are gitignored and must not be published.
The pre-registered milestones are in `docs/milestones.md`.

## Field item use (RunConfig.field_items, 2026-12-12)

The planner may write one `use_item("<ITEM NAME>", <slot>)` line before
`set_target`; the runner then uses the item on the field
(`Tools.use_field_item`). The flow is the game's own: START -> BAG (the
pocket and list cursors are clamped by pressing left/up) -> the item's USE ->
the field party screen -> the item's message -> bag -> START -> overworld.
`start_menu.c`, `item_menu.c` and `party_menu.c` in pret were the reference
for the order and the cursor behaviour.

Verified with `spike/field_item_check.py`: in the simulator and in FireRed
(state `tables/deepseek_flash_v031_newgame_seed2/snap/step_254.state`,
SQUIRTLE 3/25 with one POTION) a POTION takes HP 3 -> 23 and one from the bag,
the menus close, and the player walks afterwards. With the flag off the
planner prompts replay byte for byte (`planner_replay_check.py
states/sft/planner_subq_v4 6`: 8078/8078 identical).
