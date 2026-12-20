# Decode v2: input inventory for FireRed and Emerald

Design inventory for the planner's `decode:` line:

```
decode: goal=<free text>; need=<what must be true first, or ->; step=<verb> <object>; from=<who/what said it>
```

Scope: every kind of input the game can present to the agent across the whole of
FireRed and Emerald, mapped to what the harness reads, what it can do, and what
the synthetic worlds (`src/pokellmon/sim/worldgen.py`, `sim/quest.py`) generate.
The headline eval remains FireRed; Emerald columns are included because the
route map and gym sequence differ and the decode eval already includes Emerald
lines (`docs/eval-decode.md:70-76`).

Grounding conventions:
- "Today" claims cite `file:line` in this repo.
- Game-side mechanics/examples are the author's FireRed/Emerald knowledge
  unless marked "verified in repo". Items marked **(unsure)** are not certain and
  should be checked against pret/pokefirered or pret/pokeemerald before use in
  labels.
- Priority is for the early game up to the 8th badge. Bands: **P0** = before
  badge 1 (Pallet -> Viridian -> Pewter/Brock; Emerald: Littleroot -> Rustboro/
  Roxanne, with the parallel structure noted where it differs); **P1** = through
  about badge 4 (Cerulean/Mt Moon/Vermilion/Celadon; Emerald through Wattson/
  Flannery); **P2** = through badge 7 (Lavender/Silph/Saffron/Fuchsia/Safari/
  Cinnabar/Seafoam; Emerald through Mossdeep/Sootopolis); **P3** = 8th badge,
  Victory Road/League, Sevii/post-game; **out** = Emerald Battle Frontier and
  battle facilities (explicitly out of scope, per the task and `docs/plan`).

What exists today for the decode idea: only an eval/probe contract
(`docs/eval-decode.md:25-60`, `spike/decode_prefill_probe.py:34-90`) with a
different slot set (`wants=...; object=...; to=...; where=...; condition=...`).
No `decode:` line is requested or parsed by the shipped planner prompt
(`src/pokellmon/prompts.py:43-50`) or runner. That gap is listed in section 3.

## 1. Input category table

Columns:
- **Decode**: what `goal` / `need` / `step` should say; `from` is the speaker or
  screen the obligation came from.
- **Verbs**: members of the closed step-verb set proposed in section 2.
- **Observe**: can the harness observe it today, with citation.
- **Act**: can the harness act on it today, with citation.
- **Gen**: can synthetic worlds generate it today (`worldgen.py` / `quest.py`).
- **Pri**: priority band as defined above.

| # | Category | Example game text or situation (FR / Emerald) | Decode (goal / need / step / from) | Step verbs | Observe today | Act today | Gen today | Pri |
|---|---|---|---|---|---|---|---|---|
| 1 | NPC request: deliver | FR clerk: "Can I get you to take it to him?" (Oak's Parcel); Emerald Birch's parcel/letter to Dewford/Rustboro | goal=deliver PARCEL to OAK / need=have PARCEL in bag ->; step=go PALLET TOWN or talk OAK / from=clerk (clue) | go, talk, use | Text captured as journal entry/clue when message box is valid: `observation.py:244-254,445-447`; `journal.py:17,53-97`; bag incl. key_items shown: `observation.py:224-227` | `go_to`/`talk_to` (`navigation.py:746,781`), `walk_to_map` (`545`) | Item giver + receiver `takes`: `worldgen.py:995-1055`; `quest.py:92-111` | P0 |
| 2 | NPC request: receive gift item | FR Oak gives Poké Balls/Pokédex; Viridian Mart clerk gives a Potion; Emerald Birch gives Poké Balls | goal=take BALLS from OAK / need=-; step=talk OAK or answer yes / from=OAK | talk, answer, pick | Text + bag (`observation.py:224-227,445-447`) | `talk_to` + `choose` (`tools.py:638-650`), `pick` on intro menus only (`tools.py:570-586`) | `Person.gives=item:<NAME>` with `asks`/`accepted`: `worldgen.py:91-92,1000-1024`; `quest.py:51-111` | P0 |
| 3 | NPC request: receive gift mon / starter | FR Oak's lab starter choice among 3; worldgen required second-mon gift; Emerald Birch's starter (one of 3) | goal=have a second Pokemon / need=party<6; step=talk GIVER or pick BULBASAUR / from=Prof | talk, pick, answer | Party lines `observation.py:205-223`; intro/starter menu options rendered into screen: `runner.py:2003-2009`; text | `pick` intro menus (`tools.py:570-586`); `talk_to`, `choose` | v2 required mon gift: `worldgen.py:969-1017`; `Person.gives=mon:SPECIES:level`: `quest.py:53-55`; full party gift refused in sim `game.py:1759-1761` | P0 |
| 4 | NPC request: fetch (something you must get first) | "I'm waiting for a NUGGET from X" (worldgen template); Emerald "bring me ..." fetch quests | goal=fetch ITEM for WHO / need=have ITEM ->; step=go WHERE or interact ITEM / from=WHO | go, interact, talk | Text/clue; bag includes key/items pockets `observation.py:224-227` | `go_to`, `interact` (`navigation.py:894`), `talk_to` | Fetch/fetch3 gates: `worldgen.py:90,1000-1045`; blockers via `Person.needs_flag`: `quest.py:87-111` | P0-P1 |
| 5 | NPC request: go to a person/place | "go to the Gym", "visit Oak in Pallet Town"; sign hint "Route X - Town Y" | goal=go PERSON/PLACE / need=-; step=go PLACE or talk PERSON / from=speaker/sign | go, talk | Known map names/location `observation.py:229-232,273-286`; local map + exits `observation.py:258`; text clues `244-254`; `world.py:946-985` | `go_to` (`navigation.py:746`), `walk_to_map` (`545`), `walk_to` (`347`), `explore` (`819`) | Clue/sign hints `worldgen.py:1062-1073`; town/route signs `1148-1160` | P0 |
| 6 | NPC request: battle / trainer challenge | FR Route 22 rival, Youngster/Bug Catcher challenges; Emerald trainers on routes | goal=beat TRAINER / need=party not fainted and healed ->; step=talk TRAINER or go TRAINER / from=TRAINER or sign | talk, go, fight | Text/clue; party HP/status `observation.py:205-223`; enemy shown only in battle `233-241` | `talk_to` starts trainer battle (sim); `fight(slot)` in battle `tools.py:118-218`; `switch`, `use_item`, `run` | Optional `battle_gates=True` only (`worldgen.py:867-870,1075-1110`); trainer Person/battle `quest.py:76-85,107-108` | P0-P1 |
| 7 | NPC request: heal | FR/ Emerald Center nurse: "Shall we heal your POKéMON?" | goal=heal party / need=-; step=talk NURSE or heal party / from=nurse | talk, answer, heal | Text/choice `journal.py:17,53-97`; party HP `observation.py:205-223`; choice situation `state.py:497-554` | `talk_to` + `choose("yes")` (`tools.py:638-650`); there is **no** `heal_at_center` tool in `tools.py` (only methods listed at `tools.py:118,243,287,312,390,521,541,570,596,638`) | Nurse with `heals=True`, `asks`, `declined`: `worldgen.py:1113-1125`; `quest.py:69-71` | P0 |
| 8 | Block / gate: NPC blocker | FR/I'm on guard / "Sorry, you can't go to the GYM yet. Come back with ..." (worldgen wording); Viridian old man tutorial; Saffron gate guards (need Tea in Gen3 FR) | goal=get past BLOCKER or satisfy CONDITION / need=CONDITION ->; step=go/talk/fight/use according to clue / from=blocker or sign | talk, go, fight, use | Text/clue; blocker is an NPC point in CHECKLIST `target.py:253-280`; object events read `state.py:342-365`; story flags in state are limited to 5 named + 8 badges `state.py:629-636`; blockers' presence changes via game scripts | `talk_to`, `go_to`; `target_blocked` records a reason only `tools.py:533-539`; a flag-gated NPC only opens through game logic | Removable `blocks` person + `needs_flag` gate: `quest.py:87-111`; gates and keys `worldgen.py:964-1073` (gate waiting text `1049-1054`) | P0-P2 |
| 9 | Block / gate: event-flag blocker | Story flag gates (Team Rocket/Aqua/Magma, Saffron gates after Silph/Tea, rival gates; worldgen "open:gN" flags) | same shape as #8; need=do EVENT before passing; from=blocker/sign | talk, go, fight, use | Same as #8; no arbitrary story-flag observation beyond `state.py:629-636`; text clues only in journal | Same as #8; no way to set worldgen/game flags except by playing the triggering event/talk/battle | Generic flag gates `worldgen.py:964-1073`; `Person.present/act` `quest.py:87-111` | P1-P2 |
| 10 | Block / gate: badge gate | FR Viridian Gym opens with 7 badges (unsure exact count), Indigo Plateau needs 8; Emerald Norman gives 5th badge? (Petalburg Gym after 4 badges, unsure exact); gym doors | goal=earn badge(s) / need=badge count >= N ->; step=go GYM or talk LEADER or fight LEADER / from=sign/guard | go, talk, fight | Badge **count** shown only (`observation.py:228,361`); identities are in state `state.py:636` but not formatted into the prompt; badge labels are not in the system prompt (`prompts.py:43-50`) | Journey can earn badges; `state.py` has no badge-check action; `fight`/`talk_to` only | Only one gym+leader+`BADGE` per world `worldgen.py:1161-1178`; one badge step `quest.py:131-135`; no multi-badge gate or 8-gym ladder | P1-P3 |
| 11 | HM obstacle: Cut tree / Rock Smash rock / Strength boulder | FR "This tree looks like it can be cut!", smashable rock, boulder in Seafoam/Victory Road; Emerald same + Mauville? cut trees | goal=pass OBSTACLE / need=badge + HM in bag + mon knows HM + use prompt ->; step=use HM01 on TREE / go through / interact ROCK / from=sign/observation | use, go, interact | Obstacle tiles not modeled in generated maps; map data has collision only (worldgen docstring `worldgen.py:1-23`); bag shows `tm_hm` and `key_items` pockets `observation.py:225`; badges count only | No field-move/HM tool: `use_field_item` only HP/status items `tools.py:390-399`, `items.py:22-61`; sim worlds have no such obstacles; no `use` verb in prompts | No HM obstacles, field moves, or cut trees; `worldgen.py:1-23` map semantics excludes water/ice/ledges/counters | P1 (Cut/Rock Smash/Flash), P2 (Strength) |
| 12 | HM obstacle: Surf water / Waterfall / Dive | FR Surf across water routes to Seafoam/Cinnabar/Route 19-21, Waterfall in Seafoam? (unsure), Emerald Surf/Waterfall/Dive sea routes, Shoal Cave, Dive spots (underwater) | goal=cross WATER or reach PLACE / need=badge + HM03/HM07/HM08 + a party mon that can use it ->; step=use HM03 or go WATER / from=sign | use, go | Water edges are known as uncrossable "water (can't cross)" `world.py:319-322`; no water maps in worldgen `worldgen.py:1-14`; bag pocket shown `observation.py:225` | No Surf/Waterfall/Dive action; `go_to`/`walk_to` refuse water; sim maps have no water | No water terrain; `worldgen.py:1-14,403-438` (terrain only `#`, `.`, `G`, `D`) | P1-P2 |
| 13 | HM obstacle: Flash dark cave | FR Rock Tunnel, Victory Road; Emerald Granite Cave/other dark caves (unsure which) | goal=light CAVE / need=HM05 + badge ->; step=use HM05 or go CAVE / from=sign | use, go | No darkness flag read (`state.py:567-636` fields only, no darkness); no cave maps generated | No Flash action; no cave/dark maps in sim | No caves/darkness; `worldgen.py:1-23` | P1-P2 |
| 14 | Signs / notes / hints | Town signs, route sign "Route 3 - Pewter City", gym statue "LEADER: NAME", Trainer Tips signs, room shelves/TV | goal=follow HINT or read SIGN / need=-; step=interact S1 or go PLACE / from=sign | interact, go, talk | Sign text is captured in journal/CLUES `observation.py:244-254,445-447`; source `sign` `state.py:580-589`; sign labels in checklist `target.py:298-307` | `go_to`/`talk_to`/`interact` (`navigation.py:746,781,894`); `interact` presses A in front `navigation.py:894-904` | Flavour signs + room signs `worldgen.py:221-245`; town/route/branch signs `1148-1160`; gym statue/sign `1170-1174`; signs are not quest actions `quest.py:204` | P0 |
| 15 | Trainer line of sight | Walking into a trainer's view triggers battle (FR/ Emerald) | goal=beat/avoid TRAINER on PATH / need=party ready ->; step=go PATH or fight TRAINER / from=visible trainer | go, fight, talk | Trainer NPC visible on map only when in view `observation.py:258`, `world.py:285-386`; facing/line-of-sight not in prompt; battle then appears `observation.py:233-241` | Battle tools once triggered `tools.py:118-254`; no sensory/avoidance action; sim does not port sight | Not ported: trainer sight explicitly absent `quest.py:19-21`; `worldgen.py:1075-1100` says trainers battle only when talked to | P0-P2 |
| 16 | Gym trainers / gym gate | "To reach our LEADER, beat me first!" (worldgen and FR gyms); Emerald gym trainers | goal=beat gym trainers / need=healed party ->; step=talk/fight TRAINER / from=trainer | talk, go, fight | Text clue; party; enemy after battle starts `observation.py:205-241` | `talk_to`, `fight`/`switch`/`use_item`/`run` in battle `tools.py:118-366` | Optional `battle_gates=True`: gym trainer + guard `worldgen.py:1102-1110`; flag `beat:gym` `1107` | P0+ |
| 17 | Gym leader / badge | FR Brock (Geodude/Onix), Misty, Lt. Surge ...; Emerald Roxanne, Brawly, ... 8 leaders | goal=earn BADGE from LEADER / need=beat gym trainers, party strong/healed ->; step=talk LEADER or fight LEADER / from=sign statue/guide | talk, fight, heal | Text/sign clue; party; enemy battle `observation.py:205-241`; badge count `observation.py:228,361` | `talk_to` starts leader battle in sim; battle tools; winning sets badge flag in game/worldgen | Leader gives `BADGE`, is final quest step `worldgen.py:1164-1178`; only one per world | P0 |
| 18 | Rival / scripted events and cutscenes | FR Oak intro, rival lab/Route 22/Cerulean, Bill, SS Anne, Rocket hideout scripts; Emerald Brendan/May, Wally, Team Magma/Aqua scenes | goal=advance EVENT or talk NPC / need=-; step=talk NPC / answer yes / pick option / fight RIVAL / from=NPC or screen | talk, answer, pick, go, fight | Dialogue/choice text via journal `journal.py:17,53-97`; intro/naming screens `runner.py:2003-2009`; party/bag; current situation `state.py:497-554`; no cutscene state | `talk_to`, `choose`, `pick` (intro only), `advance` auto in dialogue `runner.py:45`, battle tools | Only generic `Person` scripts/gates; no rival, no multi-page cutscene, no scripted events (`worldgen.py:964-1178`; `quest.py:92-111`) | P0-P3 |
| 19 | Wild encounter | Tall grass on Route 1/2, caves, "Wild PIDGEY appeared!" (FR); Emerald Route 101/102 grass | goal=cross grass / beat or catch WILD / need=party not fainted; balls if catching ->; step=fight WILD or run or catch WILD / from=grass/battle screen | fight, switch, use, run, catch, go | Grass `G` on local map `world.py:953-956`; `in_battle` and enemy species/level/HP%/status `observation.py:233-241`; own party `205-223` | `fight`, `switch`, `use_item` (HP items), `run` `tools.py:118-366`; battle engine supports wild battles `sim/battle.py:1185-1201` (no ball) | Land species and grass encounters: `worldgen.py:51-66,867+`; sim wild encounter `game.py:680-695` | P0 |
| 20 | CATCHING: empty/weak party, type coverage, catch quests | Low level/one mon vs Brock: catch Mankey (Route 22) or Caterpie->Butterfree; Pidgey/Rattata early; Emerald Zigzagoon/Taillow/Poochyena; "you have no Pokemon" / ball in bag | goal=get/catch SPECIES (or add a second body) / need=POKé BALL in bag and wild mon weakened ->; step=catch WILD or go GRASS or buy POKé BALL / from=self/party/bag/NPC | catch, go, fight, use, buy | Enemy species/level/HP% and optional status `observation.py:233-241`; party species/level/HP/moves `observation.py:205-223`; bag includes poke_balls `observation.py:224-227` | **No catch action.** `use_item` in battle accepts only `state["bag"]["items"]` `tools.py:323-324`, while balls live in `poke_balls` `game.py:321-331`; battle choices are battle-damage moves, HP items, switch, run `sim/battle.py:1185-1201`; no catch rate or ball throw in `sim/` (grep: only `BALLS` pocket classification `game.py:321-322`, doc mentions "7 caught" `game.py:692`, `progress.py:23-24`) | Catch is absent from quest grammar/actions (`quest.py:1-22,200-238`; `docs/catching-labels-design.md:49-51`); balls only as a gift item `worldgen.py:91-92`; no shops/money `game.py:827`; catching tutorial and full-party catch/PC unresolved (`docs/catching-labels-design.md:150-153,431-432`) | P0 |
| 21 | Catching: Safari Zone, legendaries, special catches | FR Safari Zone (bait/rock/Safari Balls/step limit), Snorlax (Poké Flute), Articuno/Zapdos/Moltres, Mewtwo; Emerald Safari Zone, Rayquaza/Groudon/Kyogre | goal=catch SPECIES / need=Safari Ball/conditions/Flute ->; step=catch SPECIES or use POKé FLUTE or go SAFARI / from=NPC/sign | catch, use, go | No Safari state/step counter/flute state in `state.py:567-636`; bag shown `observation.py:224-227`; no special encounter state | Same catching gap as #20; no bait/rock/flute action; no key-item use | None of Safari/legendaries/flutes generated; only ordinary land/wild tables `worldgen.py:51-66`; no key items in `GIFT_ITEMS` `91-92` | P2-P3 |
| 22 | Fishing rods | Old Rod/Good Rod/Super Rod listing Magikarp, etc. (FR); Emerald Feebas tile fishing | goal=fish [SPECIES] / need=ROD in bag and facing WATER ->; step=use ROD or go WATER / from=NPC | use, go, catch | Rod would be bag item if in bag `observation.py:224-227`; water edge known only as uncrossable `world.py:319-322`; no fishing state read | No fishing action; no rod use; `use_field_item` only HP/status `tools.py:390-399` | No water, no fishing rods in `GIFT_ITEMS` `worldgen.py:91-92` | P2-P3 |
| 23 | Party state: low HP, fainted, status | "Your POKéMON are hurt!"; poison/burn/paralysis/sleep on walking; fainted mon at 0 HP | goal=heal party or MON / need=POTION or Center ->; step=heal or use POTION on MON or go CENTER / from=self/screen | heal, use, go | Party lines species/nickname/level/HP/maxHP/moves/PP `observation.py:205-223`; status tokens only with `RunConfig.show_status` `observation.py:64-75,214-222`, `prompts.py:168-171`; fainted shown by HP 0 | `use_field_item` HP/status items `tools.py:390-517`, `items.py:22-61` (no Revive); `talk_to`+`choose` at nurse; `use_item` in battle | POTION/ANTIDOTE/PARLYZ HEAL/AWAKENING among `GIFT_ITEMS` `worldgen.py:91-92`; nurse heal `1113-1125`; sim field item effect `game.py:1796-1816`; field poison/whiteout `game.py:1392-1435` | P0 |
| 24 | Healing: Pokemon Center full heal | Nurse heals all HP/status (FR/ Emerald), free | goal=heal party / need=-; step=go CENTER or talk NURSE or heal / from=self/nurse | go, talk, answer, heal | Location/name `observation.py:229-232`; party HP `205-223`; nurse text/clue `244-254` | `go_to`/`talk_to` + `choose("yes")`; no dedicated heal tool | Nurse in every town after the first (and 75% in first town): `worldgen.py:1113-1125`; heal script `game.py:613-625,1735-1737` | P0 |
| 25 | Healing: potions and status items | "Use POTION?" / bag item use on a party member | goal=restore HP/status of MON / need=item in bag ->; step=use POTION on MON / from=self | use | Bag/items shown `observation.py:224-227`; party HP/status `205-223` | Planner field item line with `RunConfig.field_items` `prompts.py:223-227`, `runner.py:1262-1312`; `Tools.use_field_item` `tools.py:390-517`; battle `use_item` `tools.py:312-366` | HP/status items in `items.py`; gifts in `worldgen.py:91-92`; sim item use `sim/battle.py:1337-1353`, `sim/game.py:1796-1816` | P0 |
| 26 | Party state: PP depletion | "No PP left for this move!"; Struggle at 0 PP; Ether/Elixir/PP Up item use | goal=restore PP or heal / need=Ether/Elixir/Leppa or Center ->; step=go CENTER or use ETHER / from=self | go, heal, use | Move names and PP `move['pp']/max_pp` shown in party lines `observation.py:206-223`; sim PP Ups modeled `state.py:233-241` | Center heal via talk+choose; `fight` refuses 0 PP and uses Struggle only when all 0 `tools.py:126-138,220-241`; no PP-item support `items.py:22-61` | No Ether/Elixir/PP Up in `GIFT_ITEMS` `worldgen.py:91-92`; no PP item sim support | P1-P2 |
| 27 | Shops and money | Viridian Mart sells Poké Balls, Potions, Antidotes, Paralyze Heals; Celadon Dept Store; Emerald Marts | goal=buy ITEM / need=money >= price ->; step=go MART or talk CLERK or buy POKé BALL / from=clerk/sign | go, talk, buy, answer, pick | **Money is not read**: `read_state()` returns no money field `state.py:567-636`; bag shown `observation.py:224-227`; shop menu text is not journaled (only message-box situations `journal.py:17`; menus rejected `journal.py:64-74`) | No buy tool; in situation `menu` the only offered tool is `close_menu` `prompts.py:159,160`; `close_menu` presses B only `tools.py:541-568`; sim refuses other START options and bag GIVE/TOSS `sim/field_menu.py:1-24` | No shops/money in generated worlds (`game.py:827`; `docs/catching-labels-design.md:128-135`) | P0 (balls/potions in real game) |
| 28 | Items on the ground (visible item balls) | Poké Ball item pickups on routes/caves (FR/ Emerald) | goal=pick up ITEM / need=reach tile and face it ->; step=interact TILE or go TILE / from=map view | interact, go | No item-ball point kind: `WorldMemory.points` kinds are region/exit/edge/door/npc/sign `world.py:285-386`; local map render only `. # G W I D N S * ?` `world.py:946-985`; no item object in state | `interact` presses A in front if game has an object `navigation.py:894-904`; worlds have no item balls to pick up | Not generated: worldgen maps contain terrain, doors, people, signs only `worldgen.py:1-23,1214+`; no field items; `GIFT_ITEMS` arrive only via NPC gifts `worldgen.py:91-92` | P1 |
| 29 | Hidden items (Itemfinder) | Hidden items found with Itemfinder/dowsing (FR routes; Emerald) | goal=find hidden ITEM / need=ITEMFINDER in bag ->; step=use ITEMFINDER or interact TILE / from=tool/self | use, interact | No hidden-item or dowsing state in `state.py:567-636` | No Itemfinder/key-item use tool (`use_field_item` HP/status only `tools.py:390-399`) | Not generated | P2-P3 |
| 30 | Key items and field use | Bicycle, Silph Scope (Lavender Tower), Poké Flute (Snorlax), SS Anne Ticket, Tea, Card/Silph Key, Lift Key, Secret Key, fossils (Helix/Dome/Old Amber), Tri Pass/Rainbow Pass; Emerald Devon Goods, Letter, Scanner, Go-Goggles, Mach/Acro Bike | goal=use KEY ITEM or deliver KEY ITEM / need=have ITEM in bag ->; step=use BICYCLE or use SILPH SCOPE or talk PERSON / from=NPC/bag | use, talk, go, interact | Key items are in `bag["key_items"]` and shown `observation.py:224-227`; read_bag returns all pockets `state.py:387-401`; pocket classification includes key items `game.py:319-331`, `sim/field_menu.py:37`; item display names come from `data.ITEMS` | No key-item use: `Tools.use_field_item` refuses anything not in HP/status items `tools.py:390-399,418-420`, `items.py:60-61`; `use_item` only battle and only `bag["items"]` `tools.py:312-326`; no bike/scope/flute/rod action in navigation or tools | Key items not generated: `GIFT_ITEMS` `worldgen.py:91-92` are consumables, `FETCH_ITEMS` `90` are valuables; sim pockets know only `OAK'S PARCEL, TOWN MAP, BICYCLE, OLD AMBER, POKéDEX, TEA` `game.py:319-320` but no mechanic uses them | P1-P3 |
| 31 | PC storage (Pokémon and items) | Center PC: deposit/withdraw mons/items, boxes | goal=store/withdraw MON / need=PC menu open ->; step=store MON or withdraw MON / from=self | store, withdraw | No PC/box state read in `state.py:567-636`; PC callback is classified only as `menu` `state.py:539-540,133-135` | No PC menu tool: `menu` offers `close_menu` only `prompts.py:159`; sim refuses GIVE/TOSS `sim/field_menu.py:22-23`; full-party mon gift refuses PC box `game.py:1759-1763` | No PC, no boxes; party cap enforced `game.py:1759-1761`; worldgen has no PC objects | P1-P2 |
| 32 | Trades | In-game NPC trades (e.g., Jynx for Poliwhirl, Farfetch'd for Spearow in FR; Emerald trades) | goal=trade MY MON for THEIR MON / need=offer mon in party ->; step=talk TRADER or answer yes or pick MON / from=trader | talk, answer, pick | Dialogue/choice text and party shown `observation.py:205-254` | `talk_to`, `choose`, `pick` intro-only; no trade script in sim; `pick` is only legal on intro menu options `tools.py:570-586` | Not generated; no trade NPC or script in worldgen | P2-P3 |
| 33 | Move learning / forgetting / TM-HM teaching | "MON wants to learn MOVE. Learnt it?" / "Forget a move?"; using a TM/HM from bag outside battle; move deleter/reminder | goal=learn MOVE (possibly forget OLD) / need=free slot or forget choice + TM in bag ->; step=answer yes and pick MOVE or use TM on MON / from=battle text or bag | answer, pick, use | Moves and PP shown `observation.py:205-223`; bag tm_hm pocket shown `observation.py:225`; move types only with `show_move_types` `observation.py:209-211` | No move screen tool; sim **refuses** fifth-move learning `game.py:2049-2055`; `choose` yes/no can answer box if real game classifies it as `choice` (`state.py:497-554`); forgetting a specific move needs a list menu tool that does not exist beyond intro `pick` | No TM/HM in gifts `worldgen.py:91-92`; worldgen restricts species so no level-up fifth move/evolution `worldgen.py:76-85`; no TM compatibility data surfaced to prompt | P1-P2 |
| 34 | Evolution | Level-up evolution, stone evolution (Moon Stone etc.), trade evolution; FR/ Emerald | goal=evolve MON / need=level or STONE ->; step=use STONE on MON or fight to level / from=self | use, fight | Party level/HP shown but not exp `observation.py:205-223`; no evolution-ready state | Sim raises and **refuses** evolution after a won battle `game.py:2330-2352`; no stone item support `items.py:22-61`; no evolution tool | `EVOLVED` set and `species_allowed` prevent generated mon evolving during worlds `worldgen.py:76-85`; no stone gifts `91-92` | P2-P3 |
| 35 | Puzzles: gym puzzles, spin tiles, Strength boulders, teleporters, ice, currents | FR Team Rocket spin tiles, Pokémon Mansion switches, Silph warps, Seafoam Strength boulders, Victory Road; Emerald gym puzzles (e.g., Fortree/Mossdeep/Sootopolis), currents, cracked floors, mud, ice | goal=solve PUZZLE or cross AREA / need=HM/switch sequence/correct direction ->; step=go TILE or interact SWITCH or use HM on OBJECT / from=sign/observation | go, interact, use, answer | Map collision/terrain grid available for generated/known maps `world.py:285-386,946-985`; no switch/puzzle state or variable read (`state.py:567-636` reads only specific vars/flags); `read_var` exists `state.py:382-385` but isn't exposed in state | `go_to`/`walk_to`/`interact`/`face`; no push-boulder, spin-tile, teleporter, current or switch-sequence tool; sim maps contain no such tiles `worldgen.py:1-23` | Not generated: docstring lists no water/ice/ledges/counters/stairs `worldgen.py:1-23`; layout is simple passable grids/sites | P2-P3 |
| 36 | Menus, yes/no choices, naming | Intro menu (NEW GAME/CONTINUE/OPTION), player/rival/mon naming, starter confirmation, nickname prompt, item use prompts, shop quantity menus | goal=answer PROMPT or name X or choose OPTION / need=-; step=answer yes/no or pick OPTION or name TEXT / from=screen | answer, pick, name | Situation labels incl. `choice`, `intro_menu`, `naming`, `menu`, `party_menu`, `bag_menu` `state.py:497-554`; intro options rendered `runner.py:2003-2007`; naming keyboard info `runner.py:2008-2009`; yes/no choice text journaled? `journal.py:17` treats choice as message box | `pick` only for intro menus `tools.py:570-586`; `choose` yes/no `tools.py:638-650`; `type_name` keyboard `tools.py:596-636`; `advance` text `tools.py:521-531`; `close_menu` B `tools.py:541-568`; generic list menus (mart, PC, move list, starter submenu) have no tool | Generated people use `asks` yes/no plus `accepted`/`declined` `quest.py:67-71,102-106`, `worldgen.py:1008-1021`; intro handled by sim pre-game; no shop/PC menus | P0 |
| 37 | Blackout / whiteout | All party fainted or field poison wipes party: "PLAYER whited out!" -> respawn at last Center/home, lose money; FR/ Emerald | goal=recover after whiteout / need=-; step=go CENTER or heal or talk NURSE / from=screen message | go, talk, heal, answer | Text as dialogue/journal `journal.py:17`; `whiteout` is a planner trigger `prompts.py:164-166`, `triggers.py:142-159`; post-whiteout map/position observed `observation.py:229-232`; money loss not observable (no money read `state.py:567-636`) | `advance` through text `tools.py:521-531`; `talk_to`+`choose`; `go_to`; game handles respawn and heal in sim `game.py:1392-1411,1566-1575` | Sim whiteout implemented `sim/game.py:147-171,1392-1411,1566-1575`; generated trainer/leader losses can whiteout; `play_world` ends on whiteout `sim/runner.py:654-710` | P0 |
| 38 | Time/day events | Emerald: clock set, time-of-day, berries (plant/water/harvest), Shoal Cave tides, daily events (lottery, Mirage Island, TV, berry master); FireRed has essentially no clock/day-night (unsure re: any Sevii time event) | goal=do TIME EVENT / need=clock time/day ->; step=go PLACE later or use BERRY / from=NPC/sign | go, use, talk | No clock/time/day state in `state.py:567-636`; berries pocket exists in bag read/format `state.py:387-401`, `observation.py:225` | No wait/time-passing tool (`advance`/menus only); no berry planting/watering tool; sim has no clock | No time/day/berries except bag pocket names `sim/field_menu.py:37`; no clock | P2-P3 (Emerald only) |
| 39 | Weather / terrain effects | Emerald Route 113 ash, Route 111 sandstorm/desert, Shoal Cave tides; FR/Hoenn battle weather (rain/sun/sandstorm/hail); ledges, one-way slides, ice, mud, currents | goal=cross/use TERRAIN or prepare for WEATHER / need=party able (and HM/Go-Goggles) ->; step=go PLACE or fight TRAINER / from=screen | go, fight, use, switch | No weather field or terrain-effect flag in `state.py:567-636`; battle weather only in battle text via journal `journal.py:17`; generated maps only `# . G D` `worldgen.py:1-14`; real collision grid for early maps only `docs/situation-spec.md:65-72` | `go_to`/`walk_to`/`explore` move on collision grid; no weather/go-goggles control; battle `fight`/`switch` | Not generated beyond simple terrain; no ledges/water/ice/weather `worldgen.py:1-23` | P2-P3 |
| 40 | Story flags / team events | FR Team Rocket (Mt Moon, Cerulean, Rocket Hideout, Silph Co, Silph president/Giovanni); Emerald Team Magma/Aqua (Mt Chimney, Seafloor Cavern, etc.), legendary encounters | goal=advance STORY or stop TEAM / need=prerequisite events ->; step=go PLACE or talk ADMIN or fight ADMIN or use KEY ITEM / from=NPC/sign | go, talk, fight, use | Only 5 named flags + 8 badge booleans in state `state.py:629-636`; general story flags not read/exposed; clues in journal `observation.py:244-254`; `old_man_var` read `state.py:598` (not shown) | `go_to`/`talk_to`/`fight`/`choose`/`interact`; no scripted story-event tool; worldgen gates only via generic people | Only generic flag gates and one badge chain (`worldgen.py:964-1178`; `quest.py:1-22,87-111`); no team/rival/legendary events | P1-P3 |
| 41 | Multi / double battles | Emerald double battles (Tate & Liza, team-up with Steven, Magma/Aqua admins); FR mostly single (unsure any double encounter) | goal=win DOUBLE BATTLE / need=two able party mons ->; step=fight TRAINER / switch MON / from=screen | fight, switch, use, run, catch | Battle observation describes single player active and single enemy `observation.py:199-203,233-241`; enemy line is one `Enemy:` field | Battle menu tools address one active mon and one enemy `tools.py:118-366`; no second active/target parameter; sim battle single (`sim/battle.py:1185-1201` choices index one active and one enemy) | No double battles generated; only 1v1 wild/trainer/leader `worldgen.py:1075-1178` | P2-P3 (Emerald) |
| 42 | Battle turn: fight / switch / use item / run / forced switch / faint | Every battle: FIGHT/BAG/POKéMON/RUN menus, "Use next POKéMON?", forced switch after faint, enemy switch, trainer item use, statuses/stat stages | goal=win BATTLE / need=usable move or non-fainted mon ->; step=fight MOVE / switch MON / use POTION / run / from=battle screen | fight, switch, use, run, catch | `battle`, `battle_menu`, `battle_moves`, `party_menu`, `bag_menu` labels `state.py:497-554`; own party moves/PP/HP/status `observation.py:205-223`; enemy name/level/HP%/status `233-241`; forced switch handled by `switch` | `fight`, `switch`, `use_item`, `run`, `advance` `tools.py:118-366,521-531`; `use_item` battle only, HP items only `tools.py:314-324`,`sim/battle.py:1337-1353`; Struggle path `tools.py:220-241` | Full wild + trainer battle sim `sim/battle.py`; wild/trainer/leader parties `worldgen.py:1339-1365`; trainer items refused `sim/battle.py:2558-2561` | P0 |
| 43 | Out-of-battle special abilities / lead effects | Pickup finding items, Illuminate/Stench encounter rate, Synchronize natures, White/Black Flute, Cleanse Tag, Repel | goal=use ability/item for OUT-OF-BATTLE EFFECT / need=party lead or ITEM ->; step=use REPEL or pick LEAD / from=self | use, pick, switch | Party species/level/moves shown `observation.py:205-223`; abilities not read/shown in prompt `observation.py:205-223`; `Repel` in bag shows `observation.py:224-227` | Sim models Stench/Illuminate encounter modifier `sim/game.py:1428-1445` and refuses REPEL steps `sim/game.py:1476-1479`; no ability/key-item field action in tools | Worldgen picks species allowed up to level cap and no Pickup `worldgen.py:69-85`; `REPEL` is a possible gift `worldgen.py:91-92` but using it is refused | P2-P3 |
| 44 | Emerald-specific out of scope: Battle Frontier / battle facilities | Battle Tower, Dome, Pike, Pyramid, Factory, Arena, Battle Tent, Emerald Battle Frontier moves/items | decode goal=out of scope; no label required (mark P_out) | - | Not modeled | Not modeled | Not generated | out |
| 45 | Emerald-specific early route systems | PokéNav/Match Call, DexNav? (no: that's ORAS), contests, secret bases, Feebas tile trend, Mirage Island, Regi braille puzzles, Sky Pillar bike puzzle, underwater Dive | decode goal=go PLACE / use HM or KEY ITEM / talk NPC; most are later-game | go, talk, use, interact, pick | Not modeled (Emerald not supported; see section 3) | Not modeled | Not generated | P2-P3 / out |

Notes on rows:
- "Gen" for `worldgen.py` means a world generator capability, not necessarily a
  quest grammar action: `worldgen.py` people are `Person` records `quest.py:51-85`
  and only people/warps/connections feed `Quest.actions` `quest.py:200-238`
  (signs are explicitly left out `quest.py:204`).
- Priority for "to the 8th gym": the highest-leverage decode inputs before badge
  1 are #1, #3, #5, #7, #8, #14, #17, #19, #20, #23, #24, #25, #27, #33, #36,
  #37, #42. Several of those currently have no generation or action path (see
  section 3), so the early-game decode can teach the behavior but the harness
  cannot yet execute all of it.

## 2. Proposed closed step verb set

One verb grammar, 15 verbs. Arguments are **objects** the harness already
displays (CHECKLIST labels, place names, bag item names, party mon
name/species, menu option words, person/speaker names, directions) or, for the
NEW verbs, the new structured state in section 3. A reply with any verb outside
this set is a parse error and goes to the existing repair path.

| Verb | Primitive meaning | Maps to today (file:line) | Status | Categories covered |
|---|---|---|---|---|
| `go` | Walk to a point, place, exit/edge, door, or direction | `go_to` / `walk_to` / `walk_to_map` / `explore` `navigation.py:347,545,746,819`; planner-facing spec `prompts.py:57-87` | exists | 1,4,5,6,8-14,16-24,27,28,30,35,37-40,45 |
| `talk` | Walk to a person and press A / start their dialogue | `talk_to` `navigation.py:781`; `interact` if facing `navigation.py:894` | exists | 1-4,6-8,14,16-18,24,27,30,32,36,38,40,45 |
| `interact` | Press A on the tile in front: read a sign, face an object (item ball, switch, PC if new object tool) | `interact` `navigation.py:894-904`; sign target via `go_to`/`talk_to` `navigation.py:746,781` | exists for signs/people; NEW object semantics for item balls/switches | 4,11,14,28,29,35,40,45 |
| `use` | Use a bag item/key item/TM/HM on a target or object: potion, stone, Revive, Repel, Bicycle, rod, Silph Scope, Poké Flute, Ticket, HM on tree/rock/water, TM on mon | Battle: `use_item` `tools.py:312-366` (HP items only `323-324`, battle menu only `314-315`); field: `Tools.use_field_item` `tools.py:390-517` via planner `field_items` line `prompts.py:223-227`, `runner.py:1262-1312` (HP/status only `items.py:22-61`) | partially exists; NEW for key items, TMs/HMs, Revive, stones, Repel, rods, field targets | 1,8,11-13,20-22,25,26,29-34,38,39,43,45 |
| `heal` | Restore the party/mon: Center nurse or heal item | `talk_to`+`choose("yes")` at nurse `tools.py:638-650`, `worldgen.py:1118-1124`; `use_field_item` for items `tools.py:390-517`; no single `heal_at_center` tool exists (contra `docs/situation-spec.md:91`) | composite of existing tools; NEW dedicated tool would simplify | 7,23-25,37 |
| `fight` | Begin/continue a trainer or wild battle; in battle use move slot (executor-level) | `talk_to` starts trainer battle (sim); `fight(slot)` `tools.py:118-218`; `fight("struggle")` `tools.py:127-138,220-241`; wild battle begins on `walk_to`/`go_to` interrupt | exists | 6,15-17,19,34,39,40,42 |
| `catch` | Throw a ball at the current wild mon | **No tool, no battle action, no sim mechanic** (see 3.1; `sim/battle.py:1185-1201`) | NEW | 20,21,22 |
| `switch` | Change active mon (battle) or forced send-out | `switch(slot)` `tools.py:287-310` | exists (battle only; no field reorder) | 42 (and 19 for forced switch) |
| `run` | Attempt to flee a wild battle | `run()` `tools.py:243-254` (refuses trainer battle via `BATTLE_TYPE_TRAINER` `tools.py:247-248`) | exists | 19,42 |
| `answer` | Answer a yes/no box | `choose("yes"\|"no")` `tools.py:638-650` | exists (choice situation only) | 2,3,7,18,24,27,32,33,36,37 |
| `pick` | Choose one option from a list menu (starter, mart quantity, move to forget, PC mon, nickname template) | `pick(option)` `tools.py:570-586` is legal only on `intro_menu` options (`intro_menu` at `state.py:466-474`) | exists for intro menus; NEW for mart/PC/move-list/submenus | 3,18,20(shop),27,32,33,36,43,45 |
| `name` | Enter text on the naming keyboard | `type_name(name)` `tools.py:596-636` | exists | 36 |
| `buy` | Buy an item from a mart clerk (with quantity) | No tool; `menu` situation has only `close_menu` `prompts.py:159`, `tools.py:541-568`; no mart in sim/worldgen | NEW | 27 |
| `store` | Deposit a party mon or item into PC storage | No tool; PC callback classified as generic `menu` `state.py:539-540`; sim refuses GIVE/TOSS `sim/field_menu.py:22-23` | NEW | 31 |
| `withdraw` | Take a party mon or item out of PC storage | Same as `store`: no tool, no PC state/read in worldgen/sim | NEW | 31 |

Not step verbs (kept out of the closed set):
- `advance`, `close_menu`, `face`, `explore`, `walk_to`, `walk_to_map` are
  executor/control moves; `advance` auto-runs in dialogue and battle
  (`runner.py:45,865-900`) and `close_menu` is the only choice in the `menu`
  tool set (`prompts.py:159`).
- `target_blocked` / `step_blocked` are refusal reporting, not world actions
  (`tools.py:533-539`).
- `trade`, `fish`, `surf`, `cut`, `strength`, `flash`, `rock_smash`,
  `waterfall`, `dive` are intentionally **not** separate verbs: they are
  `talk`/`answer`/`pick` (trades), `use <ROD>` (fishing), or
  `use HMxx on <object>` (field moves) in the closed set. This keeps the verb
  count minimal; the object vocabulary carries the specificity.

Verb parsing rule: `step=<verb> <object>` where `<verb>` must be one of the 15;
`<object>` is free text matching displayed labels/names, not a checked label id
(the planner may be in a battle or after a warp, so the runner validates at
execution time as it does now for `set_target`; see `target.py` / `prompts.py:45-48`).

## 3. Gaps

Sizes: **S** small = a read/format change in `state.py`/`observation.py`;
**M** medium = a new tool/field-menu path or a worldgen/quest feature;
**L** large = a new simulation subsystem, new engine maps, or an entire region.

### 3.0 Decode contract itself (M)
- No planner prompt asks for `decode:` and no parser reads it
  (`prompts.py:43-50`; output/planner parse in `output.py` only handles
  `set_target`/`set_objective`/`note`/`use_item`, see `runner.py:1275-1312,1482-1495`).
- The only existing contract is eval v1 with a different slot set
  (`docs/eval-decode.md:25-60`), and the prefill probe writes a hard-coded
  `wants=...` line (`spike/decode_prefill_probe.py:34-90`). Needs: v2 slot
  schema, closed verb validator, parse-error repair path, label pipeline for
  "decode of the full planner prompt (standing obligation)" and a v2 eval set
  (template/reworded/FireRed/Emerald) with held-out hashes.

### 3.1 Catching (L) — called out separately
What is missing today:
1. **No catch action in the tool layer.** `tools.py` has no ball/throw method;
   `use_item` in battle searches only `state["bag"]["items"]` (`tools.py:323-324`)
   and balls are classified into `poke_balls` (`game.py:321-331`), so even a
   bag-menu path cannot reach them.
2. **No battle support for balls.** `Battle._action_choices` emits only move
   slots, HP items, switch and run (`sim/battle.py:1185-1201`); `_use_item`
   handles only HP items (`sim/battle.py:1337-1353`); trainer battles refuse
   items entirely (`sim/battle.py:2558-2561`). Grep of `sim/` finds no
   `catch_rate`, `catchRate`, ball throw, shake check, or caught outcome
   handler; `BALLS` appears only as pocket names (`game.py:321-322`), "7
   caught" appears only in a docstring (`game.py:692`), and
   `OUTCOME_CODES` has only won/lost/ran (`game.py:236`). `progress.py:23-24`
   maps code 7 to "caught" but nothing generates code 7.
3. **No caught mon to the party.** `SimGame._give_mon` appends gift mons and
   refuses a full party because the PC is not ported (`game.py:1755-1766`);
   there is no "caught mon = enemy mon with HP/status kept" path even though
   the design doc specifies it (`docs/catching-labels-design.md:110-123`).
4. **No catch in synthetic worlds.** `quest.py` has no catch/gift-catch flag
   (`quest.py:1-22,200-238`; `docs/catching-labels-design.md:49-51`); worldgen
   has POKé BALL only as a possible gift item (`worldgen.py:91-92`) and no
   money/shops (`game.py:827`; `docs/catching-labels-design.md:128-135`); the
   Viridian catching tutorial is a scripted event that training worlds do not
   contain (`docs/catching-labels-design.md:150-153`). Catch rate is a species
   property the game never shows (`docs/catching-labels-design.md:182-186`).
5. **Observation exists but is thin.** Species/level/HP%/status of the wild mon
   and party HP/moves are shown (`observation.py:205-241`), and ball counts are
   shown as bag lines (`observation.py:224-227`), so a decode can be written
   today; only `catch` execution is absent. `RunConfig.show_status` gates
   status display (`observation.py:64-75`).

### 3.2 Small gaps (read/format only, S)
- **Money** is not read at all: `read_state` returns no money field
  (`state.py:567-636`), although the sim tracks `game.money` (`sim/game.py:827`)
  and pret save block 1/2 locations could be added like the bag.
- **Badge identity** is stored (`state.py:636`) but observation shows only a
  count (`observation.py:228,361`); badge gates in the decode need which
  badges.
- **Story flags/vars** are only the five booleans in `state.py:629-636` (plus
  `old_man_var` at `state.py:598`); `read_var` exists (`state.py:382-385`) but
  is not exposed in state. Needed for badge/event gates and #8-#10.
- **Menus text** is deliberately not journaled (`journal.py:17,64-74`); shop
  prices, PC lists, move lists and item prompts are invisible to the planner
  unless the screen fields are added to observation (only intro menu options
  and naming keyboard are rendered now, `runner.py:2003-2009`).
- **Time/day/clock**, **PC boxes**, **held items/abilities**, **weather**,
  **trainer facing/line-of-sight**, **Safari step counter**, **exp bar** are
  not read/exposed (`state.py:567-636`).
- **Party types** and **TM compatibility/learnsets** are not shown directly in
  the prompt; move types are only behind `show_move_types`
  (`observation.py:209-211`) and party lines show moves/PP (`205-223`).

### 3.3 Medium gaps (tools / menu paths / world generation, M)
- **Field menu is minimal**: only HP/status item use is ported; START
  options other than BAG and bag GIVE/TOSS are refused
  (`sim/field_menu.py:1-24,37-40`; `sim/game.py:1786-1794`). No mart buy/sell,
  no PC deposit/withdraw, no key-item use, no TM/HM use, no rod/bike/Flute/
  Scope, no Repel steps (`sim/game.py:1479` refuses Repel).
- **No buy/shop UI or money flow**; `menu` only offers `close_menu`
  (`prompts.py:159`). Worldgen has no mart site or money (`worldgen.py:364-386`
  site kinds are house/home/center/gym; `game.py:827`).
- **No item balls / hidden items / field items** generated or labeled; point
  kinds are only region/exit/edge/door/npc/sign (`world.py:285-386`), and
  worldgen maps have no item objects (`worldgen.py:1-23,1214+`).
- **Worldgen quest grammar is narrow**: it generates only deliver/fetch/gift/
  explore/gate/heal/battle-gate/distractor flags (`quest.py:1-22,200-238`),
  signs are not quest actions (`quest.py:204`), battle gates are off by
  default (`worldgen.py:867-870,1075`), only one gym/leader/badge exists
  (`worldgen.py:1161-1178`), and there are no catch/buy/use-key-item/TM/
  evolution/trade/PC/team-event quest steps.
- **No generic list-menu tool**: `pick` is legal only on intro menus
  (`tools.py:570-586`); marts, move-forget lists, PC lists and submenus need a
  general `pick`/`answer` menu path.
- **Battle prompts for fifth moves/evolution are refused** in sim
  (`game.py:2049-2055,2330-2352`); no held-item/ability/weather effects in
  observation.
- **`heal_at_center`** is named in the situation spec (`docs/situation-spec.md:91`)
  but absent from `tools.py`; healing is a multi-call talk+choose.

### 3.4 Large gaps (new subsystems / late game / Emerald, L)
- **Emerald is not supported by the harness**: RAM addresses, flags, map names
  and save layout are FireRed-specific (`state.py:19-80,113-150`;
  `sim/game.py` comments cite pret pokefirered), the worldgen species list
  excludes Emerald-only species (`data.py:2656-2657`), and no Emerald map
  data, RAM map, or quests exist. Emerald columns in section 1 are design
  targets only; the vocabulary masks include Hoenn names (`mask.py:48`,
  `worldgen.py:123-139`) but that is text masking, not game support.
- **HM field moves and real-map traversal**: Cut, Strength, Surf, Rock Smash,
  Flash, Waterfall, Dive, fishing, water/ice/currents/ledges/doors with
  direction, caves and darkness do not exist in generated worlds
  (`worldgen.py:1-23`) and have no tool implementation; live navigation uses
  generated early-map collision/warps (`docs/situation-spec.md:65-72,100-106`).
- **Real FireRed scripted events, rival/team cutscenes, 8 gyms/badges, badge
  gates, multi-map routes and Safari Zone** are not generated or modeled
  (`worldgen.py:867-1178`; `docs/situation-spec.md:100-110` lists G5 wild
  battles/prompts and G3 full-map coverage as open).
- **PC storage, trades, evolution, multi/double battles, Battle Frontier**
  are not modeled (Battle Frontier explicitly out of scope for this design;
  `game.py:2330-2352` refuses evolution; `sim/battle.py` is single-battle).
- **Trainer line-of-sight** is explicitly not ported (`quest.py:19-21`), so
  walking into a trainer's view cannot be decoded as an event the harness can
  reproduce in synthetic worlds.

## 4. Text-alone vs needs structured state

Structured state already in the planner/executor prompt (today):
- Party lines: nickname/species, level, HP/max HP, moves with PP, optional
  status/move types (`observation.py:205-223`); status key only when
  `show_status` (`observation.py:64-75`, `prompts.py:168-171`).
- Bag lines across `items, key_items, poke_balls, tm_hm, berries`
  (`observation.py:224-227`; `state.py:387-401`).
- Badge **count** (`observation.py:228,361`), location name/coordinates/known
  maps (`229-232,273-286`), local map + exits (`258`), CHECKLIST points
  including signs/doors/NPCs/exits/regions (`target.py:253-336`,
  `world.py:285-386`), text read/clues (`observation.py:244-254,445-447`),
  battle enemy species/level/HP%/status (`233-241`).

### 4.1 Decodable from text alone (dialogue/sign/journal lines)
These can be decoded from the quoted game words plus the already-visible
party/bag/badges; the decode should still consult the structured state to fill
`need`:
- Deliver / fetch / receive-gift / go-to requests (#1, #2, #4, #5): the
  speaker's words name object/person/place; bag tells whether the object is
  held (`observation.py:224-227`). The decode eval v1 measured 90-97.5% on
  real FireRed/Emerald lines for teachers (`docs/eval-decode.md:133-141`).
- Battle request / trainer challenge (#6), gym-trainer gate (#16), gym leader
  goal (#17): text names the person/team/badge.
- NPC blocker and event-flag blocker (#8, #9): text says "can't pass yet / come
  back with ..."; `need` extraction is text-only, but verifying the condition
  may need flags/badges (#3.2).
- Heal request and whiteout recovery (#7, #37): words say heal / whited out;
  structured party HP tells whether healing is still needed.
- Signs/notes/hints (#14), menu prompts and yes/no questions (#36), trade
  offers (#32), move-learning/evolution messages (#33, #34) — the *wording* is
  text-only; whether the prompt is a list/menu (and which options) needs
  structured menu state (#3.2).

### 4.2 Needs structured state in the prompt (cannot be decoded reliably from text alone)
| Category | Structured state needed | Available today? |
|---|---|---|
| Empty/weak party, low HP, fainted, status (#20, #23) | party size, HP, status | yes `observation.py:205-223` (status only with `show_status`) |
| Catching decision / which ball (#20-#21) | party + bag poke_balls + wild HP%/status | yes `observation.py:205-241`; catch rate hidden by design `docs/catching-labels-design.md:182-186` |
| Shop purchase (#27) | **money**, shop stock/prices, menu cursor | **no** (`state.py:567-636` has no money/menu state; worldgen has no shop `game.py:827`) |
| PC storage (#31) | PC boxes, party vs box capacity, menu cursor | **no** (`state.py:567-636`; `field_menu.py:22-23`) |
| PP status (#26) | moves + PP | yes `observation.py:206-223` |
| TM/HM teaching, move forget (#33) | party moves/PP + TM/HM in bag + move compatibility | partial: moves/PP and `tm_hm` bag pocket shown; compatibility/learnset not shown |
| Evolution (#34) | level/exp, evolution condition, stones | partial: level shown; exp/conditions not shown |
| HM obstacles, puzzles, terrain, weather (#11-13, #35, #39) | tile behavior, badge identity, HM user, switch state, weather/time | **no** field-move/terrain/weather/time state (`state.py:567-636`; generated maps lack them `worldgen.py:1-23`) |
| Badge/event gates (#9, #10, #40) | which badges, story flags/vars | partial: badge identities in state `state.py:636` but prompt shows count only `observation.py:228,361`; flags limited `state.py:629-636` |
| Ground/hidden items (#28, #29) | item-ball/hidden-item presence and tile | **no** (`world.py:285-386` point kinds; no worldgen item objects) |
| Key-item use (#30, #22) | item in bag + target/object/water tile | partial: bag shows key items `observation.py:224-227`; target/rod/fishing state and key-item actions absent |
| Time/day events (#38) | clock, day, tide/berry state | **no** (`state.py:567-636`; Emerald not supported) |
| Multi/double battle (#41) | both active mons, two enemy slots, targeting | **no** (single active/enemy `observation.py:199-241`) |
| Rival/team scripts (#18, #40) | script flags, current scene/cutscene state, NPC positions | **no** beyond the 5 flags + badges (`state.py:629-636`); text only in journal |

Rule of thumb for the v2 decode prompt: `step` and `need` should be phrased
over displayed labels/names; if the needed fact is in the right-hand table
above and is marked "no", the decode cannot be checked or acted on yet, and the
harness should either supply that structured field first (section 3) or mark
the category out of the early-game decode set.

## Sources consulted in this repo
`src/pokellmon/observation.py`, `prompts.py`, `tools.py`, `state.py`,
`navigation.py`, `journal.py`, `world.py`, `target.py`, `plan.py`,
`runner.py`, `triggers.py`, `progress.py`, `items.py`, `text.py`, `sim/game.py`,
`sim/battle.py`, `sim/field_menu.py`, `sim/screens.py`, `sim/battle_start.py`,
`sim/worldgen.py`, `sim/quest.py`, `sim/runner.py`, `docs/situation-spec.md`,
`docs/catching-labels-design.md`, `docs/eval-decode.md`,
`docs/writeup-notes.md`, `docs/agent-log.md`.
