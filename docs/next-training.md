# Next training run: teach the 9B the fast/think loop

Status: **proposal, 2026-12-25. Nothing is trained or bought until the user
says yes.**

## Why this and not more of the same

Tonight the *untrained* 9B, in the new loop, did what no trained 9B had done:
it delivered the parcel. The loop and the harness fixes did that, not
training. (The trained adapters were never run with these fixes, so this does
not show that training hurt or helped.) What still stops it is measured, and it is about how it uses the
loop, not about FireRed:

| What we saw (untrained 9B) | Teacher (DeepSeek) | What to teach |
|---|---|---|
| Quick turns never answer `THINK` | asks when a goal is done or does not fit | when to stop and think |
| 76% of the turns that could be quick (143 of 188, made-up worlds) rewrite the plan and so become long thoughts | 30% (112 of 368) | keep a plan that still fits |
| Quick turns rewrite the plan, sometimes with false claims ("Oak has received the parcel" with it still in the bag) | says what the page shows | say only what the page shows |
| A thought takes about 5,500 tokens and 2 to 4 minutes | 1,000 to 1,500 tokens | think in the right order, then stop |

**Not settled:** in made-up worlds the untrained 9B did worse in this loop (2 of
29 quest steps, half the turns) than in the old one (8 of 29). Before paying for
training, run both loops on the same worlds with the same number of turns and
tonight's page fixes. If the old loop still wins, the loop needs changing first.

## Data: made-up worlds only

1. The teacher plays generated worlds (seeds 70000 and up) in the same loop.
   Every planner turn is a row: the page, then the reply.
2. **Quick rows:** one line and a target, or `THINK`. The teacher's own
   `THINK` replies are the labels.
3. **Thinking rows:** the page, a short thought, the plan and the target. The
   thought has a fixed order, not a word limit: what just happened, what it
   means, what someone wants or what blocks the way, what the bag, notes and
   map say about it, so what comes first.
   **No teacher gives us thoughts.** opencode returns none for DeepSeek, and
   SubQ's API returns an encrypted blob (checked 2026-12-25). So thinking rows
   come from the 9B itself: its own thoughts, kept only from stretches that
   made quest progress and passed the filters below. Teacher games supply the
   quick rows: visible line, plan and target.
4. **Filters, by code:** a reply that claims something the page or the game
   state does not show is dropped (item still in the bag, HP not restored, a
   place never visited). Only turns from stretches that made quest progress
   are kept.
5. No FireRed page, save or transcript goes in. Seeds from 900000 up stay
   held out.

## Size and cost

| Step | Amount | Cost |
|---|---|---|
| Teacher games | about 90 worlds, 3,500 rows | about $7 on DeepSeek ($0.075 a world tonight), or about $5 from the SubQ credit |
| Training | one epoch of about 6,000 tokens a row, close to v6b's total (4.4 hours) | 5 to 6 GPU hours |
| Eval | 20 held-out worlds, plus 3 live FireRed runs | 3 to 4 hours on a 3090 at about $0.20 |

Pages are about 4,800 tokens now, so `max_seq_len` must go from 4,096 to
8,192. That needs a memory check on the box before the run.

## How we decide it worked

Same held-out worlds, base 9B against trained 9B, both in the new loop:

- more quest steps finished per world (the headline)
- false claims under 5% of quick turns
- median thought under 1,500 tokens
- `THINK` used on turns where the teacher uses it, not on every turn

Then three live runs, only to see what breaks.

## What could go wrong

- The teacher's thoughts may be worse for the 9B than its own long ones. A
  50-world pilot shows this before the full spend.
- Teacher worlds played before `play_on` ended at a blackout. Worlds now go on
  from the last Pokémon Center, as the real game does, so new teacher games
  will be longer and may cost more than the $0.075 measured.
- Made-up worlds have no shops, so buying stays untrained.
