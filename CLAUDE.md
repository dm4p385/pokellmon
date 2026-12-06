# pokellmon: handoff note

Read this first. It summarizes a long planning conversation so a new session can continue without the chat history. Items marked (unverified) came from web summaries or my own inference, so check them before relying on them.

**Current status, what is done and what is pending: `STATUS.md`.** This note is the original planning summary. Where it disagrees with `STATUS.md`, `docs/situation-spec.md` or `docs/milestones.md` (for example the "Next step" section, which is done), those files win.

## What this project is
A harness, eval suite and SFT pipeline for small open LLMs playing Pokémon FireRed.

- Build a harness that lets small open LLMs play the early game of Pokémon FireRed (US release).
- Score every model against pre-registered, memory-flag-based milestones.
- Fine-tune a small model (SFT with LoRA) on filtered successful play.
- Headline result: same harness, prompted model vs fine-tuned model, measured on milestone success and cost per milestone.
- The point is rigorous measurement, not finishing the game. Reaching the first gym reliably would be a good result.

Full plan: `docs/plan.html` (eight phases, each with tasks, a deliverable, and a pass/fail gate). 


## Decisions locked in
- Game: FireRed, US release, ROM supplied by the user. Never commit or upload a ROM. Be careful publishing save states.
- Emulator: mGBA, driven from Python. Try `pip install mgba` first (prebuilt wheels for Python 3.10+ on macOS, per the libmgba-py project). Fallback: build from source with CMake `-DBUILD_PYTHON=ON`. Other routes: pygba, gbax.
- Model input: text state read from game memory, plus high-level tools (`walk_to`, `talk`, `use_move`, and so on). No screenshots.
- Model: Qwen3.5-4B in 16-bit LoRA (Unsloth advises against 4-bit QLoRA on Qwen3.5). Fallbacks: Qwen3.5-2B, or Gemma 4 E4B.
- Training: Unsloth on Kaggle, with Colab as backup. Headline evals run through vLLM on a GPU at the training precision.
- Milestones: M1 starter chosen and first rival battle done, M2 reach Viridian, M3 reach Pewter, M4 beat Brock.
- Baseline arms: small model prompted, small model with best-of-N plus a validity checker, a stronger prompted model (budget-capped), and a scripted reference.
- GRPO and other RL: out of scope unless a gate in the plan's extensions section opens. Expert iteration (filter successful runs, retrain) is the main loop.

## Changes agreed but NOT yet applied to `docs/plan.html`
1. **Situation spec first.** The single "state" is too broad. Before building, write a short spec splitting the game into situation types (dialogue and menus, battle, navigation, inventory and healing, objective tracking). For each, define the state fields, tools, who decides (oracle code or model), the eval, and the data source. Start with the model owning only the easiest one or two (battle and dialogue), and script navigation target choice at first.
2. **Phase 0 shrinks.** Replace the multi-day toy SFT with a smoke test of an hour or less: load the model in fp16, run about 20 steps, confirm the loss is not NaN, save and reload. Do it any time before training. The real learning moves to a dry run on 50-100 real harness examples after Phase 1. (Unsloth docs list bf16 LoRA for the 4B at about 10 GB. T4 has no bf16, so fp16 stability on Qwen3.5 is unconfirmed. Qwen3.5 may also need transformers v5 and slow kernel compiles on T4. All unverified.)
3. **Data mix.** (a) A rule-based oracle for easy decisions only, since if code solves a situation perfectly there is no reason to train a model on it. (b) Human demonstrations for judgment calls. (c) Perturbation-generated recovery data (knock the agent off course, then recover). (d) Filtered rollouts of the model itself in later rounds, with a budget-capped teacher as optional. Start with 300-500 hand-checked examples.
4. **Situation-level offline evals** (replay recorded states, compare the action to the oracle or legality) as a fast inner loop beside the slower milestone evals.

## Next step
Emulator spike, about a day, before the situation spec:
1. Create a fresh venv and install the mgba bindings.
2. Load the ROM headless, step frames, press buttons.
3. Read raw memory and locate map ID, coordinates, party, and battle and dialogue state. Use the Data Crystal FireRed RAM map and the pret pokefirered source.
4. Write a small state explorer and save a few named save states.
5. Use what is readable to write the situation spec.

Open question: where is the legally obtained FireRed ROM on this machine? Do not download one.

Fallback if FireRed state reading is far harder than expected: Pokémon Red, which has more tooling and documentation.

## Verified vs unverified facts
- State extractor pitfalls to verify in pret source: Gen 3 save-block data may be relocated at runtime (read via pointers), party data is encrypted in memory, addresses are specific to the US release. The party block starting address of 0x02024284 comes from one community RAM map for the US version.
- mGBA's own scripting is Lua only. Python bindings exist separately.
- `walk_to` needs map collision data and is the largest harness piece. Budget two to three weeks, or reuse an existing harness's navigation after checking its license.
- No dataset exists in this project's state-and-tool format. PokeDreamer (Hugging Face) is Pokémon Red, not FireRed, collected from a PPO agent, random play, and a scripted explorer. It has RAM-derived labels (map ID, position, battle flag, party HP) but no goal-directed decisions, so it is not usable as training data. Its Go-Explore-style collector is a useful idea for generating varied start states.
- Pokémon Showdown battle datasets (from PokeAgent) are battles only and use a different ruleset.
- Published context: PokeAgent Challenge (arXiv 2603.15563), PokéChamp, Continual Harness (arXiv 2605.09998), and an open FireRed harness by Clad3815. One summary says plain SFT plus offline GRPO showed no milestone gains for an open model without a process reward model and a frontier teacher, so do not assume SFT alone moves milestones.
- Pricing and quota figures (Kaggle about 30 GPU-hours a week, 4090 rental about $0.34-0.69 per hour, OpenRouter free limits) came from third-party blogs and conflict across sources. Check live pages.


## Files
- `docs/plan.html`: the plan (does not yet include the changes listed above)
- `CLAUDE.md`: this note
