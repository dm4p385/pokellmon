# Git handling for pokellmon

Handoff for an implementing agent. Goal: put the project under its own git repo, safely, without ever committing the ROM, saves or states.

## Why this is needed

`pokellmon/` sits inside the Homebrew repo at `/opt/homebrew`. Homebrew's `.gitignore` starts with `/*`, so every project file is currently ignored by that repo. Nothing here has history or a backup: `src/`, `spike/`, `docs/` and the milestone and findings docs are all untracked.

Ignore Homebrew's `AGENTS.md` rules (`brew lgtm`, branch naming, PR templates). They do not apply to this project.

## Steps

1. From `pokellmon/`, run `git init`. A nested repo is fine: the Homebrew repo ignores this folder, so it does not see the new one.
2. Create `pokellmon/.gitignore` before the first `git add`:
   ```
   .venv/
   __pycache__/
   rom/
   scratch/
   states/
   *.gba
   *.sav
   *.state
   ```
   `rom/` holds the ROM and the user's save. `states/` and `*.state` are emulator snapshots that contain ROM-derived data. `scratch/` holds a copy of the ROM, a third-party fixture save and downloaded pret sources.
3. Verify the ignore rules work before staging anything:
   ```sh
   git check-ignore -v rom/*.gba states/bedroom.state scratch/fixture .venv
   ```
   Every path must print a rule. Then:
   ```sh
   git status --short
   ```
   Expected untracked files: `CLAUDE.md`, `SCRIPT.md`, `docs/`, `spike/`, `src/`, `.gitignore`. Nothing else.
4. Stage by explicit path for the first commit (`git add .gitignore CLAUDE.md docs spike src`), not `git add -A`. Then confirm no forbidden files are tracked:
   ```sh
   git ls-files | grep -E '\.(gba|sav|state)$|^(rom|states|scratch)/'
   ```
   This must print nothing.
5. Commit with a short imperative subject. Do not sign commits and do not add attribution trailers unless the user asks.
6. Name the branch `main`.

## Rules

- Never commit the ROM, a `.sav`, a save state, or anything under `rom/`, `states/` or `scratch/`. Screenshots in `states/` are ignored too.
- `SCRIPT.md` is the user's personal notes. Ask before committing it.
- Do not add a remote. If the user wants one later, use a **private** repo, and re-run the check in step 4 first.
- If the repo is ever made public, the ROM hash in the docs is fine to keep, but publishing save states is not. See `CLAUDE.md`.
- Before every commit, re-run the step 4 check.

## Done when

- `git log` shows one commit containing only the files listed in step 4.
- The step 4 grep prints nothing.
- `git status` is clean.
