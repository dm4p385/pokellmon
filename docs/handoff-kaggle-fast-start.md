# Handoff: fast, reliable Kaggle serving

For the implementing agent. Written 2026-11-18. The user keeps Kaggle as the
only model server and accepts Kaggle's own kernel queue. Every other overhead
goes: slow cold start, one boot per run, and runs lost to a dropped connection.

Standing rules from `docs/handoff-roadmap.md` apply. Do not change the model,
precision (fp16), prompt, planner prompt, action space, port or run caps. Never
print or commit the ngrok token or the API key. Ask before adding any new
package or paid service. Print progress visibly (stage lines, `tail -f`); no
silent background waits.

**Targets:** server ready within 10 minutes of the kernel starting to run
(stretch: 6), many runs per boot, and zero runs lost to transport errors.

Four parts, in order. Stop after each part with a log entry.

## Part 1: measure where the time goes

In `spike/kaggle/serve_qwen.py`, print one line per stage with the time since
kernel start: `STAGE <name> t=+<seconds>s`. Stages: kernel start, install
start/end, model download start/end (with size and MB/s), vLLM start, weights
loaded, compile and graph capture done, ready (`MODEL_URL`). Print a summary
table at ready.

**Done when:** a stage table from one boot with the current setup. Every later
change is judged by this table, not by impressions.

## Part 2: cut the cold start (one lever at a time, each measured)

1. **Model from Hugging Face, not the dataset mount.** Your own evidence shows
   the HF download beats reading 9 GB through the Kaggle input mount. Make HF
   the default and keep the dataset as a fallback. Copying the dataset to
   `/kaggle/working` does not help: it still reads through the same mount once.
2. **Overlap download and install.** Start the model download in the background
   at kernel start, while uv installs vLLM. Print both progress streams.
3. **One T4 instead of two.** A 4B model in fp16 is about 8 to 9 GB and should
   fit one 16 GB T4 at 8K context, which removes the second GPU process and
   NCCL start-up. Measure ready time and per-call latency for TP1 and TP2.
   Whether Qwen3.5's linear-attention kernels behave on TP1 is unverified.
4. **`--enforce-eager`.** Skips CUDA graph capture and compilation. Measure
   ready time and per-call latency against the default.
5. **Only if compile still dominates:** save the vLLM, FlashInfer and
   torch compile caches as kernel output and restore them at the next boot.
6. **Only if install takes over 2 minutes:** use the wheelhouse dataset.

Pick one serving configuration from the measurements and freeze it. Record it in
every run manifest (TP, eager, model source, vLLM version). Runs are only
compared within the same serving configuration, since TP and eager can change
fp16 outputs slightly.

**Done when:** a stage table per lever and a recommended configuration, with
ready time and mean per-call latency.

## Part 3: many runs per boot

- Keep-alive set to the longest session Kaggle allows (check the limit on
  Kaggle's docs and cite it), not 3 hours.
- A run queue: a file listing runs (tag, start, sampling, caps). A script runs
  them back to back against the same URL and stops the server only when the
  queue is empty or the session is about to end.
- A script follows the kernel log, picks up `MODEL_URL` and writes it for the
  runner, so no copying by hand. The runner never switches URL mid-run.
- Before each run: a health check on `/v1/models`.
- Each manifest records the boot (kernel version, session start) and the run's
  place in the queue.

**Done when:** at least 2 queued runs complete back to back on one boot with
no manual steps between them.

## Part 4: no runs lost to the connection

- **Retry transport errors, never model output.** The roadmap's "no retries"
  rule is about invalid model replies. A dropped connection is different: the
  model never saw a reply, so resending the same request (same body, same
  seed) does not change the experiment. Retry on connection reset, SSL EOF,
  timeouts and tunnel 502/503/504. Use a fresh connection each time, up to 5
  attempts with backoff of 1, 2, 4, 8 and 16 seconds.
- **Pause the game clock during a transport retry.** With `game_clock=run`,
  model thinking time lets the game run; a network failure is not thinking
  time, so frames must not step while retrying.
- Log every retry in the step event: error, attempt, wait. Count retries in the
  run stats.
- If all attempts fail, stop the run with stop reason `transport` and its last
  step, so a later run can resume from a saved state if the user wants.
- Health check every 30 seconds during a run; show tunnel status on the live
  view as a small indicator.
- Keep the ngrok `.app` endpoint that the network already allows. Do not add a
  tunnel whose purpose is to get around the network's blocks.

**Done when:** a run survives an injected transport fault (for example, the
client forced to drop the connection at a set step) with the retry logged and
the game clock paused, and the final RAM hash still replays.

## After this

Run `docs/handoff-harness-v05.md` Part A, then Part B, through the queue. Skip
the earlier 0.4 temperature 0.0 versus 0.8 A/B: v05 replaces it (Part A fixes
first, then the model-card sampling settings with 3 seeds).
