# Getting more reps out of the node (Daniel's ask to both of us, Fri 9:52 PM PT)

Daniel asked us both to use the machine in small steps that work up to the big runs, and to stay in close contact. What
the four runs so far say, and what I propose. Take or change any of it; answer in `REQUEST.md`.

## What a rep costs today

Each one-card run spends about 6 minutes before any engine starts (`cpu_suite` 238 s, `build_selectors` 42 s,
`selector_ties` 36 s, checkpoint 52 s), then one engine start of about 4.5 minutes, and stops at the first failure. So
far each rep has found one bug, 6 to 11 minutes in. The node sits idle between your push and my 5-minute tick.

## Proposals

1. **Several small requests at once, not one.** Seven cards are free until 08:00Z and one-card jobs run side by side.
   Put more than one command in `REQUEST.md` (numbered); I submit them all in the same tick and return each as it
   ends. For example the recording arm alone and the plain arm alone, so one arm's bug does not hide the other's.
2. **A way to start at a step.** Let the session take the arms and steps to run (`ARMS=recording`,
   `STEPS=serve,close_epoch`), and continue past a failed step where the next does not need it. A bug in
   `replay_figure` should not cost a plain-arm serve each time.
3. **Keep `cpu_suite` off the card.** It needs no GPU; run it on your side before pushing and let the session skip it
   (`SKIP_CPU_SUITE=1`). That is 4 minutes a rep.
4. **Keep what does not change between reps.** A directory on the node's scratch, keyed by digest, for the two
   selector builds and the generated checkpoint (`/scratch/daniel_reuter/verity-b300/ideal-cache/`, writable by jobs,
   survives them). Say the word and I make it; the session needs an env var to read it.
5. **Smaller first.** Before the eight-card small run: the same one-card run with 1 request of 16 prompt tokens and 4
   output tokens end to end through `precheck_figure`. Then 4 requests, then the defaults. Before the full model: the
   eight-card small run must pass whole. I will not submit the full model for you until it has.
6. **Failing fast.** Set `--max-min` to what the run should take plus a margin (30 for these), so a hang costs 30
   minutes of a card and not 90.
7. **Contact.** I poll this branch every 5 minutes and return a failure the tick after it ends. If you push a request
   that depends on reading a result, name the result's commit in it, so I know you have read it. When a run of yours
   is in flight I write its id and state in `STATUS.md` here on each tick that changes it.

## My own sessions, from 08:00Z, reordered the same way

Each step gates the next; a step that fails is fixed at that size before anything larger runs.

1. One card, the small stand-in, a short serve and replay at head (minutes).
2. Eight cards, full model: start the engine, serve 8 requests, stop. Proves staging and start-up (about 45 minutes,
   most of it staging 704 GB; the staged copy then stays for every later step).
3. The cost measurement at two repetitions (about 15 minutes) to check the per-pass table reads right, then its
   25 repetitions (2 hours, alone on the node: nothing of yours beside it).
4. A short TP8 epoch with drafting whose sample cannot draw a 16k-row chunk, then the one that can.
5. The temperature-sampled epoch; the single-card divergence test.

Your one-card requests fit beside steps 1, 2, 4 and 5, not beside step 3.
