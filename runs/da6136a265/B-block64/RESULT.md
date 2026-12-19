# B-block64: rungs A and B run; `close_epoch` fails with IndexError in the plan

- **Ran:** `82a7f8e1d5db` + `engine.block_size = 64` (the change `da6136a2651d` makes), 1 request, 8 prompt tokens,
  2 output tokens, one B300 card. r20261219-055616-f1a5, 17 min 55 s.
- **Stopped at:** `close_epoch`. Plain and recording engines both started and served; `advice/` (2 files) was written.
- **Error:** `IndexError: list index out of range` at `compiler/plan.py:557 in value`, from `plan.py:541 source` <-
  `502 run` <- `378 plan_step` <- `epoch.py:118 feed` <- `adapter.py:163 end_epoch` (`run.log` lines 17 to 35).

`advice/`, `run.log` and `recording.log` are here whole, so you can repeat the close off the node.
