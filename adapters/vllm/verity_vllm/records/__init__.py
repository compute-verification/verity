"""Stage records, typed: one frozen dataclass per record kind one stage writes and another reads.

A record's `of` reads the parsed JSON as its writer writes it, with where it was read from, and refuses a missing required
field, naming the file and the field (`fields.MissingField`); `required_manifest` and `workload` have a `load`
too, which reads a file and hands it to `of`.  A field a writer may leave out is `X | None`, with the reason beside it; nothing
is defaulted.  The package imports nothing else from `verity_vllm`, so every stage may import it.

* `required_manifest` -- the required-value manifest (`verity-sweep/required-manifest/v1`).
* `workload` -- the workload (`verity-vllm/workload/v2`, and the v1 layout older runs hold);
  its `of` also refuses a field no writer writes (`fields.UnknownField`), and `dump` writes it back.
* `weights_registration` -- the committer's weights registration (`verity-vllm/weights-registration/v1`): each weight
  parameter's hiding root, as the verifier's pins and a window's registration read it; its `of` refuses an unknown field
  and `dump` writes it back.
* `boundary_tables` -- a two-stage window's two private messages between its boundary commitment and rank 0: a class's
  assignment of its spans' slots (`verity-vllm/boundary-tables/assign/v1`) and rank 0's history tables' entries
  (`verity-vllm/boundary-tables/roots/v1`); each `of` refuses an unknown field and `dump` writes it back.
* `logits_capture` -- what a replay at the served step shapes took at the sampler (`verity-vllm/logits-capture/v1`): each
  sampled request's logits rows, tokens and steps; its `of` refuses an unknown field and `dump` writes it.
* `pearl_served` -- a Pearl+ served run's document's schema id (`verity-pouw/pearl-c-served-passes/v1`, ``served.json``) and
  nothing else: its readers read it as the dict it is.
* `predicted_row` -- a predicted row's record (`verity-vllm/predicted-row/v2`, ``predicted.json``): the Build of record the
  ahead-of-time compiler wrote and the registered compiler it binds, as ``predict compare --predicted`` reads it; its `of` refuses an
  unknown field and `dump` writes it back.
* `boundary_commit` -- a served window's boundary commitment of one size class (`verity-vllm/boundary-rows/v1`,
  ``commit.json``): its layout, each value's root and the index's leaf, as the class's registration and a recommit from the
  prover's files read it (`pipeline.boundary_rows`); its `of` refuses an unknown field and `dump` writes it back.
* `block_counts` -- a day's inference-block judgment (`verity-vllm/inference-block-judgment/v1`): whether the day's blocks
  are at most n (c, k)-inference blocks against the day's declaration, each rule's outcome and each block class's shape,
  as `program.predict.block_counts` writes it; its `of` refuses an unknown field.

Beside the records: `fields`, the field readers they share, and `schema_ids`, the schema ids of the records that have no
type here yet.
"""
