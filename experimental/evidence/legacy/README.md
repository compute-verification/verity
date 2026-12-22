# Archived Exchange implementation

[Core](../../verity/README.md) and [the security review](../../security/README.md) use Round. This directory preserves the fixed-width scheduler, its [SPOT ordering proof](SPOTProofs.lean) and [message sharing proofs](SharingProofs.lean) for the [reference examples](../README.md). The local commitment interface in [Recursion](Recursion.lean) belongs to this scheduler.

Run `bash check.sh --legacy` from `experimental/` for these files. The default build excludes Exchange. For new work use the [Core period](../../verity/protocols/Verity.lean).

## Sharing a commitment

The [sharing pass](Sharing.lean) removes a duplicate computed message only when sender, recipients, width, timing and dependencies agree and Lean proves equality after erasing the messages' own addresses. The [example](Examples/Composition.lean) exercises this with SPOT and PoUW. Fresh challenges remain independent.
