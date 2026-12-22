# Exchange

[Core](../verity/README.md) and [the security review](../security/README.md) use Round. This directory preserves the fixed-width scheduler, its [SPOT ordering proof](SPOTProofs.lean) and [message sharing proofs](SharingProofs.lean) for the [reference examples](../evidence/README.md). The local commitment interface in [Recursion](Recursion.lean) belongs to this scheduler.

`bash check.sh --proofs` checks these files. The standalone review builds without them.

## Sharing a commitment

The [sharing pass](Sharing.lean) removes a duplicate computed message only when sender, recipients, width, timing and dependencies agree and Lean proves equality after erasing the messages' own addresses. The [example](../evidence/Examples/Composition.lean) exercises this with SPOT and PoUW. Fresh challenges remain independent.
