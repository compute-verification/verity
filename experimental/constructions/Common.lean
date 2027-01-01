module

public import constructions.Common.Words
public import constructions.Common.WordBits
public import constructions.Common.Chain
public import constructions.Common.Count
public import constructions.Common.Commit
public import constructions.Common.Oracle
public import constructions.Common.Consistency
public import constructions.Common.MerkleExchange
public import constructions.Common.MerkleProver
public import constructions.Common.Hm96
public import constructions.Common.Break
public import constructions.Common.Matmul
public import constructions.Common.MatrixProgram
public import constructions.Common.Exchange
public import constructions.Common.Response

/-! # What the constructions share

No construction: the definitions and lemmas that two or more of the libraries need and Core does not hold,
each stated once. A library imports the file it needs, opens `Common`, and defines only what is specific to
its construction.

- `mapResponse` in `Response.lean` applies `Prod.map id` to the response.
- `Exchange.lean` runs typed functions on the shared `commitChallengeRespond` graph.
- `MatrixProgram.lean` lifts scalar operations and dot products to matrices.
- `Matmul.lean` selects rows and columns and multiplies matrices using a supplied dot product.
  `matmul_tile` preserves the whole inner dimension and the order of accumulation.
- `Words.lean`: numbers as words on the wire (`word`, `enc`, `dec`) and what is read back (`dec_enc`); sampled
  items, each opened and checked (`eachOpened`, `eachOpened_checks`).
- `Chain.lean`: turns one after another as a graph of Core's (`chain`, each turn reading every message;
  `line`, each reading the wires it names), the prover that computes on words (`answering`), and the run against
  any prover: `play_chain`, `play_line`,
  `chain_accepted`, `turns_fixed`.
- `Count.lean`: sums and `hits` beyond Core's; every pair of two lists (Core's `product`), the error of an idealized
  draw (`TellsWithin`), sequences (`vectors`, `seqs`) and those whose every draw is good after the draws before it
  (`hits_good_after`), functions, and the digits of a number as a uniform sample (`baseDigits_uniform`).
- [Merkle.lean](Common/Merkle.lean) builds a binary tree from leaf digests and stops at a public cap.
  After k pairings the prover sends k siblings per opening. `opensAt_siblings` proves the path reaches
  cap entry `i >>> k`. A single root and Flock's multiple roots use the same construction.
- [Oracle.lean](Common/Oracle.lean) replaces table reads by checked Merkle openings.
  [MerkleQueries.lean](Common/MerkleQueries.lean) builds, answers and checks them as finite programs.
  [Sha512.lean](Common/Sha512.lean) and [Hm96.lean](Common/Hm96.lean) supply word programs for hashing.
- `Commit.lean`: a commitment opened at a position (`Positional`), with a Merkle tree and a toy, and an
  attester's signature (`Signature`).
- `Break.lean`: a break returned as data (`Collision`, `Collision.between` two openings, `Forgery`), its `Finder`, and how often it succeeds
  bounds the runs it catches (`Finder.charge`).
-/

@[expose] public section
