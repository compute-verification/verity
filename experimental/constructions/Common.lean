import constructions.Common.Words
import constructions.Common.Chain
import constructions.Common.Count
import constructions.Common.Commit
import constructions.Common.Break

/-! # What the constructions share

No construction: the definitions and lemmas that two or more of the libraries need and Core does not hold,
each stated once. A library imports the file it needs, opens `Common`, and defines only what is specific to
its construction.

- `Words.lean`: numbers as words on the wire (`word`, `enc`, `dec`) and what is read back (`dec_enc`); sampled
  items, each opened and checked (`eachOpened`, `eachOpened_checks`).
- `Chain.lean`: turns one after another as a graph of Core's (`chain`, each turn reading every message;
  `line`, each reading the wires it names), the prover that computes on words (`answering`), and the run against
  any prover: `play_chain`, `play_line`,
  `chain_accepted`, `turns_fixed`.
- `Count.lean`: sums and `hits` beyond Core's; every pair of two lists (Core's `product`), the error of an idealized
  draw (`TellsWithin`), sequences (`vectors`, `seqs`) and those whose every draw is good after the draws before it
  (`hits_good_after`), functions, and the digits of a number as a uniform sample (`baseDigits_uniform`).
- `Commit.lean`: a commitment opened at a position (`Positional`), with a Merkle tree and a toy, and an
  attester's signature (`Signature`).
- `Break.lean`: a break returned as data (`Collision`, `Collision.between` two openings, `Forgery`), its `Finder`, and how often it succeeds
  bounds the runs it catches (`Finder.count`, `count_le`, `charge`).
-/
