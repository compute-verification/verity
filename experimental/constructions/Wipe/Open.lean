import constructions.Wipe.Join

/-! What is open, each item an exact `Prop`, with where its proof lives or what is proved toward it. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

/-- Every sequence of n symbols of xs. -/
def seqs {α : Type} (xs : List α) : Nat → List (List α)
  | 0 => [[]]
  | n+1 => xs.flatMap fun a => (seqs xs n).map (a :: ·)

variable {Z K : Type} (V : Server Z K)

/-- The executions counted: a prior content of zs, k reads among N labels, and a table of N labels of
    b bits, each triple once. -/
def runs (zs : List Z) (N k b : Nat) : List ((Z × List Nat) × List Message) :=
  zs.flatMap fun z => (seqs (List.range N) k).flatMap fun c => (seqs (seqs [false, true] b) N).map fun L => ((z, c), L)

/-- **The erasure count** (the headline; open here). COUNT over the executions (z, c, L): prior
    content, reads and table of labels, each uniform; the labels' function idealized as the table.
    For any server whose state when the fill ends, inside and sent out, is one of `kept`, and any g:
    the executions in which every read is answered with its label and the prior content is recovered
    are at most (prior contents)·(tables)·g^k, the reads that all land among g labels, plus
    k·N^k·2^N·#kept·(tables of N − g − 1 labels), a set of g + 1 labels answered at some read.
    Proved with Mathlib as `PousStreamedWipe.win_count` (`security/Proofs/Pous/StreamedWipe/Count.lean`,
    there with C(N, g+1) for 2^N); its second term is `compression` here summed over reads, histories
    and sets, its first `PousStreamedWipe.sampling_count`. At #zs = 2^q, #kept = 2^(M+E), b = `bits`,
    g = N − ⌈N/r⌉, a ratio that `samples` and q ≥ `threshold` + E, the share is at most 2^-128
    (`PousStreamedWipe.streamed_wipe_le_of_reads`, arithmetic). To port: the two sums, over lists. -/
def Erasure : Prop :=
  ∀ (Z K : Type) (V : Server Z K) (zs : List Z) (kept : List K) (N k b g : Nat), zs.Nodup →
    (∀ z L, V.fill z L ∈ kept) →
    hits (runs zs N k b) (fun w => V.Accepted w.1.1 w.2 w.1.2 ∧ V.Keeps w.1.1 w.2 w.1.2) ≤
      zs.length * (2^b)^N * g^k + k * (N^k * (2^N * (kept.length * (2^b)^(N - (g+1)))))

end Constructions.Wipe
