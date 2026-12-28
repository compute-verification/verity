import constructions.Wipe.Sound
import constructions.Wipe.Count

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

/-- The labels of a fill, by index. -/
def table (P : Params) (fill : Message) : List Message :=
  (List.range P.labels).map fun i => (fill.drop (i * P.bits)).take P.bits

/-- The prover a server with prior content z is, on Core's graph: it acknowledges the fill, answers
    each index from what it holds when the fill ends and the indices so far, and relays the record
    and the signature. Its turns are delivered the session id and the fill, then the fill and an index. -/
def Server.strategy (P : Params) (z : Z) : Strategy := fun d =>
  match d with
  | [] => none
  | first :: reads =>
    let indices := reads.map fun xs => unword (xs.getD 1 [])
    if reads.isEmpty then some []
    else if reads.length ≤ P.reads then
      some (V.answer (V.fill z (table P (first.getD 1 []))) indices.dropLast (indices.getLastD 0))
    else d.getLast?.bind List.head?

/-- **The join** (open). ONE execution of Core's graph against the prover a server is, with labels of
    `bits` bits and reads among the labels below 2^64: if the run is accepted and no forgery is
    relayed, the server is accepted on the table of the attester's labels and its reads. With it,
    `Erasure` counts accepted runs of the graph. What is proved toward it: `accepted_attested`, for
    any prover; what is missing is that the answers the record turn reads are this strategy's on the
    fill and the indices of the run, by `play_turns` along the reads. -/
def Joins : Prop :=
  ∀ (S : Scheme) (P : Params) (Z K : Type) (V : Server Z K) (z : Z) (d : Device) (session : Message),
    (∀ i, (S.label d.secret i).length = P.bits) → (∀ j, S.index d.coins P.labels j < min P.labels (2^64)) →
    verdict S P (V.strategy P z) PROVER d session = some [true] →
    (¬∃ record relayed signature, Forged S P session record relayed signature) →
    V.Accepted z ((List.range P.labels).map (S.label d.secret))
      ((List.range P.reads).map (S.index d.coins P.labels))

end Constructions.Wipe
