import Proofs.Constructions.Poub.Graph
import Proofs.Constructions.Poub.Sound

/-!
# PoUB, one prover across the challenges

A `ReceiptProver`'s roots are a function of the seed message, and its openings of the seed and the closing coins. So every
window of an accepted case is the same at every value of the closing coins (`liveRun`), and `sampling_graph`,
`credited_graph` are `sampling`, `credited_bound` without that premise. It rests on the graph's order, not the deployed
session's.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub _root_.Poub.Session Properties.Poub ResourceAccounting.Remote.Sample
  ResourceAccounting.SecurityProofs.Remote.RawSample

/-- **One prover.** `roots` is its receipt on a seed, `openings` its opening on a seed and the closing coins. Not Core's
`Strategy`: these are the two replies that the case reads. -/
structure ReceiptProver where
  roots : Message → Option Message
  openings : Message → Message → Option Message

/-- **The case of a prover** at a seed and coins: its messages, decoded, under the attester's measurement `z`. -/
def ReceiptProver.caseOf (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed coins : Message) : P2Protocol.Evidence :=
  evidenceOf p c ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) ((B.coins coins).getD [])
    ((B.openings ((σ.openings seed coins).getD [])).getD []) z

/-! ## What the closing coins can't change -/

/-- What a window's record and lengths read of the session, an audit leaves. -/
theorem _root_.Verity.Constructions.Poub.Kept.window {s s' : State} (h : Kept s s') (t : Nat) :
    s'.record t = s.record t ∧ lengths s' t = lengths s t := by
  have read := h.read (fun w => (w.challenge, w.roots, w.plans, w.heads)) fun _ => rfl
  have ht := read t
  have ht1 := read (t - 1)
  simp only [Prod.mk.injEq] at ht ht1
  obtain ⟨a1, a2, a3, a4⟩ := ht
  exact ⟨by simp only [State.record, a1, a2, a3, a4, ht1.2.1, h.1], by simp only [lengths, a3]⟩

/-- A prover's log is the part before any close, then the closes and openings. -/
theorem caseOf_ops (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed coins : Message) : ∃ aud, (∀ op ∈ aud, Audit op) ∧ (σ.caseOf B p c z seed coins).log.toList.map (·.op) =
      (prefixLines ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) z).map (·.op) ++ aud := by
  refine ⟨((List.range P2Session.SESSION.windows).flatMap (auditLines ((B.coins coins).getD [])
    ((B.openings ((σ.openings seed coins).getD [])).getD []) z)).map (·.op), ?_,
    by simp only [ReceiptProver.caseOf, evidenceOf, logOf, List.toList_toArray, List.map_append]⟩
  intro op hop
  simp only [List.mem_map, List.mem_flatMap, auditLines, closeLine, openLine, eventLine, line, List.mem_cons, List.not_mem_nil, or_false] at hop
  obtain ⟨l, ⟨t, -, rfl | rfl⟩, rfl⟩ := hop <;> trivial

/-- **Every window of a prover's accepted case is fixed by the seed**, at every value of the closing coins. -/
theorem window_fixed (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seed : Message) {coins coins' : Message} {s s' : State}
    (hs : P2Protocol.replay p c (σ.caseOf B p c z seed coins) = .ok s)
    (hs' : P2Protocol.replay p c (σ.caseOf B p c z seed coins') = .ok s') (t : Nat) :
    s.record t = s'.record t ∧ lengths s t = lengths s' t := by
  have hf := (replay_iff.1 hs).2
  have hf' := (replay_iff.1 hs').2
  obtain ⟨aud, ha, he⟩ := caseOf_ops σ B p c z seed coins
  obtain ⟨aud', ha', he'⟩ := caseOf_ops σ B p c z seed coins'
  rw [he, List.foldlM_append] at hf
  rw [he', List.foldlM_append] at hf'
  generalize List.foldlM (P2Protocol.step c.held) (before c.held p.notBeforeNs)
    ((prefixLines ((B.challenges seed).getD []) ((B.roots ((σ.roots seed).getD [])).getD []) z).map (·.op)) = q
    at hf hf'
  cases q with
  | error w => simp [bind, Except.bind] at hf
  | ok s0 =>
    have window : ∀ {aud : List P2Protocol.Op} {s : State}, (∀ op ∈ aud, Audit op) →
        aud.foldlM (P2Protocol.step c.held) s0 = Except.ok s →
        s.record t = s0.record t ∧ lengths s t = lengths s0 t := fun ha h =>
      (foldlM_keeps (Kept s0) (fun _ => True) (fun op m _ _ k h => ⟨k.trans (step_kept (ha op m) h), trivial⟩)
        (.refl s0) h).1.window t
    have k := window ha hf
    have k' := window ha' hf'
    exact ⟨k.1.trans k'.1.symm, k.2.trans k'.2.symm⟩

/-! ## The sampling bound on the graph -/

variable {κ : ℕ} {X : Type}

/-- A prover's evidence as `sampling` reads it: its case at the seed the other coins give and the coins the closing
coins encode. -/
def ReceiptProver.evidence (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) : EvidenceOf κ X :=
  fun ω => σ.caseOf B p c z (seedOf ω.1) (coinMsg ω.2)

/-- **`LiveRun`, proved of every prover on the graph.** -/
theorem liveRun (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (z : Measurement)
    (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (blocks : Nat → ByteArray) :
    LiveRun p c blocks (σ.evidence B p c z seedOf coinMsg) := by
  intro t ω ω' h1 _ _ _ s s' hs hs'
  simp only [ReceiptProver.evidence, h1] at hs
  exact window_fixed σ B p c z _ hs hs' t

/-- **The sampling bound for every prover on the graph**: accepted, with no break and more wrong receipts than the pooled bound
at `δ`, with probability at most `δ` plus the binding term. -/
theorem sampling_graph [Fintype X] (σ : ReceiptProver) (B : Boundary) {p : P2Protocol.Params} {c : P2Protocol.Commitment}
    (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) {blocks : Nat → ByteArray}
    {Ch : SampleCoins 6 κ X → Closes} (hs : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded (σ.evidence B p c z seedOf coinMsg ω).log) (faithful : Faithful Ch coinsAt)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    Claims.Pr (fun ω => (Accepted p c blocks (σ.evidence B p c z seedOf coinMsg ω) ∧
        ¬ CloseBreak p c (Ch ω) (σ.evidence B p c z seedOf coinMsg ω)) ∧
        (run p c blocks (σ.evidence B p c z seedOf coinMsg)).pooled δ ω <
          (run p c blocks (σ.evidence B p c z seedOf coinMsg)).incorrect ω) ≤
      δ + ((receipts p c (σ.evidence B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.evidence B p c z seedOf coinMsg)))).toReal :=
  sampling hs (liveRun σ B p c z seedOf coinMsg blocks) decoded faithful hδ

/-- **The credited bytes for every prover on the graph**: at most 8,224 for each correct receipt, but for `2^-40` plus the
binding term. `credited_bound` with `LiveRun` discharged. -/
theorem credited_graph [Fintype X] (σ : ReceiptProver) (B : Boundary) {p : P2Protocol.Params} {c : P2Protocol.Commitment}
    (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) {blocks : Nat → ByteArray}
    {Ch : SampleCoins 6 κ X → Closes} (hs : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded (σ.evidence B p c z seedOf coinMsg ω).log) (faithful : Faithful Ch coinsAt) :
    Claims.Pr (fun ω => ¬ StoreBreak c.held.reg blocks (σ.evidence B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) (σ.evidence B p c z seedOf coinMsg ω) ∧
      ∃ out prof, verify p c (σ.evidence B p c z seedOf coinMsg ω) = .accept out prof ∧
        P2.UNIT_BYTES * ∑ t, (run p c blocks (σ.evidence B p c z seedOf coinMsg)).good t ω < out.qBytes) ≤
      1 / 2 ^ 40 + ((receipts p c (σ.evidence B p c z seedOf coinMsg)).binding
        (openings (run p c blocks (σ.evidence B p c z seedOf coinMsg)))).toReal :=
  credited_bound hs (liveRun σ B p c z seedOf coinMsg blocks) decoded faithful

end Verity.Constructions.Poub.InGraph
