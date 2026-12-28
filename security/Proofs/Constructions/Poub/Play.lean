import Proofs.Constructions.Poub.Strategy
import security.Proofs.Protocols.Strategy

/-!
# PoUB, against any strategy, on Core's `play`

A prover is Core's `Strategy`: its reply to everything delivered to its reached turns so far. On the graph its first turn
is delivered the seed and its second the seed and the position (`delivered_log`), so the strategy's two replies are a
`Prover` (`Prover.ofStrategy`), with no hypothesis on it. `strategy_accepted`: where Core's `play` of the table the
strategy induces is accepted, the deployed check accepts that prover's case. `sampling_play`, `credited_play`: the bounds
of `Strategy.lean`, over the attester's coins, about `play`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub _root_.Poub.Session Properties.Poub ResourceAccounting.Remote.Sample
  ResourceAccounting.SecurityProofs.Remote.RawSample

/-- The prover a strategy is on the graph: its replies to the seed, and to the seed and the position. -/
def Prover.ofStrategy (σ : Rounds.Execution.Strategy) : Prover :=
  ⟨fun s => σ [[s]], fun s c => σ [[s], [s, c]]⟩

theorem delivered_log (t : Transcript) {a v : Party} (ha : a ≠ "prover") (hv : v ≠ "prover") (i : Fin 6 → Nat) :
    delivered "prover" (t.log "prover" a v i) = [[t.seed], [t.seed, t.position]] := by
  simp [delivered, Transcript.log, ha, hv]

variable {I : Inputs} {X : Type}

/-- **An accepted `play` against a strategy is its prover's accepted case**, at the seed and the coins the attester
drew. -/
theorem strategy_accepted (σ : Rounds.Execution.Strategy) {B : Boundary} {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} {input : Nat → Provider I Id} {seed coins : Message}
    (ha : a ≠ "prover") (hv : v ≠ "prover") (hs : ∀ j, input j seedIn.1 = some seed)
    (hc : ∀ j, input j sampleIn = some coins) {d : Message}
    (yes : ((Execution.play
      (σ.answers "prover" input
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening) fun _ => some d)
      (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
      fun _ => some d).run []).1 () = some [true]) :
    ∃ z, (∃ j, input j measurement = some z) ∧
      ∃ out prof, verify p c ((Prover.ofStrategy σ).caseOf B p c z seed coins) = .accept out prof := by
  generalize hg : p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening = g
    at yes
  have ran := played (σ.answers "prover" input g fun _ => some d) g fun _ => some d
  have hpa := Strategy.play_answers σ "prover" input g fun _ => some d
  have idx := play_indexed (σ.answers "prover" input g fun _ => some d) g fun _ => some d
  generalize hr : (Execution.play (σ.answers "prover" input g fun _ => some d) g fun _ => some d).run [] = r
    at ran yes hpa idx
  obtain ⟨out, h⟩ := r
  dsimp only at ran yes idx
  subst hg
  obtain ⟨t, i, z, dc, ch, rs, cs, os, -, hh, h0, h1, h2, h3, h4, hd, hch, hrs, hcs, hos, ok⟩ :=
    p2_accepted (ans := σ.answers "prover" input _ fun _ => some d) rfl ha hv ran yes
  have hdel : delivered "prover" h = [[t.seed], [t.seed, t.position]] := by
    rw [hh]; exact delivered_log t ha hv i
  have i1 : i 1 = 0 := by
    have := idx 1 (i 1) "prover" _ _ (by rw [hh]; rfl)
    simpa [hh, Transcript.log, nextTurn, ha] using this
  have i3 : i 3 = 1 := by
    have := idx 3 (i 3) "prover" _ _ (by rw [hh]; rfl)
    simpa [hh, Transcript.log, nextTurn, ha, Strategy.answers, Answers.ofLog, List.countP_cons] using this
  rw [i1, Strategy.answers_reply, ← hpa] at h1
  rw [i3, Strategy.answers_reply, ← hpa] at h3
  dsimp only at h1 h3
  rw [hdel] at h1 h3
  simp only [List.take, List.length_cons, List.length_nil, ↓reduceIte] at h1 h3
  cases hd
  have es : t.seed = seed := Option.some.inj (h0.symm.trans (hs _))
  have ec : t.position = coins := Option.some.inj (h2.symm.trans (hc _))
  subst es ec
  refine ⟨z, ⟨_, h4⟩, ?_⟩
  simpa [Prover.caseOf, Prover.ofStrategy, hch, h1, hrs, hcs, h3, hos] using ok

variable {κ : ℕ} {X' : Type}

/-- **The sampling bound against every strategy, on `play`**: over the attester's coins `ω` (its challenges through
`seedOf ω.1`, its closing coins `ω.2`), Core's `play` of the strategy is accepted, its case holds no break of the store's
root or of the close, and has more wrong receipts than the pooled bound at `δ`, with probability at most `δ` plus the
receipts' binding term. -/
theorem sampling_play [Fintype X'] (σ : Rounds.Execution.Strategy) (B : Boundary) {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} (ha : a ≠ "prover") (hv : v ≠ "prover") (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (d : Message)
    (inputs : SampleCoins 6 κ X' → Nat → Provider I Id) (hs : ∀ ω j, inputs ω j seedIn.1 = some (seedOf ω.1))
    (hc : ∀ ω j, inputs ω j sampleIn = some (coinMsg ω.2)) (hz : ∀ ω j, inputs ω j measurement = some z)
    {blocks : Nat → ByteArray} {Ch : SampleCoins 6 κ X' → Closes} (stored : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω).log)
    (faithful : Faithful Ch coinsAt) {δ : ℝ} (hδ : 0 ≤ δ) :
    Pouw.pr (fun ω => ((Execution.play
        (σ.answers "prover" (inputs ω)
          (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
          fun _ => some d)
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
        fun _ => some d).run []).1 () = some [true] ∧
      ¬ StoreBreak c.held.reg blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).pooled δ ω <
        (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).incorrect ω) ≤
      δ + ((receipts p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)))).toReal := by
  refine le_trans (Pouw.pr_mono fun ω h => ?_)
    (sampling_graph (Prover.ofStrategy σ) B z seedOf coinMsg stored decoded faithful hδ)
  obtain ⟨yes, hnb, hcb, hw⟩ := h
  obtain ⟨z', ⟨j, hj⟩, out, prof, ok⟩ := strategy_accepted σ ha hv (hs ω) (hc ω) yes
  cases (hj.symm.trans (hz ω j))
  exact ⟨⟨⟨⟨out, prof, ok⟩, hnb⟩, hcb⟩, hw⟩

/-- **The credited bytes against every strategy, on `play`**: Core's `play` of the strategy is accepted, its case holds
no break, and what the deployed check credits on it is more than 8,224 bytes for each correct receipt, with probability at most
`2^-40` plus the binding term. -/
theorem credited_play [Fintype X'] (σ : Rounds.Execution.Strategy) (B : Boundary) {p : P2Protocol.Params}
    {c : P2Protocol.Commitment} {a v : Party} {witness : I "prover" X} {seedIn : I a Message × Nat}
    {sampleIn : I a Message} {measurement : I a Measurement} {receipt : X → Message → Option Message}
    {opening : X → Message → Message → Option Message} (ha : a ≠ "prover") (hv : v ≠ "prover") (z : Measurement)
    (seedOf : X' → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) (d : Message)
    (inputs : SampleCoins 6 κ X' → Nat → Provider I Id) (hs : ∀ ω j, inputs ω j seedIn.1 = some (seedOf ω.1))
    (hc : ∀ ω j, inputs ω j sampleIn = some (coinMsg ω.2)) (hz : ∀ ω j, inputs ω j measurement = some z)
    {blocks : Nat → ByteArray} {Ch : SampleCoins 6 κ X' → Closes} (stored : Stored c.held.reg blocks)
    (decoded : ∀ ω, Decoded ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω).log)
    (faithful : Faithful Ch coinsAt) :
    Pouw.pr (fun ω => ((Execution.play
        (σ.answers "prover" (inputs ω)
          (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
          fun _ => some d)
        (p2 B (fun _ => some (p, c)) "prover" a v witness seedIn sampleIn measurement receipt opening)
        fun _ => some d).run []).1 () = some [true] ∧
      ¬ StoreBreak c.held.reg blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ¬ CloseBreak p c (Ch ω) ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) ∧
      ∀ out prof, verify p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg ω) = .accept out prof →
        P2.UNIT_BYTES * ∑ t, (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).good t ω <
          out.qBytes) ≤
      1 / 2 ^ 40 + ((receipts p c ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)).binding
        (openings (run p c blocks ((Prover.ofStrategy σ).strategy B p c z seedOf coinMsg)))).toReal := by
  refine le_trans (Pouw.pr_mono fun ω h => ?_)
    (credited_graph (Prover.ofStrategy σ) B z seedOf coinMsg stored decoded faithful)
  obtain ⟨yes, hnb, hcb, hq⟩ := h
  obtain ⟨z', ⟨j, hj⟩, out, prof, ok⟩ := strategy_accepted σ ha hv (hs ω) (hc ω) yes
  cases (hj.symm.trans (hz ω j))
  exact ⟨hnb, hcb, out, prof, ok, hq out prof ok⟩

end Verity.Constructions.Poub.InGraph
