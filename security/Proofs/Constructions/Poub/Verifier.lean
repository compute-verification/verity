import Proofs.Constructions.Poub.Replay

/-!
# PoUB (P2): the real verifier

`verify` is the deployed compiled check, unchanged (`P2Protocol.check`), which onsite Verity runs on PoUB's case.
`verify_iff` unfolds it; `relation_of_accept` says what an accept establishes (`Relation`), and `accept_of_relation` that
nothing less is accepted.

What the replay of a log keeps, on which the forward direction rests, is `Replay.lean`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub _root_.Poub.Session Properties.Poub

/-- **The verifier**: PoUB's compiled check. -/
abbrev verify : P2Protocol.Params → P2Protocol.Commitment → P2Protocol.Evidence →
    Core.Outcome P2Protocol.Public Lean.Json :=
  P2Protocol.check

/-- The check, unfolded: PoUS's root, the trusted close, whole coins, and a replay to an accepted session whose windows
drew all they should. -/
theorem verify_iff (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence)
    (out : P2Protocol.Public) (prof : Lean.Json) :
    verify p c e = .accept out prof ↔
      c.held.reg.root = p.storeRoot ∧ P2Protocol.closeRefusal Lms.deployed p (P2Protocol.headOf p c) e = none ∧
        P2Protocol.coinRefusal e = none ∧
        ∃ s sm, P2Protocol.replay p c e = .ok s ∧ s.failed = none ∧ s.summary = some sm ∧
          P2Session.drawsRefusal sm s.params.samples = none ∧ (out, prof) = P2Protocol.certify c.held sm := by
  unfold verify P2Protocol.check P2Protocol.checkAt
  by_cases hr : c.held.reg.root = p.storeRoot
  · simp only [hr, true_and, bne_self_eq_false, Bool.false_eq_true, ite_false]
    cases h1 : P2Protocol.closeRefusal Lms.deployed p (P2Protocol.headOf p c) e with
    | some w => simp
    | none =>
      cases h2 : P2Protocol.coinRefusal e with
      | some w => simp
      | none =>
        cases h3 : P2Protocol.replay p c e with
        | error w => simp
        | ok s =>
          cases h4 : s.failed with
          | some f => simp [h4]
          | none =>
            cases h5 : s.summary with
            | none => simp [h4, h5]
            | some sm =>
              cases h6 : P2Session.drawsRefusal sm s.params.samples with
              | some w => simp [h4, h5, h6]
              | none => simp [h4, h5, h6, Prod.ext_iff, eq_comm]
  · have : (c.held.reg.root != p.storeRoot) = true := by simpa using hr
    simp [this, hr]

variable {e : P2Protocol.Evidence}

/-! ## The accept lemma -/

/-- An accepted session's summary: its windows' lengths and the number of samples each drew. -/
theorem summary_windows {s : State} {sm : Session.Summary} (h : s.summary = some sm) :
    s.outcome = some "accepted" ∧ sm.windows.size = s.windows.size ∧ ∀ t (ht : t < sm.windows.size),
      sm.windows[t].lengths = lengths s t ∧ sm.windows[t].drawn = (s.windows[t]!.drawn.map (·.size)).getD 0 := by
  unfold State.summary at h
  split at h
  · cases h
  have hw := congrArg Session.Summary.windows (Option.some.inj h)
  refine ⟨Decidable.byContradiction fun hn => ‹¬_› (bne_iff_ne.2 hn), by simp [← hw], fun t ht => ?_⟩
  simp [← hw, lengths]

/-- The draws' check asks each window for `min(samples, U)` samples. -/
theorem drawsRefusal_iff (sm : Session.Summary) (n : Nat) :
    P2Session.drawsRefusal sm n = none ↔ ∀ w ∈ sm.windows, w.drawn = min n w.lengths.toList.sum := by
  unfold P2Session.drawsRefusal Line.ofSummary
  rw [Array.size_replicate, ite_eq_right (fun h => h rfl)]
  cases hx : sm.windows.findIdx? fun w => w.drawn != min n (Line.receipts w) with
  | none => simpa [Line.receipts] using hx
  | some i =>
    simp only [reduceCtorEq, false_iff]
    intro h
    obtain ⟨hi, hne, -⟩ := Array.findIdx?_eq_some_iff_getElem.1 hx
    simp [Line.receipts, h _ (Array.getElem_mem hi)] at hne

/-- **An accept establishes the relation.** -/
theorem relation_of_accept {p : P2Protocol.Params} {c : P2Protocol.Commitment} {out : P2Protocol.Public}
    {prof : Lean.Json} (h : verify p c e = .accept out prof) : ∃ s, Relation p c e out s := by
  obtain ⟨hr, hclose, -, s, sm, hs, hf, hsm, hdr, hout⟩ := (verify_iff p c e out prof).1 h
  have hg := replay_good hs
  obtain ⟨ho, hwsz, hw⟩ := summary_windows hsm
  unfold State.outcome at ho
  rw [hf] at ho
  dsimp only at ho
  split at ho
  rotate_left
  · cases ho
  rename_i this
  have hall : s.windows.size = 6 ∧ ∀ w ∈ s.windows, w.verdict = some .accept := by
    rw [Bool.and_eq_true, beq_iff_eq, hg.params, Array.all_eq_true] at this
    refine ⟨this.1, fun w hw => ?_⟩
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hw
    exact verdict_beq (this.2 i hi)
  refine ⟨s, hr, hclose, hs, hg.params, hall.1, fun t ht => ?_, sm, hsm, congrArg Prod.fst hout⟩
  have ht' : t < s.windows.size := hall.1 ▸ ht
  have hv : s.windows[t]!.verdict = some .accept := by
    rw [getElem!_pos s.windows t ht']; exact hall.2 _ (Array.getElem_mem ht')
  obtain ⟨ds, os, hd, h0, hp, ho⟩ := hg.accepted t hv
  obtain ⟨-, -, coin, hc, hdraw⟩ := hg.sampled t ds hd
  have hi : InvOn _ _ _ _ _ _ _ _ _ _ := hg.inv
  have hts : t < sm.windows.size := by omega
  have hsize := (drawsRefusal_iff _ _).1 hdr _ (Array.getElem_mem hts)
  rw [(hw t hts).1, (hw t hts).2, hd] at hsize
  refine ⟨?_, coin, ds, os, hc, by rw [hg.params]; exact hdraw, hd, hsize, h0, hp, ho⟩
  rw [getElem!_pos s.windows t ht'] at hd ⊢
  exact hi.few t ht' (by rw [hd]; rfl)

/-- **The relation is what the check accepts**: a log that meets it, its coins whole (`coinRefusal`), is accepted. -/
theorem accept_of_relation {p : P2Protocol.Params} {c : P2Protocol.Commitment} {out : P2Protocol.Public} {s : State}
    (h : Relation p c e out s) (hc : P2Protocol.coinRefusal e = none) : ∃ prof, verify p c e = .accept out prof := by
  obtain ⟨hr, hclose, hs, -, h6, haud, sm, hsm, rfl⟩ := h
  obtain ⟨ho, hwsz, hw⟩ := summary_windows hsm
  have hf : s.failed = none := by
    cases hf : s.failed with
    | none => rfl
    | some f =>
      unfold State.outcome at ho
      rw [hf] at ho
      dsimp only at ho
      cases hn : f.failure <;> rw [hn] at ho <;> simp [Failure.name] at ho
  refine ⟨_, (verify_iff p c e _ _).2 ⟨hr, hclose, hc, s, sm, hs, hf, hsm, (drawsRefusal_iff _ _).2 fun w hmem => ?_, rfl⟩⟩
  obtain ⟨t, ht, rfl⟩ := Array.mem_iff_getElem.1 hmem
  obtain ⟨-, -, ds, -, -, -, hd, hsz, -⟩ := haud t (by omega)
  rw [(hw t ht).1, (hw t ht).2, hd, ← hsz]; rfl

end Verity.Constructions.Poub
