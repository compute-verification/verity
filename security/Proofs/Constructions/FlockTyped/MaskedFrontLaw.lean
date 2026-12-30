import Proofs.Constructions.FlockTyped.PadsLaw
import constructions.FlockTyped.MaskedFront

/-! The masked front's law, at a field of characteristic 2: on the honest covered response and the repeated c covered,
its batched claim and its clear equations are the plain front's, and where the plain front's equations hold, every row
it owes the inner argument holds at the closed pads. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {Digest F : Type} [Field F] [CharP F 2] {S : Constraints}

omit [CharP F 2] in
/-- A ring-switch equation on a claim whose value is a form, at the pads, is the equation on the value it stands for. -/
theorem eval_switchEquation (cl : Claim F (Affine F (padCount S)) S) (s : Fin 128 → F) (h : Fin (padCount S) → F) :
    ((switchEquation cl s).1.eval h, (switchEquation cl s).2.eval h) =
      switchEquation (⟨cl.value.eval h, cl.skip, cl.point⟩ : Claim F F S) s := by
  simp only [switchEquation, eval_hadd]
  rw [show (Sent.zero F : Affine F (padCount S)) = 0 from rfl, eval_zero, sent_zero]
  rfl

/-- **The masked front's law.** -/
theorem maskedFront_correct (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S) (g : Fin (padCount S) → F)
    (m : RepetitionResponse Digest F F S) (c : RepetitionCoins F S) :
    let h := closePads S g
    let ev := (checkZerocheck skip pinned S m.zerocheck c.zerocheck).1
    let p := (checkZerocheck skip pinned S m.zerocheck c.zerocheck).2
    let l := checkLincheck lagrange S ev m.lincheck c.lincheck
    let rs := checkRingSwitch packing S (gather l.1 (ev.cClaim lagrange) fun i => (links i).lift) m.ringSwitch c.ringSwitch
    let front := maskedFront lagrange skip pinned packing S links (cover h m) (ev.c + h (Slot.c : Slot S).index) c
    front.1.total.eval h = rs.1.total ∧ front.1.basis = rs.1.basis ∧ front.2.1 = rs.2.drop 2 ∧
      (p.Holds → Hold l.2 → Hold rs.2 → ∀ e ∈ front.2.2, e.1.eval h = e.2.eval h) := by
  intro h ev p l rs front
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  obtain ⟨-, -, -, ha, hb, hc, hclaim, hpa, hpb⟩ := read_checkZerocheck skip pinned h m c.zerocheck
  set mz := checkZerocheck skip pinned S (read (cover h m)).zerocheck c.zerocheck
  have evEq : (⟨mz.1.z, mz.1.ρ, mz.1.outer, mz.1.a.eval h, mz.1.b.eval h, mz.1.c.eval h⟩ : Evaluations F F S) = ev := by
    rw [ha, hb, hc]; rfl
  have hl := read_checkLincheck lagrange mz.1 h m c.lincheck
  rw [evEq] at hl
  obtain ⟨hlv, -, -, hle⟩ := hl
  set ml := checkLincheck lagrange S mz.1 (read (cover h m)).lincheck c.lincheck
  have hr := read_checkRingSwitch packing (gather ml.1 (mz.1.cClaim lagrange) fun i => (links i).lift) h m c.ringSwitch
  have points : ∀ k, (gather ml.1 (mz.1.cClaim lagrange) (fun i => (links i).lift) k).point =
      (gather l.1 (ev.cClaim lagrange) (fun i => (links i).lift) k).point := fun k => by
    unfold gather; split_ifs <;> rfl
  have rs₂ : rs.2 = (List.finRange S.claims).map fun k =>
      switchEquation (gather l.1 (ev.cClaim lagrange) (fun i => (links i).lift) k) (m.ringSwitch.slices k) :=
    congrArg Prod.snd (checkRingSwitch_eq _ _ _ _ _)
  refine ⟨hr.1, hr.2.1.trans ?_, ?_, ?_⟩
  · rw [checkRingSwitch_eq]
    simp only [rs, checkRingSwitch_eq, switchBasis, points]
    rfl
  · rw [rs₂]
    refine List.ext_getElem (by simp [front, maskedFront, Constraints.claims]) fun i h₁ h₂ => ?_
    simp only [front, maskedFront, List.length_map, List.length_finRange] at h₁
    simp only [front, maskedFront, List.getElem_drop, List.getElem_map, List.getElem_finRange]
    simp [linkClaim, gather, Nat.add_comm 2 i, show ¬ i + 2 < 2 by omega]
    rfl
  · intro hp h₂ h₃ e he
    rw [rs₂] at h₃
    have plain : ∀ k : Fin S.claims, (switchEquation (gather l.1 (ev.cClaim lagrange) (fun i => (links i).lift) k)
        (m.ringSwitch.slices k)).1 = (switchEquation (gather l.1 (ev.cClaim lagrange) (fun i => (links i).lift) k)
        (m.ringSwitch.slices k)).2 := fun k => h₃ _ (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩)
    have abEq : (⟨ml.1.value.eval h, ml.1.skip, ml.1.point⟩ : Claim F F S) = l.1 := by rw [hlv]; rfl
    have cEq : (⟨(mz.1.cClaim lagrange).value.eval h, (mz.1.cClaim lagrange).skip, (mz.1.cClaim lagrange).point⟩ :
        Claim F F S) = ev.cClaim lagrange := by
      simp only [Evaluations.cClaim, hc]; rfl
    have cHolds := eval_switchEquation (mz.1.cClaim lagrange) (m.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩) h
    rw [cEq] at cHolds
    have cH₁ := congrArg Prod.fst cHolds
    have cH₂ := congrArg Prod.snd cHolds
    dsimp only at cH₁ cH₂
    have c₁ := plain ⟨1, by unfold Constraints.claims; omega⟩
    simp only [gather, show (1 : ℕ) < 2 by omega, show (1 : ℕ) ≠ 0 by omega, dite_true, ite_false] at c₁
    have through₁ := (through_holds (·.eval h) (Affine.received (ev.c + h (Slot.c : Slot S).index) (Slot.c : Slot S).index)
      (switchEquation (mz.1.cClaim lagrange) (m.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩))).mpr
      ⟨by rw [cH₁, cH₂]; exact c₁, by
        rw [eval_received, add_assoc, CharTwo.add_self_eq_zero, add_zero, cH₂]; rfl⟩
    obtain ⟨x, hx⟩ : ∃ x, ml.2 = [x] := ⟨_, rfl⟩
    rw [hx, List.map_cons, List.map_nil] at hle
    simp only [front, maskedFront, List.mem_cons, List.not_mem_nil, or_false] at he
    rcases he with rfl | rfl | rfl | rfl | rfl
    · exact through₁.1
    · obtain ⟨hab, -⟩ := closePads_closed (S := S) g
      refine (row_holds _ _ _ _ _ _ h hab).mpr ?_
      change mz.2.claim.eval h = mz.2.a.eval h * mz.2.b.eval h
      rw [hclaim, hpa, hpb]
      exact hp
    · change (ml.2.headD (0, 0)).1.eval h = (ml.2.headD (0, 0)).2.eval h
      rw [hx]
      have := h₂ _ (hle ▸ List.mem_singleton_self _)
      exact this
    · have abHolds := eval_switchEquation ml.1 (m.ringSwitch.slices ⟨0, by unfold Constraints.claims; omega⟩) h
      rw [abEq] at abHolds
      have aH₁ := congrArg Prod.fst abHolds
      have aH₂ := congrArg Prod.snd abHolds
      dsimp only at aH₁ aH₂
      have c₀ := plain ⟨0, by unfold Constraints.claims; omega⟩
      simp only [gather, show (0 : ℕ) < 2 by omega, dite_true, ite_true] at c₀
      exact aH₁.trans (c₀.trans aH₂.symm)
    · exact through₁.2

end Constructions.FlockTyped
