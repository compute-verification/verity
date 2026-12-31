module

public import Proofs.Constructions.FlockTyped.PadsLaw
public import constructions.FlockTyped.MaskedFront

/-! The masked front's law, at a field of characteristic 2: on the honest covered response and the repeated c covered,
its batched claim and its clear equations are the plain front's, and where the plain front's equations hold, every row
it owes the inner argument holds at the closed pads. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- Claim k of the ring switch, past the two of the zerocheck and the lincheck: link claim k − 2. -/
def linkClaim (S : Constraints) (i : Fin (2 * S.regions.length)) : Fin S.claims :=
  ⟨i.val + 2, by have := i.isLt; unfold Constraints.claims; omega⟩

section equations
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

/-- **The front's equations, by position**: the lincheck's, the ring switch's for ab and for c, and one a link claim. -/
theorem checkFront_equations {A : Type} [Sent E A] (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E A S)
    (z : ZerocheckResponse A S) (l : LincheckResponse A S) (r : RingSwitchResponse E S) (c : RepetitionCoins E S) :
    let ev := (checkZerocheck skip pinned S z c.zerocheck).1
    let ab := checkLincheck lagrange S ev l c.lincheck
    (checkFront lagrange skip pinned packing S links z l r c).2.1 = ab.2 ++
      switchEquation ab.1 (r.slices ⟨0, by unfold Constraints.claims; omega⟩) ::
      switchEquation (ev.cClaim lagrange) (r.slices ⟨1, by unfold Constraints.claims; omega⟩) ::
      (List.finRange (2 * S.regions.length)).map fun i => switchEquation (links i) (r.slices (linkClaim S i)) := by
  intro ev ab
  simp only [checkFront, checkRingSwitch_eq]
  refine congrArg (ab.2 ++ ·) (List.ext_getElem (by simp [Constraints.claims]; omega) fun i h₁ h₂ => ?_)
  match i with
  | 0 => simp [gather, ab, ev]
  | 1 => simp [gather, ev]
  | i + 2 => simp [gather, linkClaim]

/-- **The masked front, by its parts**: the front's batched claim on the forms, the link claims' equations in the clear,
    and the five rows. -/
theorem maskedFront_eq {Digest : Type} (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : MaskedMessages Digest E E S) (c' : E) (c : RepetitionCoins E S) :
    let z := checkZerocheck skip pinned S (read m).zerocheck c.zerocheck
    let ab := checkLincheck lagrange S z.1 (read m).lincheck c.lincheck
    let cRows := through (Affine.received c' (Slot.c : Slot S).index)
      (switchEquation (z.1.cClaim lagrange) (m.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩))
    maskedFront lagrange skip pinned packing S links m c' c =
      ((checkRingSwitch packing S (gather ab.1 (z.1.cClaim lagrange) fun i => (links i).lift) m.ringSwitch c.ringSwitch).1,
        (List.finRange (2 * S.regions.length)).map (fun i => switchEquation (links i).lift (m.ringSwitch.slices (linkClaim S i))),
        [cRows.1, Product.row (Slot.product : Slot S).index z.2, ab.2.headD (0, 0),
          switchEquation ab.1 (m.ringSwitch.slices ⟨0, by unfold Constraints.claims; omega⟩), cRows.2]) := by
  intro z ab cRows
  have es := checkFront_equations lagrange skip pinned packing S (fun i => (links i).lift) (read m).zerocheck
    (read m).lincheck (read m).ringSwitch c
  dsimp only at es
  simp only [maskedFront, es]
  refine Prod.ext rfl (Prod.ext ?_ rfl)
  refine (List.map_map ..).trans (List.map_congr_left fun i _ => Prod.ext ?_ rfl)
  rfl

end equations

variable {Digest F : Type} [Field F] [CharP F 2] {S : Constraints}

/-- **The front's check on the read cover**, at the pads, is its check on the response in the clear. -/
theorem read_checkFront (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S) (h : Fin (padCount S) → F)
    (m : MaskedMessages Digest F F S) (c : RepetitionCoins F S) :
    let r := checkFront lagrange skip pinned packing S (fun i => (links i).lift) (read (cover h m)).zerocheck
      (read (cover h m)).lincheck (read (cover h m)).ringSwitch c
    let r' := checkFront lagrange skip pinned packing S (fun i => (links i).lift) m.zerocheck m.lincheck m.ringSwitch c
    r.1.total.eval h = r'.1.total ∧ r.1.basis = r'.1.basis ∧ r.2.1.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2.1 ∧
      r.2.2.claim.eval h = r'.2.2.claim ∧ r.2.2.a.eval h = r'.2.2.a ∧ r.2.2.b.eval h = r'.2.2.b := by
  obtain ⟨-, -, -, ha, hb, hc, hp⟩ := read_checkZerocheck skip pinned h m c.zerocheck
  set mz := checkZerocheck skip pinned S (read (cover h m)).zerocheck c.zerocheck
  set z := checkZerocheck skip pinned S m.zerocheck c.zerocheck
  have hl := read_checkLincheck lagrange mz.1 h m c.lincheck
  rw [ha, hb, hc] at hl
  change _ = (checkLincheck lagrange S z.1 m.lincheck c.lincheck).1.value ∧ _ ∧ _ ∧
    _ = (checkLincheck lagrange S z.1 m.lincheck c.lincheck).2 at hl
  obtain ⟨value, -, -, equation⟩ := hl
  set ml := checkLincheck lagrange S mz.1 (read (cover h m)).lincheck c.lincheck
  set l := checkLincheck lagrange S z.1 m.lincheck c.lincheck
  let forms := gather ml.1 (mz.1.cClaim lagrange) fun i => (links i).lift
  have claims : (fun i => (⟨(forms i).value.eval h, (forms i).skip, (forms i).point⟩ : Claim F F S)) =
      gather l.1 (z.1.cClaim lagrange) fun i => (links i).lift := funext fun i => by
    simp only [forms]
    unfold gather
    split_ifs
    · exact congrArg (fun v => (⟨v, l.1.skip, l.1.point⟩ : Claim F F S)) value
    · exact congrArg (fun v => (⟨v, (z.1.cClaim lagrange).skip, (z.1.cClaim lagrange).point⟩ : Claim F F S)) hc
    · refine congrArg (fun v => (⟨v, (links _).skip, (links _).point⟩ : Claim F F S)) ?_
      exact (eval_hadd _ _ h).trans (congrArg (· + _) (eval_zero h))
  have hr := read_checkRingSwitch packing forms h m c.ringSwitch
  rw [claims] at hr
  obtain ⟨total, basis, equations⟩ := hr
  refine ⟨total, basis, ?_, hp⟩
  exact (List.map_append ..).trans (congrArg₂ (· ++ ·) equation equations)

/-- **The masked front's law.** -/
theorem maskedFront_correct (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S) (g : Fin (padCount S) → F)
    (m : MaskedMessages Digest F F S) (c : RepetitionCoins F S) :
    let h := closePads S g
    let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) m.zerocheck m.lincheck m.ringSwitch c
    let front := maskedFront lagrange skip pinned packing S links (cover h m)
      ((checkZerocheck skip pinned S m.zerocheck c.zerocheck).1.c + h (Slot.c : Slot S).index) c
    front.1.total.eval h = f.1.total ∧ front.1.basis = f.1.basis ∧ front.2.1 = f.2.1.drop 3 ∧
      (f.2.2.Holds → Hold f.2.1 → ∀ e ∈ front.2.2, e.1.eval h = e.2.eval h) := by
  intro h f front
  obtain ⟨total, basis, equations, claim, a, b⟩ := read_checkFront lagrange skip pinned packing links h m c
  obtain ⟨-, -, -, -, -, repeated, -⟩ := read_checkZerocheck skip pinned h m c.zerocheck
  refine ⟨total, basis, ?_, fun product holds e he => ?_⟩
  · simp only [front, maskedFront_eq]
    exact (congrArg (List.drop 3) (checkFront_equations lagrange skip pinned packing S (fun i => (links i).lift)
      m.zerocheck m.lincheck m.ringSwitch c)).symm
  set es := (checkFront lagrange skip pinned packing S (fun i => (links i).lift) (read (cover h m)).zerocheck
    (read (cover h m)).lincheck (read (cover h m)).ringSwitch c).2.1 with hes
  -- each equation holds at the pads, and so does the default past the last
  have owed : ∀ i, (es.getD i (0, 0)).1.eval h = (es.getD i (0, 0)).2.eval h := fun i => by
    rw [List.getD_eq_getElem?_getD]
    rcases e : es[i]? with _ | x
    · rfl
    · exact holds _ (equations ▸ List.mem_map_of_mem (f := fun e : Equation (Affine F (padCount S)) => (e.1.eval h, e.2.eval h))
        (List.mem_of_getElem? e))
  have sent : (es.getD 2 (0, 0)).2 = (checkZerocheck skip pinned S (read (cover h m)).zerocheck c.zerocheck).1.c := by
    rw [hes, checkFront_equations]; rfl
  have two := (through_holds (·.eval h) (Affine.received ((checkZerocheck skip pinned S m.zerocheck c.zerocheck).1.c +
    h (Slot.c : Slot S).index) (Slot.c : Slot S).index) (es.getD 2 (0, 0))).mpr
    ⟨owed 2, by rw [eval_received, add_assoc, CharTwo.add_self_eq_zero, add_zero, sent, repeated]⟩
  simp only [front, maskedFront, ← hes, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl | rfl | rfl | rfl
  · exact two.1
  · refine (row_holds _ _ _ _ _ _ h (closePads_closed (S := S) g).1).mpr ?_
    exact claim.trans (product.trans (congrArg₂ (· * ·) a.symm b.symm))
  · exact owed 0
  · exact owed 1
  · exact two.2

end Constructions.FlockTyped
