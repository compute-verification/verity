module

public import Proofs.Constructions.PearlPlus.Matmul
public import security.Proofs.Examples.Transfer.TwoMul

/-! A 2×1 integer activation times one fixed weight. Rank-one noise comes
directly from three independent bits. We read bit zero of each accumulator.
This exercises the D1 calculation outside the deployed size range. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Constructions.Matmul.INT.TwoRows
open Verity Verity.Transfer Verity.Transfer.TwoMul Pouw

abbrev workload (w : Bool) : Workload where
  layout := ⟨1, fun _ => ⟨2,1,1⟩, fun _ => 0⟩
  fixed := fun _ _ _ => w.toNat

def activation (x : Input) : Mat := fun i _ => (bit x (i == 1)).toNat

abbrev noise : D1.Params Bool Bool Challenge where
  r := 1
  d := 1
  qAct := fun r _ _ _ => [r.1.1, r.1.2]
  qWt := fun r _ _ => [r.2]
  expAct := fun _ s _ => (fun i _ => (s[i]?.getD false).toNat, fun _ _ => 1)
  expWt := fun _ t => (fun _ _ => (t.headD false).toNat, fun _ _ => 1)
  Wref := fun _ _ => 2

/-- The only observation used below. All the arithmetic runs in INT. -/
def lowBits (T : Fin (D1.nSegments 1 1) → Common.Matrix ℤ 2 1) (i : Bool) : Bool :=
  (BitVec.ofInt 32 (T ⟨0,by decide⟩ (if i then 1 else 0) 0)).getLsb 0

variable (w : Bool)

/-- D1 removes the noise before returning the useful product. -/
theorem useful (x : Input) (r : Challenge) (i : Bool) :
    (forcedMatmul noise id (workload w) 0 r (activation x)).1 (if i then 1 else 0) 0 =
      ((forcedMul w x r).1 i).toNat := by
  rw [TwoMul.correct, INT.correct]
  · simp [mm, activation]
    cases i <;> cases w <;> simp [bit]
  · exact (by decide : 1 ≤ 2 ^ 19 - 1)
  · intro l _
    unfold activation
    cases bit x _ <;> unfold InInt7 <;> decide
  · intro l _
    cases w <;> simp [InInt7]

private def product (a b : ℤ) := wrap32 (0 + a * b)

private def shifted (x y : Bool) := wrap32 ((x.toNat : ℤ) + product y.toNat 1)

/-- Read a single term in a depth-one product. -/
private theorem single (A B : Mat) (i j : Nat) :
    mmW 1 A B i j = product (A i 0) (B 0 j) := rfl

private theorem activation_eq (x : Input) (r : Challenge) (i : Bool) :
    noise.refAct id r (workload w) 0 (activation x) (if i then 1 else 0 : Fin 2).val 0 =
      shifted (bit x i) (bit r.1 i) := by
  unfold D1.Params.refAct
  refine congrArg wrap32 (congrArg₂ (· + ·) ?_ ?_)
  · cases i <;> rfl
  refine (single _ _ _ _).trans (congrArg₂ product ?_ ?_)
  · cases i <;> rfl
  · rfl

private theorem weight_eq (r : Challenge) :
    noise.refWt id r (workload w) 0 0 0 = shifted w r.2 := by
  unfold D1.Params.refWt
  exact congrArg wrap32 (congrArg₂ (· + ·) rfl (single _ _ _ _))

private theorem firstTerm {Q R S : Type} (P : D1.Params Q R S) (H : Q → R)
    (W : Workload) (u : Nat) (r : S) (A : Mat)
    (t : Fin (D1.nSegments P.d (W.layout.shape u).k))
    (i : Fin (W.layout.shape u).m) (j : Fin (W.layout.shape u).n)
    (one : D1.blockEnd P.d (W.layout.shape u).k t = 1) :
    (forcedMatmul P H W u r A).2 t i j =
      product (P.refAct H r W u A i 0) (P.refWt H r W u 0 j) := by
  rw [(INT.reference P H r W u A).2]
  unfold restrict D1.Params.refChecked
  rw [one]
  exact single _ _ _ _

private theorem value (x : Input) (r : Challenge) (i : Bool) :
    (forcedMatmul noise id (workload w) 0 r (activation x)).2 (⟨0,by decide⟩ : Fin (D1.nSegments 1 1))
      (if i then 1 else 0) 0 =
      product (shifted (bit x i) (bit r.1 i)) (shifted w r.2) := by
  let row : Fin 2 := if i then 1 else 0
  let t : Fin (D1.nSegments 1 1) := ⟨0, by decide⟩
  let j : Fin 1 := 0
  exact (firstTerm noise id (workload w) 0 r (activation x) t row j rfl).trans
    (congrArg₂ product (activation_eq w x r i) (weight_eq w r))

private theorem parity (a b s t : Bool) :
    (BitVec.ofInt 32 (product (shifted a s) (shifted b t))).getLsb 0 =
      ((a ^^ s) && (b ^^ t)) := by
  revert a b s t
  decide +kernel

/-- Taking bit zero commutes with the integer multiplication and addition. -/
theorem agrees (x : Input) (r : Challenge) :
    lowBits (forcedMatmul noise id (workload w) 0 r (activation x)).2 =
      (forcedMul w x r).2 := by
  funext i
  unfold lowBits
  rewrite [value]
  exact parity (bit x i) w (bit r.1 i) r.2

/-- Select any distinct rows of this integer product. The statement
concerns the actual low bits returned by the calculation. -/
theorem bounds {n : Nat} (J : Fin n → Bool) (distinct : Function.Injective J) :
    let f x r := lowBits (forcedMatmul noise id (workload w) 0 r (activation x)).2 ∘ J
    (∀ x, ComputationalHardness challenges (fun r => inputs (x,r)) (f x) (2*n) 3 4) ∧
    (∀ x, SourceBound challenges (fun r => inputs (x,r)) (f x) n 3 4) ∧
    (∀ r, Within (FixedGates.data bit) (fun x => Sum.elim (inputs (x,r)) (f x r)) ⟨1,2,2,2⟩) := by
  simp only [agrees]
  exact ⟨hardness w J distinct, sources w J distinct, fun r => simplicity w J r (by decide)⟩

/-- The two low bits are read on the same two wires across every draw.
The reconstruction covers the whole trace wherever this readout is correct. -/
theorem transfer (xs : List Input) (C : CircuitDescription Program.BitOp)
    (feed : C.Gate → Port) (pin : Fin 2 → C.Gate) :
    let f x r := lowBits (forcedMatmul noise id (workload w) 0 r (activation x)).2 ∘ both
    let ok x r := trace C feed inputs (x,r) ∘ pin = f x r
    let B := C.computedGates.length - 2
    3 * (pairs xs challenges).length < 4 * hits (pairs xs challenges) (Function.uncurry ok) →
      4 ≤ C.computedGates.length ∧
        ∀ r, Reproducible (FixedGates.data bit) ⟨1,2,2+B,2+2*B⟩
          (fun x => ok x r) (fun x => trace C feed inputs (x,r)) := by
  intro f ok B often
  obtain ⟨hard,source,simple⟩ := bounds w both both_distinct
  exact by_columns (f := f) (X := inputs) (xs := xs) C feed pin hard source simple
    (by decide) (by decide) (by decide) often

end Constructions.Matmul.INT.TwoRows
