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
namespace Constructions.Matmul.TwoRows
open Verity Verity.Transfer Verity.Transfer.TwoMul Pouw

def weight (w : Bool) : Operand ℤ 1 1 := ⟨fun _ _ => w.toNat⟩

def activation (x : Input) : Operand ℤ 2 1 := ⟨fun i _ => (bit x (i == 1)).toNat⟩

abbrev params : D1.Params Bool Bool Challenge where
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
    (d1 params id 0 0 r (activation x) (weight w)).1 (if i then 1 else 0) 0 =
      ((forcedMul w x r).1 i).toNat := by
  rw [TwoMul.correct, d1_correct]
  · simp [mm, activation, weight]
    cases i <;> cases w <;> simp [bit]
  · exact (by decide : 1 ≤ 2 ^ 19 - 1)
  · intro l _
    simp only [activation]
    cases bit x _ <;> unfold InInt7 <;> decide
  · intro l _
    cases w <;> simp [InInt7, weight]

private def product (a b : ℤ) := wrap32 (0 + a * b)

private def shifted (x y : Bool) := wrap32 ((x.toNat : ℤ) + product y.toNat 1)

-- Expand one term before specializing the noise. This keeps the accumulator
-- identity independent of the representation of the two challenge bits.
private theorem one {m n : Nat} (A : Common.Matrix ℤ m 1) (B : Common.Matrix ℤ 1 n)
    (i : Fin m) (j : Fin n) :
    Common.matmul (INT.dot 1) A B i j = product (A i 0) (B 0 j) := rfl

private theorem noisy {m n : Nat} (L : Common.Matrix ℤ m 1) (R : Common.Matrix ℤ 1 n)
    (A : Common.Matrix ℤ m n) (i : Fin m) (j : Fin n) :
    INT.addNoise (L,R) A i j = wrap32 (A i j + product (L i 0) (R 0 j)) :=
  congrArg (fun v => wrap32 (A i j + v)) (one L R i j)

private theorem depthOne (E : Common.Matrix ℤ 2 1 × Common.Matrix ℤ 1 1)
    (F : Common.Matrix ℤ 1 1 × Common.Matrix ℤ 1 1)
    (A : Common.Matrix ℤ 2 1) (B : Common.Matrix ℤ 1 1) (i : Fin 2) :
    (INT.noisyMatmul 1 E F A B).2 ⟨0,by decide⟩ i 0 =
      product (wrap32 (A i 0 + product (E.1 i 0) (E.2 0 0)))
        (wrap32 (B 0 0 + product (F.1 0 0) (F.2 0 0))) :=
  (one (INT.addNoise E A) (INT.addNoise F B) i 0).trans
    (congrArg₂ product (noisy E.1 E.2 A i 0) (noisy F.1 F.2 B 0 0))

private theorem value (x : Input) (r : Challenge) (i : Bool) :
    (d1 params id 0 0 r (activation x) (weight w)).2 (⟨0,by decide⟩ : Fin (D1.nSegments 1 1))
      (if i then 1 else 0) 0 =
      product (shifted (bit x i) (bit r.1 i)) (shifted w r.2) := by
  simp only [d1, depthOne]
  cases i <;> rfl

private theorem parity (a b s t : Bool) :
    (BitVec.ofInt 32 (product (shifted a s) (shifted b t))).getLsb 0 =
      ((a ^^ s) && (b ^^ t)) := by
  revert a b s t
  decide +kernel

/-- Taking bit zero commutes with the integer multiplication and addition. -/
theorem agrees (x : Input) (r : Challenge) :
    lowBits (d1 params id 0 0 r (activation x) (weight w)).2 =
      (forcedMul w x r).2 := by
  funext i
  unfold lowBits
  rewrite [value]
  exact parity (bit x i) w (bit r.1 i) r.2

/-- Select any distinct rows of this integer product. The statement
concerns the actual low bits returned by the calculation. -/
theorem bounds {n : Nat} (J : Fin n → Bool) (distinct : Function.Injective J) :
    let f x r := lowBits (d1 params id 0 0 r (activation x) (weight w)).2 ∘ J
    (∀ x, ComputationalHardness challenges (fun r => inputs (x,r)) (f x) (2*n) 3 4) ∧
    (∀ x, SourceBound challenges (fun r => inputs (x,r)) (f x) n 3 4) ∧
    (∀ r, Within (FixedGates.data bit) (fun x => Sum.elim (inputs (x,r)) (f x r)) ⟨1,2,2,2⟩) := by
  simp only [agrees]
  exact ⟨hardness w J distinct, sources w J distinct, fun r => simplicity w J r (by decide)⟩

/-- The two low bits are read on the same two wires across every draw.
The reconstruction covers the whole trace wherever this readout is correct. -/
theorem transfer (xs : List Input) (C : CircuitDescription Program.BitOp)
    (feed : C.Gate → Port) (pin : Fin 2 → C.Gate) :
    let f x r := lowBits (d1 params id 0 0 r (activation x) (weight w)).2 ∘ both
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

end Constructions.Matmul.TwoRows
