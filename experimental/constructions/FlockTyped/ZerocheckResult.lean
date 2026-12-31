module

public import constructions.FlockTyped.ZerocheckChecked

/-! Compose the local laws in protocol order. Only one interpolation
agreement is needed: the prover reconstructs the C weight row at the
challenge, and the verifier uses the skip domain's supplied row. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis)

variable {E : Type} (S : Constraints) (pinned : Fin 7 → E) (ch : ZerocheckCoins E S)

theorem outer_eq [Zero E] [Add E] [Mul E] :
    run (outer (S.m-6)) (Sum.elim pinned (fun i => ch.outer ⟨i.val,by omega⟩)) =
      outerPoint pinned ch.outer := by
  funext i
  simp only [outer,run,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,outerPoint]
  split <;> rfl

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]
  (nodes : Fin 64 → E) (scale : E) (skip : SkipDomain E) (z : Table S)

omit [Inv E] in
theorem prepare_eq (a b c : Nat → E)
    (bits : traceBits S z = matrices (S.m-6) a b c) :
    let n := S.m-6
    let w := weights nodes scale 1
    let u := fun i j => extend (w (skip.nodes i)) a j * extend (w (skip.nodes i)) b j
    let v := fun i => extend (w (skip.nodes i)) c
    (fun (i,j) => (prepare nodes scale skip S z)[i] j) =
    fun (i,j) => tables (2^n) (u i) (v i) j := by
  intro n w u v
  funext ⟨i,j⟩
  simp only [prepare, Fin.getElem_fin, Vector.getElem_ofFn, sampleInput,bits]
  exact congrFun (sample_eq n (w (skip.nodes i)) a b c) j

theorem checked_eq (a b c : Nat → E)
    (bits : traceBits S z = matrices (S.m-6) a b c)
    (other : weights skip.nodes scale 1 ch.z = skip.other ch.z) :
    let x := outerPoint pinned ch.outer
    let t := zerocheckTables (weights nodes scale 1) skip.nodes x ch.z ch.ρ a b c
    let m : ZerocheckResponse E S := ⟨t.2.1.1,t.2.1.2,t.2.2.1,t.1.1,t.1.2⟩
    let samples := prepare nodes scale skip S z
    let y := run (session (S.m-6)) (inputsFor nodes scale skip pinned S z ch
      (fun (i,j) => samples[i] j))
    (proverResult S y,verifierResult pinned S ch y) =
      ((checkZerocheck skip pinned S m ch).1,checkZerocheck skip pinned S m ch) := by
  let n := S.m-6
  let x := outerPoint pinned ch.outer
  let w := weights nodes scale 1
  let u := fun i j => extend (w (skip.nodes i)) a j * extend (w (skip.nodes i)) b j
  let v := fun i => extend (w (skip.nodes i)) c
  let ab := fun i => sum (2^n) fun j => eqAt x j * u i j
  let third := fun i => sum (2^n) fun j => eqAt x j * v i j
  let s := skipRound rowDot (skip.vanishing ch.z) (skip.other ch.z) ab third
  let left := extend (w ch.z) a
  let right := extend (w ch.z) b
  let ends := pair (foldLow n ch.ρ left 0) (foldLow n ch.ρ right 0)
  let last := zerocheckRounds x s (zerocheckMessages n x ch.ρ left right) ch.ρ
  let value := rowDot (skip.other ch.z) third
  have samples := prepare_eq S nodes scale skip z a b c bits
  dsimp only at samples
  have h : run (session n) (inputsFor nodes scale skip pinned S z ch
      (fun (i,j) => (prepare nodes scale skip S z)[i] j)) =
      Sum.elim (Sum.elim (scalar ch.z) (Sum.elim ch.ρ (Sum.elim x (Sum.elim ends (scalar value)))))
        (Sum.elim ends (pair last value)) := by
    rw [samples]
    unfold inputsFor
    rw [bits]
    unfold session run
    refine Program.run_call (outer_eq S pinned ch) ?_
    refine Program.run_call (rows_eq n x u v) ?_
    refine Program.run_call (start_eq ab third (skip.vanishing ch.z) (skip.other ch.z)) ?_
    have copy (I : Shape) (t : I.Pos → E) : run (wires I) t = t := by
      simp [wires,run,Program.run_ret,Program.inputs_id]
    refine Program.run_call (copy Scalar (scalar ch.z)) ?_
    refine Program.run_call (interpolate_eq nodes scale 1 ch.z) ?_
    refine Program.run_call (X := Row.sum (Matrix n)) (extend_eq n (w ch.z) a) ?_
    refine Program.run_call (X := Row.sum (Matrix n)) (extend_eq n (w ch.z) b) ?_
    refine Program.run_call (rounds_eq n left right x ch.ρ s) ?_
    refine Program.run_call (copy Pair ends) ?_
    refine Program.run_call ((interpolate_eq skip.nodes scale 1 ch.z).trans other) ?_
    refine Program.run_call (row_eq third (skip.other ch.z)) ?_
    rw [Program.run_ret]
    simp only [Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
      Sum.elim_inl,Sum.elim_inr]
    rfl
  dsimp only
  rw [h]
  rfl

end Constructions.FlockTyped.Zerocheck
