import Proofs.Constructions.Flock.Direct.Mirror
import Proofs.Constructions.Flock.Direct.Zerocheck

/-!
# Holding undoes sending

`Undoes h send n k R Q`: what the sumchecks' completeness reads of a way of sending (`Prover.Sends`) and a way of
holding (`Verifier.Held`). A number sent, then held, reads as itself (`R`), each operation on held numbers reads as the
field's, and an equation between two that read alike ties, leaving constraints that hold (`Q`). So every claim the
verifier holds on the proof as sent reads as the clear verifier's on the proof itself (`valueC`, `zerocheckClaimAt`,
`lincheckClaimAt`, `partials`). `clear_undoes`: sending numbers as they are.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock
open Verity.Flock.Argument
open Verity.Flock.Argument.Verifier (Held Slot Tie)
open FlockSoundness.Discharge.Composed.Zerocheck (get_map_range lagrange_size nodesL_size combWeights_size)

/-- The slots of `n` zerocheck rounds and `k` lincheck rounds. -/
def Within (n k : ℕ) : Slot → Prop
  | .ab i | .c i | .zPartial i => i < 64
  | .zerocheck j t => j < n ∧ t < 2
  | .lincheck j t => j < k ∧ t < 2
  | .finalA | .finalB | .finalC => True

/-- **Holding undoes sending**, at the slots of `n` zerocheck and `k` lincheck rounds. -/
structure Undoes {A : Type} [Inhabited A] (h : Held A) (send : Prover.Sends) (n k : ℕ) (R : A → F128 → Prop)
    (Q : Array (String × A) → Prop) : Prop where
  one : ∀ s x, Within n k s → R (h.one (send.one s x) s) x
  row : ∀ s xs ws, (∀ i < 64, Within n k (s i)) → ws.size = 64 →
    R (h.combine ws (h.row (send.row s xs) s)) (dot ws xs)
  /-- Two rows added entry by entry. -/
  rows : ∀ s s' xs xs' ws, (∀ i < 64, Within n k (s i)) → (∀ i < 64, Within n k (s' i)) → ws.size = 64 →
    R (h.combine ws ((Array.range 64).map fun i => h.add (h.row (send.row s xs) s)[i]! (h.row (send.row s' xs') s')[i]!))
      (dot ws ((Array.range 64).map fun i => xs[i]! + xs'[i]!))
  add : ∀ {a b x y}, R a x → R b y → R (h.add a b) (x + y)
  times : ∀ {a x} r, R a x → R (h.times a r) (x * r)
  shift : ∀ {a x} r, R a x → R (h.shift a r) (x + r)
  product : ∀ a b, R (h.product (send.one .finalA a) (send.one .finalB b)) (a * b)
  tie : ∀ {a b x} (e : Tie), R a x → R b x → ∃ cons, h.tie e a b = .ok cons ∧ Q cons
  append : ∀ {c c'}, Q c → Q c' → Q (c ++ c')

theorem clear_undoes (n k : ℕ) : Undoes Verifier.clear Prover.clear n k Eq (· = #[]) where
  one _ _ _ := rfl
  row _ _ _ _ _ := rfl
  rows _ _ _ _ _ _ _ _ := rfl
  add h h' := by rw [h, h']
  times _ h := by rw [h]
  shift _ h := by rw [h]
  product _ _ := rfl
  tie e h h' := ⟨#[], tie_ok e (h.trans h'.symm), rfl⟩
  append h h' := by rw [h, h']; rfl

/-! ## The proof as sent -/

/-- `n` rounds' messages as sent. -/
def sentRounds (send : Prover.Sends) (slot : ℕ → ℕ → Slot) (n : ℕ) (g : Array (F128 × F128)) : Array (F128 × F128) :=
  (Array.range n).map fun i => (send.one (slot i 0) g[i]!.1, send.one (slot i 1) g[i]!.2)

def sentZerocheck (send : Prover.Sends) (n : ℕ) (p : ZerocheckProof) : ZerocheckProof :=
  ⟨send.row .ab p.round1ab, send.row .c p.round1c, sentRounds send .zerocheck n p.rounds, send.one .finalA p.finalA,
    send.one .finalB p.finalB, send.one .finalC p.finalC⟩

def sentLincheck (send : Prover.Sends) (k : ℕ) (p : LincheckProof) : LincheckProof :=
  ⟨sentRounds send .lincheck k p.rounds, send.row .zPartial p.zPartial⟩

theorem array_ext! {α : Type} [Inhabited α] {a b : Array α} (hs : a.size = b.size)
    (h : ∀ i < a.size, a[i]! = b[i]!) : a = b := by
  refine Array.ext hs fun i h₁ h₂ => ?_
  have := h i h₁
  rwa [getElem!_pos a i h₁, getElem!_pos b i h₂] at this

theorem sentRounds_get (send : Prover.Sends) (slot : ℕ → ℕ → Slot) (g : Array (F128 × F128)) {n i : ℕ} (hi : i < n) :
    (sentRounds send slot n g)[i]! = (send.one (slot i 0) g[i]!.1, send.one (slot i 1) g[i]!.2) := by
  rw [sentRounds, getElem!_pos _ i (by simpa using hi)]
  simp

/-! ## The claims read as the clear verifier's -/

namespace Undoes

variable {A : Type} [Inhabited A] {h : Held A} {send : Prover.Sends} {n k : ℕ} {R : A → F128 → Prop}
  {Q : Array (String × A) → Prop} (U : Undoes h send n k R Q) {P P₀ : _root_.Flock.Proof}
include U

theorem valueC (hs : P.zerocheck = sentZerocheck send n P₀.zerocheck) (z : F128) :
    R (Verifier.valueC h P z) (dot (lagrange nodesL den6Inv z) P₀.zerocheck.round1c) := by
  unfold Verifier.valueC
  rw [hs]
  exact U.row _ _ _ (fun _ hi => hi) (by rw [lagrange_size, nodesL_size])

theorem finalC (hs : P.zerocheck = sentZerocheck send n P₀.zerocheck) :
    R (Verifier.finalC h P) P₀.zerocheck.finalC := by
  unfold Verifier.finalC
  rw [hs]
  exact U.one _ _ trivial

theorem finalAB (hs : P.zerocheck = sentZerocheck send n P₀.zerocheck) :
    R (h.product P.zerocheck.finalA P.zerocheck.finalB) (P₀.zerocheck.finalA * P₀.zerocheck.finalB) := by
  rw [hs]
  exact U.product _ _

theorem partials (hs : P.lincheck = sentLincheck send k P₀.lincheck) {ws : Array F128} (hw : ws.size = 64) :
    R (h.combine ws (Verifier.partials h P)) (dot ws P₀.lincheck.zPartial) := by
  unfold Verifier.partials
  rw [hs]
  exact U.row _ _ _ (fun _ hi => hi) hw

theorem zerocheckClaimAt (hs : P.zerocheck = sentZerocheck send n P₀.zerocheck) (r : Array F128) (ρ : ℕ → F128)
    (z : F128) : R (claimAt (Verifier.zerocheckRounds h) r P ρ (Verifier.zerocheckClaim h P z) n)
      (claimAt (Verifier.zerocheckRounds Verifier.clear) r P₀ ρ (Verifier.zerocheckClaim Verifier.clear P₀ z) n) := by
  suffices ∀ i ≤ n, R (claimAt (Verifier.zerocheckRounds h) r P ρ (Verifier.zerocheckClaim h P z) i)
      (claimAt (Verifier.zerocheckRounds Verifier.clear) r P₀ ρ (Verifier.zerocheckClaim Verifier.clear P₀ z) i) from
    this n le_rfl
  intro i
  induction i with
  | zero =>
    intro _
    refine U.add ?_ (U.valueC hs z)
    rw [hs]
    exact U.rows _ _ _ _ _ (fun _ hi => hi) (fun _ hi => hi) (combWeights_size z)
  | succ i ih =>
    intro hi
    have hg : (Verifier.zerocheckRounds h).message P i = _ :=
      (congrArg (fun q : ZerocheckProof => q.rounds[i]!) hs).trans (sentRounds_get send .zerocheck _ (by omega))
    rw [claimAt, claimAt, hg]
    have g₁ := U.one (.zerocheck i 0) P₀.zerocheck.rounds[i]!.1 ⟨by omega, by omega⟩
    have g₂ := U.one (.zerocheck i 1) P₀.zerocheck.rounds[i]!.2 ⟨by omega, by omega⟩
    exact U.add (U.add (U.times _ (U.times _ (U.add (ih (by omega)) (U.times _ g₁)))) (U.times _ g₁)) (U.times _ g₂)

theorem lincheckClaimAt (hs : P.lincheck = sentLincheck send k P₀.lincheck) (r : Array F128) (ρ : ℕ → F128) {x : A}
    {x₀ : F128} (hx : R x x₀) : R (claimAt (Verifier.lincheckRounds h) r P ρ x k)
      (claimAt (Verifier.lincheckRounds Verifier.clear) r P₀ ρ x₀ k) := by
  suffices ∀ i ≤ k, R (claimAt (Verifier.lincheckRounds h) r P ρ x i)
      (claimAt (Verifier.lincheckRounds Verifier.clear) r P₀ ρ x₀ i) from this k le_rfl
  intro i
  induction i with
  | zero => exact fun _ => hx
  | succ i ih =>
    intro hi
    have hg : (Verifier.lincheckRounds h).message P i = _ :=
      (congrArg (fun q : LincheckProof => q.rounds[i]!) hs).trans (sentRounds_get send .lincheck _ (by omega))
    rw [claimAt, claimAt, hg]
    have q₁ := U.one (.lincheck i 0) P₀.lincheck.rounds[i]!.1 ⟨by omega, by omega⟩
    have q₂ := U.one (.lincheck i 1) P₀.lincheck.rounds[i]!.2 ⟨by omega, by omega⟩
    have e₀ := U.add (ih (by omega)) q₁
    exact U.add (U.add (U.times _ q₂) (U.times _ (U.add (U.add e₀ q₁) q₂))) e₀

end Undoes

end FlockArgument.Direct
