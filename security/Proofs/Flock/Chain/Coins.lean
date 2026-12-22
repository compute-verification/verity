import Definitions.Core.Game.Tape
import Proofs.Core.Game.Runs
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Logic.Equiv.Prod
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp

/-!
# A game's coins as one type, the same for every prover

`Verity.Security.KnowledgeSound` (`experimental/security/Definitions/Argument.lean`) reruns a prover on
coins it chooses, so its coins are one type fixed before the prover, and a run is a function of the
prover and the coins. A deployed `Game` draws its coins inside the tree, after the prover's messages.

* `Coins g`: a value at every coin and the coins after every value and after every message. It does
  not depend on the prover.
* `play g s c`: the run of the strategy `s` on the coins `c`.
* `embed`: a play's tape (`Game.Tape`, the coins one strategy reaches) as coins, `play_embed`.
* `mean`: the uniform average over a finite type. `expect_eq_mean` and `expectN_eq_mean`: the game's
  expectation and `K` independent runs are the uniform averages over tapes.
* `Game.All`: a fact of every output a game can reach, which every play has (`All.play`).
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Game

variable {α β : Type}

/-- **The coins of every play of `g`**: at each coin a value and the coins after every value, and at
each message the coins after every message. -/
def Coins : Game α → Type
  | .ret _ => Unit
  | .send M k => (m : M) → Coins (k m)
  | @Game.coin _ C _ _ k => C × ((c : C) → Coins (k c))

/-- **The run of a strategy on coins.** -/
def play : (g : Game α) → Strategy g → Coins g → α
  | .ret a, _, _ => a
  | .send _ k, s, c => play (k s.1) s.2 (c s.1)
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    play (k c'.1) (s c'.1) (c'.2 c'.1)

/-- Some coins of every game. -/
noncomputable def Coins.arb : (g : Game α) → Coins g
  | .ret _ => ()
  | .send _ k => fun m => Coins.arb (k m)
  | @Game.coin _ C _ _ k => (Classical.arbitrary C, fun c => Coins.arb (k c))

open Classical in
/-- **A play's tape as coins**: the tape's values on the strategy's messages, any coins off them. -/
noncomputable def embed : (g : Game α) → (s : Strategy g) → Tape g s → Coins g
  | .ret _, _, _ => ()
  | .send _ k, s, t => fun m =>
      if h : m = s.1 then cast (congrArg (fun x => Coins (k x)) h.symm) (embed (k s.1) s.2 t)
      else Coins.arb (k m)
  | @Game.coin _ C _ _ k, s, t =>
    let t' : C × ((x : C) → Tape (k x) (s x)) := t
    (t'.1, fun c => embed (k c) (s c) (t'.2 c))

theorem play_embed : ∀ (g : Game α) (s : Strategy g) (t : Tape g s), play g s (embed g s t) = Tape.out g s t
  | .ret _, _, _ => rfl
  | .send _ k, s, t => by
      simp only [play, embed, ↓reduceDIte, cast_eq]
      exact play_embed (k s.1) s.2 t
  | @Game.coin _ C _ _ k, s, t => play_embed (k t.1) (s t.1) (t.2 t.1)

/-- Some tape of every play. -/
noncomputable def Tape.arb : (g : Game α) → (s : Strategy g) → Tape g s
  | .ret _, _ => ()
  | .send _ k, s => Tape.arb (k s.1) s.2
  | @Game.coin _ C _ _ k, s => (Classical.arbitrary C, fun c => Tape.arb (k c) (s c))

noncomputable instance (g : Game α) (s : Strategy g) : Nonempty (Tape g s) := ⟨Tape.arb g s⟩

/-! ## Uniform averages -/

/-- The uniform average over a finite type. -/
noncomputable def mean {T : Type} [Fintype T] (f : T → ℝ) : ℝ := (∑ t, f t) / Fintype.card T

theorem mean_congr {T : Type} [Fintype T] {f h : T → ℝ} (e : ∀ t, f t = h t) : mean f = mean h := by
  unfold mean; simp only [e]

theorem mean_le {T : Type} [Fintype T] {f h : T → ℝ} (e : ∀ t, f t ≤ h t) : mean f ≤ mean h := by
  unfold mean
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun t _ => e t) (Nat.cast_nonneg _)

theorem mean_equiv {T U : Type} [Fintype T] [Fintype U] (e : T ≃ U) (f : U → ℝ) :
    mean (fun t => f (e t)) = mean f := by
  unfold mean
  rw [Fintype.card_congr e, Fintype.sum_equiv e (fun t => f (e t)) f fun _ => rfl]

theorem mean_prod {T U : Type} [Fintype T] [Fintype U] (f : T × U → ℝ) :
    mean f = mean fun t => mean fun u => f (t, u) := by
  unfold mean
  rw [Fintype.sum_prod_type, Fintype.card_prod, Nat.cast_mul, ← Finset.sum_div, div_div, mul_comm]

theorem mean_prod_right {T U : Type} [Fintype T] [Fintype U] (f : T × U → ℝ) :
    mean f = mean fun u => mean fun t => f (t, u) := by
  rw [← mean_equiv (Equiv.prodComm U T) f, mean_prod]
  rfl

/-- **A coordinate of a uniform function is uniform.** -/
theorem mean_apply {ι : Type} [Fintype ι] [DecidableEq ι] {T : ι → Type} [∀ i, Fintype (T i)]
    [∀ i, Nonempty (T i)] (i : ι) (f : T i → ℝ) :
    mean (fun h : (j : ι) → T j => f (h i)) = mean f := by
  rw [← mean_equiv (Equiv.piSplitAt i T).symm, mean_prod]
  simp only [Equiv.piSplitAt_symm_apply, ↓reduceDIte]
  unfold mean
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hpos : (0 : ℝ) < Fintype.card ((j : { j // j ≠ i }) → T j) := by
    exact_mod_cast Fintype.card_pos
  congr 1
  refine Finset.sum_congr rfl fun x _ => ?_
  field_simp

theorem mean_pair {C : Type} [Fintype C] [DecidableEq C] {T : C → Type} [∀ c, Fintype (T c)]
    [∀ c, Nonempty (T c)] (φ : (c : C) → T c → ℝ) :
    mean (fun t : C × ((c : C) → T c) => φ t.1 (t.2 t.1)) = (∑ c, mean (φ c)) / Fintype.card C := by
  rw [mean_prod]
  unfold mean
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  exact mean_apply c (φ c)

/-- **A game's expectation is the uniform average over its tapes.** -/
theorem expect_eq_mean (f : α → ℝ) : ∀ (g : Game α) (s : Strategy g),
    expect f g s = mean fun t : Tape g s => f (Tape.out g s t)
  | .ret a, _ => by simp [expect, mean, Tape.out]
  | .send _ k, s => expect_eq_mean f (k s.1) s.2
  | @Game.coin _ C iF _ k, s => by
      classical
      let _ : ∀ c, Fintype (Tape (k c) (s c)) := fun c => Tape.instFintype (k c) (s c)
      have _ : ∀ c, Nonempty (Tape (k c) (s c)) := fun c => ⟨Tape.arb (k c) (s c)⟩
      show (∑ c : C, expect f (k c) (s c)) / Fintype.card C = _
      rw [Finset.sum_congr rfl fun c _ => expect_eq_mean f (k c) (s c)]
      refine (mean_pair (T := fun c => Tape (k c) (s c)) fun c t => f (Tape.out (k c) (s c) t)).symm.trans ?_
      congr 1

/-- **`K` independent runs are `K` independent uniform tapes**, read in order. -/
theorem expectN_eq_mean (g : Game α) (s : Strategy g) : ∀ (K : ℕ) (F : List α → ℝ),
    expectN g s K F = mean fun ts : Fin K → Tape g s => F (List.ofFn fun i => Tape.out g s (ts i))
  | 0, F => by simp [expectN, mean]
  | K + 1, F => by
      rw [expectN, expect_eq_mean]
      simp only [expectN_eq_mean g s K]
      rw [← mean_equiv (Fin.consEquiv fun _ => Tape g s), mean_prod]
      refine mean_congr fun t => mean_congr fun ts => ?_
      simp [Fin.consEquiv, List.ofFn_succ]

theorem ind_le_ind {α β : Type} {p : α → Prop} {q : β → Prop} {a : α} {b : β} (h : p a → q b) :
    ind p a ≤ ind q b := by
  classical
  unfold ind
  by_cases hp : p a
  · simp [hp, h hp]
  · simp only [hp, ite_false]; split_ifs <;> norm_num

/-! ## Facts of every output -/

/-- `p` holds of every output `g` can reach. -/
def Game.All (p : α → Prop) : Game α → Prop
  | .ret a => p a
  | .send _ k => ∀ m, Game.All p (k m)
  | @Game.coin _ _ _ _ next => ∀ c, Game.All p (next c)

theorem Game.All.bind {p : β → Prop} {f : α → Game β} (hf : ∀ a, Game.All p (f a)) :
    ∀ g : Game α, Game.All p (g.bind f)
  | .ret a => hf a
  | .send _ k => fun m => Game.All.bind hf (k m)
  | @Game.coin _ _ _ _ k => fun c => Game.All.bind hf (k c)

theorem Game.All.play {p : α → Prop} : ∀ {g : Game α}, Game.All p g → ∀ (s : Strategy g) (c : Coins g),
    p (FlockChain.play g s c)
  | .ret _, h, _, _ => h
  | .send _ _, h, s, c => Game.All.play (h s.1) s.2 (c s.1)
  | @Game.coin _ C _ _ k, h, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    Game.All.play (h c'.1) (s c'.1) (c'.2 c'.1)

end FlockChain
