import security.Proofs.Protocols.Memory
import security.Proofs.Accounting.Count
import security.Definitions.Protocols.PoUS

/-! Corrections counted as sets. A store with at most e missed addresses
    is its prediction with at most e words replaced. Which words are
    replaced is one choice among the subsets, not one address per miss. -/
set_option autoImplicit false
namespace Verity.Storage
open Accounting PoUS
variable {n q : Nat} {W : Type}

/-- Ways to replace at most e of n words over q values: the sum over k ≤ e
    of the k-subsets times q^k. -/
def patches (q : Nat) : Nat → Nat → Nat
  | 0, _ => 1
  | n+1, 0 => patches q n 0
  | n+1, e+1 => patches q n (e+1) + q * patches q n e

theorem patches_zero (q n : Nat) : patches q n 0 = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [patches,ih]

/-- The words a patch replaces. -/
def changed (f : Fin n → Option (Fin q)) : Nat :=
  (List.finRange n).countP fun i => (f i).isSome

private theorem changed_succ (f : Fin (n+1) → Option (Fin q)) :
    changed f = (if (f 0).isSome then 1 else 0) + changed fun i => f i.succ := by
  simp only [changed,List.finRange_succ,List.countP_cons,List.countP_map,Function.comp_def]
  omega

private theorem either {A : Type} {E : W → Prop} {f : W → A} {a b : Nat} (split : W → Prop)
    (yes : possibilities (fun w => E w ∧ split w) f a)
    (no : possibilities (fun w => E w ∧ ¬split w) f b) : possibilities E f (a+b) := by
  classical
  obtain ⟨xs,hx,inX⟩ := yes
  obtain ⟨ys,hy,inY⟩ := no
  refine ⟨xs ++ ys,by simp; omega,fun w ok => List.mem_append.mpr ?_⟩
  by_cases h : split w
  · exact .inl (inX w ⟨ok,h⟩)
  · exact .inr (inY w ⟨ok,h⟩)

/-- Patches with at most e replaced words number at most `patches q n e`. -/
theorem patched (E : W → Prop) (e : Nat) (g : W → Fin n → Option (Fin q))
    (few : ∀ w, E w → changed (g w) ≤ e) : possibilities E g (patches q n e) := by
  induction n generalizing e E with
  | zero =>
    exact ⟨[fun i => i.elim0],by simp [patches],fun w _ =>
      List.mem_singleton.mpr (funext fun i => i.elim0)⟩
  | succ n ih =>
    have kept (e' : Nat) (F : W → Prop) (sub : ∀ w, F w → E w ∧ g w 0 = none)
        (small : ∀ w, F w → changed (g w) ≤ e') : possibilities F g (patches q n e') := by
      refine (ih F e' (fun w i => g w i.succ) fun w ok => ?_).map (fun t => Fin.cases none t) ?_
      · have := small w ok
        rw [changed_succ] at this
        omega
      · intro w ok
        funext i
        cases i using Fin.cases with
        | zero => exact (sub w ok).2
        | succ i => rfl
    cases e with
    | zero =>
      refine kept 0 E (fun w ok => ⟨ok,?_⟩) few
      have := few w ok
      rw [changed_succ] at this
      cases h : g w 0 with
      | none => rfl
      | some _ => simp [h] at this
    | succ e =>
      rw [patches]
      refine either (fun w => g w 0 = none) (kept (e+1) _ (fun _ ok => ok) fun w ok => few w ok.1) ?_
      have values : possibilities (fun w => E w ∧ ¬g w 0 = none) (fun w => g w 0) q :=
        ⟨(List.finRange q).map some,by simp,fun w ok => by
          cases h : g w 0 with
          | none => exact (ok.2 h).elim
          | some v =>
            change g w 0 ∈ _
            rw [h]
            exact List.mem_map_of_mem (List.mem_finRange v)⟩
      refine values.by_choice fun first _ => ?_
      cases first with
      | none => exact ⟨[],Nat.zero_le _,fun w ok => (ok.1.2 ok.2).elim⟩
      | some v =>
        refine (ih _ e (fun w i => g w i.succ) fun w ok => ?_).map (fun t => Fin.cases (some v) t) ?_
        · have := few w ok.1.1
          rw [changed_succ,ok.2] at this
          simp at this
          omega
        · intro w ok
          funext i
          cases i using Fin.cases with
          | zero => exact ok.2
          | succ i => rfl

variable {X K : Type} {N : Nat}

/-- Stores that pass at all but e addresses, for one predictor fixed by
    N observations: at most N times the patches. -/
theorem space_patched (worlds : List ((Fin n → Fin q) × X)) (unique : worlds.Nodup)
    (seen : (Fin n → Fin q) × X → K) (predict : K → Fin n → Fin q)
    (pass : (Fin n → Fin q) × X → Fin n → Bool) (e : Nat)
    (sound : Reads Prod.fst (predict ∘ seen) pass)
    (limit : possibilities (fun w => high e (pass w) = true) seen N)
    (target : ∀ u v, high e (pass u) = true → high e (pass v) = true →
      seen u = seen v → u.1 = v.1 → u.2 = v.2) :
    worlds.countP (high e ∘ pass) ≤ N * patches q n e := by
  let good := fun w => high e (pass w) = true
  let code := fun (w : (Fin n → Fin q) × X) (i : Fin n) => if pass w i then none else some (w.1 i)
  have few (w) (ok : good w) : changed (code w) ≤ e := by
    have total := List.length_eq_countP_add_countP (pass w) (l := List.finRange n)
    have misses : changed (code w) = (List.finRange n).countP fun i => !pass w i := by
      unfold changed
      congr 1
      funext i
      cases h : pass w i <;> simp [code,h]
    have often : n ≤ (List.finRange n).countP (pass w) + e := of_decide_eq_true ok
    rw [List.length_finRange] at total
    rw [misses]
    have form : (fun i => !pass w i) = fun i => decide (¬pass w i = true) := by
      funext i
      cases pass w i <;> rfl
    rw [form]
    omega
  rw [← hits.count worlds (high e ∘ pass) (event := good) (fun _ => Iff.rfl)]
  apply memory worlds unique limit (patched good e code few) (fun w => predict (seen w))
    (fun _ _ _ _ eq => congrArg predict eq) _ target
  intro u v _ _ same extra
  funext i
  have at_ := congrFun extra i
  have table := congrFun same i
  cases hu : pass u i <;> cases hv : pass v i <;> simp [code,hu,hv] at at_
  · exact at_
  · exact (sound u i hu).symm.trans (table.trans (sound v i hv))

end Verity.Storage
