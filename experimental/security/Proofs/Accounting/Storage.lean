module

public import security.Definitions.Protocols.PoUS
public import security.Definitions.Complexity

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Storage
open PoUS

/- Fix the state immediately before a fresh address is chosen. For each
   address, predict gives the byte or word the device would return. Fix any
   response coins as well. If outside help varies with the address, the
   complete response rule must be available from the charged information.
   Timing failures and refusals may only reduce pass. -/
variable {n q e : Nat}
private def repair (predict : Fin n → Fin q) : Nat → Nat → Fin n → Fin q
  | 0, _ => predict
  | e+1, code =>
    let digit := code % (n*q+1)
    if digit = 0 then predict else
    let rest := repair predict e (code / (n*q+1))
    fun i =>
      if (digit-1) / q = i.val then
        if h : (digit-1) % q < q then ⟨_,h⟩ else rest i
      else rest i

/-- At most e corrections. Each digit encodes one address and its
    replacement word, with zero marking the end of a shorter list. -/
def recover (predict : Fin n → Fin q) (code : Fin ((n*q+1)^e)) : Fin n → Fin q :=
  repair predict e code.val

private theorem supply (predict store : Fin n → Fin q) (missed : List (Fin n))
    (small : missed.length ≤ e) :
    ∃ code : Fin ((n*q+1)^e), ∀ i, recover (e := e) predict code i =
      if i ∈ missed then store i else predict i := by
  induction missed generalizing e with
  | nil =>
    refine ⟨⟨0,Nat.pow_pos (by omega)⟩,fun i => ?_⟩
    cases e <;> simp [recover,repair]
  | cons j rest ih =>
    cases e with
    | zero => simp at small
    | succ e =>
      obtain ⟨tail,ht⟩ := ih (e := e) (by simpa using small)
      let base := n*q+1
      let digit := j.val*q + (store j).val + 1
      have qpos : 0 < q := Nat.zero_lt_of_lt (store j).isLt
      have d : digit < base := by
        have h := Nat.mul_le_mul_right q j.isLt
        rw [Nat.succ_mul] at h
        unfold digit base
        omega
      have pos : 0 < base := by omega
      refine ⟨⟨base * tail.val + digit,?_⟩,fun i => ?_⟩
      · rw [Nat.pow_succ,Nat.mul_comm _ (n*q+1)]
        exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left d _) (by
          rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left base tail.isLt)
      · change repair predict (e+1) (base * tail.val + digit) i = _
        have addr : (digit-1) / q = j.val := by
          simp [digit,Nat.mul_comm j.val q,Nat.mul_add_div qpos,Nat.div_eq_of_lt (store j).isLt]
        have value : (digit-1) % q = (store j).val := by
          simp [digit,Nat.mul_comm j.val q,Nat.mod_eq_of_lt (store j).isLt]
        have nonzero : digit ≠ 0 := by unfold digit; omega
        have good : (digit-1) % q < q := by rw [value]; exact (store j).isLt
        specialize ht i
        change repair predict e tail.val i = _ at ht
        rw [repair]
        simp only [show n*q+1 = base from rfl,Nat.mul_add_mod,Nat.mod_eq_of_lt d,
          ite_eq_right nonzero,Nat.mul_add_div pos,Nat.div_eq_of_lt d,Nat.add_zero,
          addr,dite_eq_left good,List.mem_cons]
        by_cases hi : i = j
        · subst i
          simp [value]
        · simpa [hi,show j.val ≠ i.val from fun eq => hi (Fin.ext eq.symm)] using ht

private theorem counts (pass : Fin n → Bool) (is : List (Fin n)) :
    is.countP pass + (is.filter fun i => !(pass i)).length = is.length := by
  induction is with
  | nil => rfl
  | cons i is ih => cases h : pass i <;> simp [h] <;> omega

/-- Under a uniform single-index audit the success fraction is the
    count divided by n. Passing at least n-e addresses leaves at most
    (n*q+1)^e possible stores for one fixed predictor. -/
theorem correction (predict store : Fin n → Fin q) (pass : Fin n → Bool)
    (sound : ∀ i, pass i = true → predict i = store i)
    (often : n ≤ (List.finRange n).countP pass + e) :
    ∃ code : Fin ((n*q+1)^e), recover (e := e) predict code = store := by
  let missed := (List.finRange n).filter (fun i => !(pass i))
  have small : missed.length ≤ e := by
    have h := counts pass (List.finRange n)
    rw [List.length_finRange] at h
    unfold missed
    omega
  obtain ⟨code,h⟩ := supply predict store missed small
  refine ⟨code,funext fun i => ?_⟩
  rw [h]
  cases hp : pass i <;> simp [missed,hp,sound]

/-- Across high-agreement histories a single recovery rule suffices.
    Charge both the information used to predict and the corrections.
    The correction code has at most (n*q+1)^e possibilities. -/
theorem recovery {W A : Type} (seen : W → A) (predict store : W → Fin n → Fin q)
    (pass : W → Fin n → Bool) (fixed : seen ⟶[∞,0] predict)
    (sound : ∀ w i, pass w i = true → predict w i = store w i)
    (often : ∀ w, n ≤ (List.finRange n).countP (pass w) + e) :
    ∃ code : W → Fin ((n*q+1)^e), (fun w => (seen w,code w)) ⟶[∞,0] store := by
  have h := fun w => correction (predict w) (store w) (pass w) (sound w) (often w)
  refine ⟨fun w => (h w).choose,?_⟩
  intro u v eq
  obtain ⟨a,b⟩ := Prod.mk.inj eq
  have congruent (x y : Fin n → Fin q) (s t : Fin ((n*q+1)^e))
      (hx : x = y) (hs : s = t) : recover (e := e) x s = recover (e := e) y t := by rw [hx,hs]
  exact (h u).choose_spec.symm.trans ((congruent _ _ _ _ (fixed a) b).trans (h v).choose_spec)

/-- Count all fresh addresses after every history, including refusals.
    The history list may have repetitions. At most n-(e+1) addresses
    pass for a low-agreement history. A high one may pass all n. -/
theorem one_read {H : Type} (histories : List H) (pass : H → Fin n → Bool) (e : Nat) :
    (histories.flatMap fun h => (List.finRange n).map (Prod.mk h)).countP
      (fun w => pass w.1 w.2) ≤
      (n-(e+1)) * histories.length + (e+1) * histories.countP (high e ∘ pass) := by
  induction histories with
  | nil => simp
  | cons h hs ih =>
    have hi := List.countP_le_length (l := List.finRange n) (p := pass h)
    rw [List.length_finRange] at hi
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.length_cons,
      List.countP_cons,Nat.mul_succ,Function.comp_def] at ih ⊢
    unfold high at *
    change List.countP (pass h) (List.finRange n) + _ ≤ _
    split <;> simp_all only [decide_eq_true_eq,Nat.add_zero,Nat.mul_succ] <;> omega

end Verity.Storage
