import verity.protocols.Message

/-! Words on the wire: numbers as fixed-width bits, low bit first, a message as words of one width, and
    what is read back of it. Sampled items opened by three words each. A family of k messages, and one
    more after it. -/
set_option autoImplicit false
namespace Constructions.Common
open Rounds

/-- A number as w bits, low bit first. -/
def word (w n : Nat) : Message := (List.range w).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
/-- A message of words of w bits each. -/
def enc (w : Nat) (ws : List Nat) : Message := ws.flatMap (word w)
def decN (w : Nat) : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take w) :: decN w f (m.drop w)
/-- The words of a message, w bits each; a last short word is read as it is. -/
def dec (w : Nat) (m : Message) : List Nat := decN w m.length m

/-- The words of the messages of a run, message i's of w i bits each. -/
def decs (w : Nat → Nat) (ms : List Message) : List (List Nat) := ms.mapIdx fun i m => dec (w i) m

theorem length_word (w n : Nat) : (word w n).length = w := by simp [word]

theorem take_word (w n : Nat) (m : Message) : (word w n ++ m).take w = word w n :=
  List.take_left' (length_word w n)

theorem drop_word (w n : Nat) (m : Message) : (word w n ++ m).drop w = m :=
  List.drop_left' (length_word w n)

/-- A word holds the number's low bits. -/
theorem unword_mod : ∀ w n : Nat, unword (word w n) = n % 2^w
  | 0, n => by simp [word,unword,Nat.mod_one]
  | w+1, n => by
    have tail : word (w+1) n = n.testBit 0 :: word w (n/2) := by
      simp [word,List.range_succ_eq_map,Function.comp_def,Nat.testBit_succ]
    have low : (n.testBit 0).toNat = n % 2 := by
      rw [Nat.testBit_zero]; rcases Nat.mod_two_eq_zero_or_one n with h | h <;> simp [h]
    rw [tail]
    show 2 * unword (word w (n/2)) + (n.testBit 0).toNat = _
    rw [unword_mod w,low,Nat.pow_succ,Nat.mul_comm (2^w),Nat.mod_mul]
    omega

/-- A number below 2^w is read back from its word. -/
theorem unword_word {w n : Nat} (lt : n < 2^w) : unword (word w n) = n := by
  rw [unword_mod,Nat.mod_eq_of_lt lt]

theorem length_enc (w : Nat) (ws : List Nat) : (enc w ws).length = w * ws.length := by
  induction ws with
  | nil => rfl
  | cons x ws ih =>
    show (word w x ++ enc w ws).length = _
    rw [List.length_append,length_word,ih,List.length_cons,Nat.mul_succ,Nat.add_comm]

private theorem decN_enc {w : Nat} (pos : 0 < w) : ∀ (ws : List Nat) (f : Nat), ws.length ≤ f →
    decN w f (enc w ws) = ws.map (· % 2^w)
  | [], f, _ => by cases f <;> rfl
  | x :: ws, f+1, le => by
    have e : enc w (x :: ws) = word w x ++ enc w ws := rfl
    obtain ⟨b,bs,cons⟩ := List.exists_cons_of_ne_nil (l := word w x ++ enc w ws) fun h => by
      have := congrArg List.length h
      simp [length_word] at this
      omega
    have step : decN w (f+1) (b :: bs) = unword ((b :: bs).take w) :: decN w f ((b :: bs).drop w) := rfl
    rw [e,cons,step,← cons,take_word,drop_word,unword_mod,decN_enc pos ws f (by simpa using le)]
    rfl

/-- A message is read back as its words' low bits. -/
theorem dec_enc_mod {w : Nat} (pos : 0 < w) (ws : List Nat) : dec w (enc w ws) = ws.map (· % 2^w) :=
  decN_enc pos ws _ (by rw [length_enc]; exact Nat.le_mul_of_pos_left _ pos)

/-- **A message of words below 2^w is read back as sent.** -/
theorem dec_enc {w : Nat} (pos : 0 < w) {ws : List Nat} (small : ∀ x ∈ ws, x < 2^w) : dec w (enc w ws) = ws := by
  rw [dec_enc_mod pos,List.map_congr_left fun x m => Nat.mod_eq_of_lt (small x m)]
  exact List.map_id _

/-- A message of one word is read back as sent. -/
theorem dec_word {w n : Nat} (pos : 0 < w) (lt : n < 2^w) : dec w (word w n) = [n] := by
  have e : word w n = enc w [n] := (List.append_nil _).symm
  rw [e]
  exact dec_enc pos (by simpa using lt)

/-- The first word of a message of one word, at any width. -/
theorem head_dec_word (w n : Nat) : (dec w (word w n)).headD 0 = unword (word w n) := by
  rcases Nat.eq_zero_or_pos w with rfl | pos
  · rfl
  · have e : word w n = enc w [n] := (List.append_nil _).symm
    rw [unword_mod,e,dec_enc_mod pos]
    rfl

/-- The bits (N − 1).log2 + 1 hold every number below N. -/
theorem le_two_pow_log2 (N : Nat) : N ≤ 2^((N-1).log2 + 1) := by
  have := Nat.lt_log2_self (n := N-1)
  omega

/-! A sequence of messages of which each may be absent. -/

variable {A : Type}

/-- All are there: read together, they are the messages. -/
theorem mapM_map_some : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_map_some l]

/-- Read together, all are there. -/
theorem eq_map_some : ∀ {l : List (Option A)} {xs : List A}, l.mapM id = some xs → l = xs.map some
  | [], xs, h => by cases xs <;> simp_all
  | none :: l, xs, h => by simp at h
  | some a :: l, xs, h => by
    cases e : l.mapM id with
    | none => simp [e] at h
    | some ys =>
      simp [e] at h
      subst h
      simp [eq_map_some e]

/-! Sampled items, each opened by three words, in the sample's order. -/

/-- Every item has its three words, they pass its check, and no word is left over. -/
def eachOpened (check : A → Nat → Nat → Nat → Bool) : List A → List Nat → Bool
  | [], [] => true
  | i :: is, a :: b :: c :: ws => check i a b c && eachOpened check is ws
  | _, _ => false

/-- An item's three words, at the first place the sample holds it. -/
def openingOf [DecidableEq A] : List A → List Nat → A → Option (Nat × Nat × Nat)
  | i' :: is, a :: b :: c :: ws, i => if i' = i then some (a,b,c) else openingOf is ws i
  | _, _, _ => none

/-- **Every sampled item's check held**, on its own three words. -/
theorem eachOpened_checks [DecidableEq A] {check : A → Nat → Nat → Nat → Bool} : ∀ {is : List A} {ws : List Nat},
    eachOpened check is ws = true → ∀ i ∈ is, ∃ a b c, openingOf is ws i = some (a,b,c) ∧ check i a b c = true ∧
      a ∈ ws ∧ b ∈ ws
  | i' :: is, a :: b :: c :: ws, ok, i, mem => by
    simp only [eachOpened,Bool.and_eq_true] at ok
    by_cases e : i' = i
    · subst e
      exact ⟨a,b,c,by simp [openingOf],ok.1,by simp,by simp⟩
    · obtain ⟨a',b',c',at_,holds,ma,mb⟩ := eachOpened_checks ok.2 i ((List.mem_cons.mp mem).resolve_left (Ne.symm e))
      exact ⟨a',b',c',by simp [openingOf,e,at_],holds,by simp [ma],by simp [mb]⟩
  | _ :: _, [], ok, _, _ | _ :: _, [_], ok, _, _ | _ :: _, [_,_], ok, _, _ => by simp [eachOpened] at ok

/-! A family of k values, and one more after it. -/

/-- The family x, then a. -/
def snoc {k : Nat} (x : Fin k → A) (a : A) : Fin (k+1) → A := fun j => if h : j.val < k then x ⟨j.val,h⟩ else a

theorem ofFn_snoc {k : Nat} (x : Fin k → A) (a : A) : List.ofFn (snoc x a) = List.ofFn x ++ [a] := by
  rw [List.ofFn_succ_last]
  simp [snoc]

/-- A step's scope, in which the wire after the k earlier ones is the step's own, holds x, then a. -/
theorem elim_snoc {X : Type} {k : Nat} (x : X → A) (w : Fin k → X) (a : A) :
    ((Sum.elim x fun _ : Unit => a) ∘ fun j : Fin (k+1) =>
      if h : j.val < k then Sum.inl (w ⟨j.val,h⟩) else Sum.inr ()) = snoc (x ∘ w) a := by
  funext j
  simp only [snoc,Function.comp]
  split <;> rfl

end Constructions.Common
