module

public import evidence.Examples.Matrix.Memory

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Store

private theorem byWords {n w : Nat} (wide : 0 < w) {x y : Bits (n*w)}
    (agree : ∀ j : Fin n, word x j = word y j) : x = y := by
  funext i
  let j : Fin n := ⟨_, (Nat.div_lt_iff_lt_mul wide).mpr i.isLt⟩
  let k : Fin w := ⟨_, Nat.mod_lt i.val wide⟩
  have h := congrFun (agree j) k
  have eq : (⟨j.val*w+k.val, by
      exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left k.isLt _)
        (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right w j.isLt)⟩ : Fin (n*w)) = i := by
    apply Fin.ext
    change i.val / w * w + i.val % w = i.val
    rw [Nat.mul_comm, Nat.div_add_mod]
  unfold word at h
  rwa [eq] at h

private theorem eqBits {n : Nat} {x y : Bits n}
    (h : ((List.finRange n).all fun i => x i == y i) = true) : x = y :=
  funext fun i => eq_of_beq (List.all_eq_true.mp h i (List.mem_finRange _))

/-- A single passing opening identifies the four bytes at the selected
    position. Only their receipt has to agree with the earlier table. -/
theorem opened {a : Audit} {t : Clocks} {s : Bits 8} {passReceipts : Bits 146} {q : Bits 1}
    {v : Bits 32} (ok : checkPass a t s passReceipts q v = true) :
    v = (opening a.registered (plan s (position q))).get ∧
    word (n := 2) (w := 73) passReceipts (position q) =
      word (n := 2) (w := 73) (receipts a.registered s).get (position q) := by
  obtain ⟨earlier,later⟩ := Bool.and_eq_true_iff.mp ok
  have bytes : v = (opening a.registered (plan s (position q))).get := by
    apply byWords (n := 4) (w := 8) (by decide)
    intro j
    rw [opening, word_pack, get_ofFn]
    exact eqBits (List.all_eq_true.mp later j (List.mem_finRange _))
  refine ⟨bytes,?_⟩
  rw [bytes] at earlier
  rw [receipts, word_pack]
  exact eqBits (Bool.and_eq_true_iff.mp earlier).2

variable (a : Audit) (s : Bits 8) (passReceipts : Bits 146)
    (t : Bool → Clocks) (v : Bool → Bits 32)

/-- Two possible continuations of the same history before a fresh
    position bit. The opening and final clocks may depend on that bit. -/
theorem receipts_fixed (ok : ∀ b, checkPass a (t b) s passReceipts (fun _ => b) (v b) = true) :
    passReceipts = (receipts a.registered s).get := by
  apply byWords (n := 2) (w := 73) (by decide)
  intro j
  match j with
  | ⟨0,_⟩ => exact (opened (ok false)).2
  | ⟨1,_⟩ => exact (opened (ok true)).2

/-- Exact content of the obligation before the opening challenge when later replies are
    unconstrained. A construction may compute replies after the deadline
    on the table. Charging those reads to the earlier window needs evidence. -/
theorem can_open_both :
    (∃ reply : Bool → Bits 32,
      ∀ b, checkPass a onTime s passReceipts (fun _ => b) (reply b) = true) ↔
    passReceipts = (receipts a.registered s).get := by
  constructor
  · rintro ⟨reply,h⟩
    exact receipts_fixed a s passReceipts (fun _ => onTime) reply h
  · intro eq
    rw [eq]
    refine ⟨fun b => (opening a.registered (plan s (position (fun _ => b)))).get,?_⟩
    intro b
    exact honestPass {a with seed := s, position := fun _ => b}

theorem at_most_one (diff : passReceipts ≠ (receipts a.registered s).get) :
    [false,true].countP (fun b => checkPass a (t b) s passReceipts (fun _ => b) (v b)) ≤ 1 := by
  by_cases left : checkPass a (t false) s passReceipts (fun _ => false) (v false) = true
  · have right : checkPass a (t true) s passReceipts (fun _ => true) (v true) = false := by
      apply Bool.eq_false_iff.mpr
      intro ok
      exact diff (receipts_fixed a s passReceipts t v (fun b => by cases b; exact left; exact ok))
    simp [left,right]
  · simp [left]
    split <;> decide

private def one (j : Fin 8) : Data := fun k i => k == j && i == 0

/-- In the example seed 37, columns 0 and 2 receive the same sign in
    both sketch rows. The position bit selects which four bytes to open.
    Even the exact pre-opening table need not identify the entire store. -/
theorem same_receipts :
    let seed := (audit data).seed
    ∃ x y : Data, x ≠ y ∧ (receipts x seed).get = (receipts y seed).get := by
  intro seed
  refine ⟨one 0,one 2,?_,?_⟩
  · intro h
    have diff := congrFun (congrFun h 0) 0
    contradiction
  · have sameSketch (g j : Fin 2) :
        sketch seed (opening (one 0) g).get j = sketch seed (opening (one 2) g).get j := by
      simp only [sketch, opening, word_pack, get_ofFn]
      apply congrArg Vector.ofFn
      funext i
      apply congrArg (fun n : Nat => n.testBit i.val)
      dsimp only [seed]
      revert g j
      decide +kernel
    have same (g : Fin 2) :
        receipt seed g (opening (one 0) g).get = receipt seed g (opening (one 2) g).get := by
      unfold receipt
      rw [funext (sameSketch g)]
    apply byWords (n := 2) (w := 73) (by decide)
    intro p
    simp only [receipts,word_pack,same]

end Verity.Store
