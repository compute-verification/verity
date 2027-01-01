module

public import Proofs.Constructions.FlockTyped.WireLevels

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Common Verity.Circuit Word64 Constructions.FlockTyped.Frame
open scoped Program

variable {n : Nat}

def readLevel (n c d w q j : Nat) (h : j ≤ n) : Code (BatchReply n c (d-c) q) Limb :=
  let read : Program BoolGate (BatchReply n c (d-c) q) (Limb.sum (BatchReply n c (d-c) q)) :=
    program (roots,addresses,reply) do
      let (failed,rows) ← seek j h (Frame.queried 512 n) reply
      return (failed,roots,addresses,rows)
  read.expand @boolean ≫ guardBits (.ret (.left _ (.id _)) ≫ .prim .not)
    (.ret (.right _ (.id _)) ≫ batchProgram n c d w q)

theorem readLevel_eq (lv : Level) (w j : Nat) (h : j ≤ n) (xs : List Nat)
    (roots : Block n) (reply : (buffer n).Pos → Bool) :
    (Word64.run (readLevel n lv.cap lv.d w xs.length j h)
      (Word64.bit ∘ Sum.elim roots (Sum.elim (addressBits lv.cap (lv.d-lv.cap) xs) reply)) 0 != 0) =
      (remaining ((seek j h (Frame.queried 512 n)).run @BoolGate.eval id reply)).any
        (batchDecision (n := n) lv w xs roots) := by
  unfold readLevel
  rw [run_boolean_seq, guardBits_eq]
  unfold Word64.run
  rw [Program.run_seq, Program.run_seq]
  simp -index only [Program.run_let, Program.run_ret,
    Program.inputs_left, Program.inputs_right, Program.inputs_pair, Program.inputs_id,
    Sum.elim_inl, Sum.elim_inr, Function.comp_def,
    remaining]
  rw [Program.run_prim (eval := @BoolGate.eval) (test := id) BoolGate.not]
  simp only [BoolGate.eval]
  split <;> rename_i e <;> simp only [e, Bool.not_true, Bool.not_false, Bool.false_and, Bool.true_and, Option.any_none, Option.any_some]
  rfl

def hasLevel (n j : Nat) (h : j < n) : Program BoolGate (buffer n) Limb :=
  prepare n ≫ header n ≫ .ret (.ofFn fun _ => .inr (⟨j,h⟩,0))

theorem hasLevel_eq (j : Nat) (h : j < n) (m : Message) :
    (hasLevel n j h).run @BoolGate.eval id (delivered n m) 0 = decide (j < Frame.ones m) := by
  simp only [hasLevel, Program.run_seq, delivered, prepare_eq, Program.run_ret,
    Program.feed, Function.comp_apply]
  erw [Wiring.get_ofFn, header_eq, Bool.true_and]

def selectLevel {I : Shape} (p : Program BoolGate I Limb) (yes no : Code I Limb) :
    Code I Limb :=
  .let (p.expand @boolean) (.id _) (.branch (.inr 0)
    (.ret (.left _ (.id _)) ≫ yes) (.ret (.left _ (.id _)) ≫ no))

private theorem selectLevel_eq {I : Shape} (p : Program BoolGate I Limb) (yes no : Code I Limb)
    (x : I.Pos → Bool) :
    Word64.run (selectLevel p yes no) (Word64.bit ∘ x) =
      if p.run @BoolGate.eval id x 0 then Word64.run yes (Word64.bit ∘ x)
      else Word64.run no (Word64.bit ∘ x) := by
  have e := expand_boolean p x
  unfold Word64.run at *
  simp only [selectLevel, Program.run_let, Program.inputs_id, Program.run_branch, Sum.elim_inr,
    e, Function.comp_apply, Program.run_seq, Program.run_ret, Program.inputs_left, Sum.elim_inl]
  cases p.run @BoolGate.eval id x 0 <;> rfl

def levelProgram (n j : Nat) (lv : Level) (w q : Nat) :
    Code (BatchReply n lv.cap (lv.d-lv.cap) q) Limb :=
  let missing : Program BoolGate (BatchReply n lv.cap (lv.d-lv.cap) q) Limb :=
    if q = 0 then .ret (.left _ (.id _)) ≫ checkFields n (buffer n) (2^lv.cap)
    else Frame.verdict _ false
  if h : j < n then
    selectLevel (.ret (.right _ (.right _ (.id _))) ≫ hasLevel n j h)
      (readLevel n lv.cap lv.d w q j h.le) (missing.expand @boolean)
  else missing.expand @boolean

theorem levelProgram_eq (width : Nat → Level → Nat) (j : Nat) (lv : Level)
    (xs : List Nat) (roots : Block n) (m : Message) (fit : m.length ≤ n) :
    (Word64.run (levelProgram n j lv (width j lv) xs.length)
      (Word64.bit ∘ Sum.elim roots (Sum.elim (addressBits lv.cap (lv.d-lv.cap) xs)
        (delivered n m))) 0 != 0) =
      checkLevel (n := n) width j (Frame.ones m) (lv,roots,xs) (delivered n m) := by
  have bound := (Frame.ones_le m).trans fit
  unfold levelProgram checkLevel
  dsimp only
  split
  case' isTrue h =>
    rw [selectLevel_eq, Program.run_seq, Program.run_ret, Program.inputs_right,
      Program.inputs_right, Program.inputs_id]
    simp only [Sum.elim_inr, hasLevel_eq, decide_eq_true_eq]
    by_cases hj : j < Frame.ones m
    · simp only [hj, h.le, ↓reduceIte]
      exact readLevel_eq _ _ _ _ _ _ _
    case' neg => simp only [hj, ↓reduceIte]
  case' isFalse h =>
    rw [ite_eq_right (show ¬ j < Frame.ones m by omega)]
  all_goals
    rw [expand_boolean, Function.comp_apply]
    cases xs <;> simp only [List.length_nil, List.length_cons, Nat.succ_ne_zero, ↓reduceIte,
      Program.run_seq, Program.run_ret, Program.inputs_left, Program.inputs_id, Sum.elim_inl,
      checkFields_eq, verdict_eq, List.isEmpty_nil, List.isEmpty_cons, Bool.and_true, Bool.and_false]
    · apply Bool.eq_iff_iff.mpr
      simp [Word64.bit]
    · rfl


end Constructions.FlockTyped.Deployed
