module

public import Base.Hash
public import constructions.Common.Sha512

/-! The two updates inside the SHA-512 scan agree with the deployed
message schedule and register update on arbitrary 64-bit words. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Sha512
open Verity.Circuit Word64
open Flock.Sha512 (rotr Regs sched)

def registers (s : Fin 8 → UInt64) : Regs := (s 0,s 1,s 2,s 3,s 4,s 5,s 6,s 7)

theorem sigma_eq (x : Limb.Pos → UInt64) (a b : Nat) (p : Code Limb Limb) :
    run (sigma a b p) x 0 =
      (rotr (x 0) a.toUInt64 ^^^ rotr (x 0) b.toUInt64 ^^^ run p x 0) := by
  simp only [sigma,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [Word64.xor,rot,rotr,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem choose_eq (x : (Limb.sum Pair).Pos → UInt64) :
    run choose x 0 = (x (.inl 0) &&& x (.inr (.inl 0)) ^^^ ~~~x (.inl 0) &&& x (.inr (.inr 0))) := by
  simp only [choose,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [band,inv,Word64.xor,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem majority_eq (x : (Limb.sum Pair).Pos → UInt64) :
    run majority x 0 = (x (.inl 0) &&& x (.inr (.inl 0)) ^^^ x (.inl 0) &&& x (.inr (.inr 0)) ^^^
      x (.inr (.inl 0)) &&& x (.inr (.inr 0))) := by
  simp only [majority,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [band,Word64.xor,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem add_eq (x : Pair.Pos → UInt64) (j : Fin 1) :
    run plus x j = x (.inl 0) + x (.inr 0) := by
  simp [run,plus,Program.binary,Program.run_seq,Program.run_prim,Program.run_ret,Program.feed,eval]

theorem extend_eq (x : Fin 16 → UInt64) (i : Fin 16) :
    run extend x i = if h : i.val+1 < 16 then x ⟨_,h⟩ else sched (x 0) (x 1) (x 9) (x 14) := by
  simp only [extend,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [← run.eq_def,Program.feed]
  split
  · rfl
  · simp only [Sum.elim_inl,Sum.elim_inr,add_eq, sigma_eq]
    simp only [run,pick,shr,Program.run_prim,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,eval]
    rfl

theorem round_eq (s : Fin 8 → UInt64) (i : Fin 80) (w : UInt64) :
    registers (run round (Sum.elim s (Sum.elim (fun _ => Flock.Sha512.k[i.val]!) (fun _ => w)))) =
      Flock.Sha512.round (registers s) i.val w := by
  simp only [registers,round,insert,run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_left,
    Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp [← run.eq_def,Program.feed]
  simp only [Sum.elim_inl,Sum.elim_inr,add_eq, choose_eq, majority_eq, sigma_eq]
  simp only [run,pick,rot,Program.run_prim,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn,eval]
  rfl

end Constructions.Common.Sha512
