import security.Proofs.Accounting.Memory
import evidence.Examples.Matrix.Measured

/-! The executable reference uses two fixed read addresses and one
    predictable opening. Determine the joint information requirement
    through the last reply. No random challenge hypothesis here. -/
namespace Verity.Store
open Accounting Party
variable {Net : Type}

def selected (d : Data) : Fin 5 → Bits 8 := Fin.cases (d 1) (fun j => d (block 1 j))

def expand (five : Fin 5 → Bits 8) : Data :=
  fun i => if h : 4 ≤ i.val then five (Fin.succ ⟨i.val-4,by omega⟩)
    else if i.val = 1 then five 0 else fun _ => false

theorem select_expand (five : Fin 5 → Bits 8) : selected (expand five) = five := by
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => rfl

/-- Report the first read and the opening. The second read repeats
    the byte at address six, which is also in the opening. -/
def answers (m : (checks (Net := Net)).order.Messages) : Fin 5 → Bits 8 :=
  Fin.cases m.1.1.1.2.get (fun j => word (n := 4) (w := 8) m.2.2.2.2.1.get j)

theorem selected_eq (d : Data) (t : (checks (Net := Net)).order.Tape (Obs Net))
    (m : (checks (Net := Net)).order.Messages)
    (ok : inspected (Net := Net) (inputs d d (attester 0)) t m) :
    answers (Net := Net) m = selected d ∧ m.1.1.2.2.get = selected d 3 := by
  obtain ⟨⟨⟨⟨i,r⟩,⟨j,u⟩⟩,space⟩,⟨s,root,q,v,reads⟩⟩ := m
  obtain ⟨left,right,_,_,first,_,second,seed,pos,_,_,_,_,bytes⟩ := ok
  rw [left] at first
  rw [right] at second
  rw [seed,pos] at bytes
  let a : Audit := inputs d d (attester 0)
  have key : plan a.seed (position a.position) = 1 := by
    change plan (inputs data data (attester 0)).seed (position (inputs data data (attester 0)).position) = 1
    decide
  rw [key] at bytes
  refine ⟨?_,second⟩
  funext k
  cases k using Fin.cases with
  | zero => exact first
  | succ i => simp only [answers,selected,Fin.cases_succ]; exact bytes i

/-- An information bound for the whole window through the final reply.
    Any family satisfying the two checks on all stores must be able to
    supply the five distinct bytes. The same physical schedule is charged
    once. The observed replies must come from the named block. -/
theorem five_required {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
    {p : Placement C L} (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) {c : Nat}
    (x : Data → C.Trace) (side : Data → Bits c)
    (fresh : ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g)
    (read : ({g // p.block devices ticks g} → Bool) → Fin 5 → Bits 8)
    (observations : ∀ d, ∃ t m, inspected (Net := Net) (inputs d d (attester 0)) t m ∧
      answers (Net := Net) m = read (C.values (p.block devices ticks) (C.evaluate eval (x d)))) :
    40 ≤ (q.resident devices ticks.lower).length + q.delivered devices ticks + c := by
  have fact (d) : read (C.values (p.block devices ticks) (C.evaluate eval (x d))) = selected d := by
    obtain ⟨t,m,ok,produced⟩ := observations d
    exact produced.symm.trans (selected_eq (Net := Net) d t m ok).1
  have cap := q.window devices ticks legal eval x (fun _ => True) side (fun u v _ _ => fresh u v)
  apply bytes_required cap expand
  intro u v eq
  have same := congrArg read eq
  rw [fact,fact,select_expand,select_expand] at same
  exact same

/-- With the reference clocks and queries the stored bytes 1,4,5,6,7
    suffice for all three replies. Set every remaining byte to zero. -/
theorem five_suffice (d : Data) :
    let kept := expand (selected d)
    let audit : Audit := inputs d d (attester 0)
    let k := plan audit.seed (position audit.position)
    (∀ j, checkRead audit onTime j (audit.query j) (kept (address (audit.query j))) = true) ∧
    checkPass audit onTime audit.seed (receipts kept audit.seed).get audit.position
      (reveal kept k).get = true := by
  intro kept audit k
  constructor
  · intro j
    have keptEq : kept (address (audit.query j)) = if j == 0 then d 1 else d 6 := by
      have addr : address (audit.query j) = if j == 0 then 1 else 6 := by
        have addr : ∀ l, address ((inputs data data (attester 0)).query l) =
            if l == 0 then 1 else 6 := by decide
        exact addr j
      rw [addr]
      split <;> rfl
    rw [keptEq]
    exact fixed_reads d j
  · have bytes (j : Fin 4) : kept (block k j) = d (block k j) := by
      match j with
      | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
    let localAudit := {audit with registered := kept}
    have yes := honestPass localAudit
    change checkPass localAudit onTime audit.seed (receipts kept audit.seed).get audit.position
      (reveal kept k).get = true at yes
    unfold checkPass at yes ⊢
    refine Bool.and_eq_true_iff.mpr ⟨(Bool.and_eq_true_iff.mp yes).1,?_⟩
    apply List.all_eq_true.mpr
    intro j _
    have item := List.all_eq_true.mp (Bool.and_eq_true_iff.mp yes).2 j (List.mem_finRange _)
    have eq : audit.registered (block k j) = localAudit.registered (block k j) := (bytes j).symm
    unfold k at eq
    rw [eq]
    exact item

end Verity.Store
