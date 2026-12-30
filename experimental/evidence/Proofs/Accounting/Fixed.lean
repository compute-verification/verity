module

public import evidence.Proofs.Accounting.Consequences

/-! The executable reference uses two fixed read addresses and one
    predictable opening. Determine the joint information requirement
    through the last reply. No random challenge hypothesis here. -/

@[expose] public section
namespace Verity.Store
open Accounting

def selected (d : Data) : Fin 5 → Bits 8 := Fin.cases (d 1) (fun j => d (block 1 j))

def expand (five : Fin 5 → Bits 8) : Data :=
  fun i => if h : 4 ≤ i.val then five (Fin.succ ⟨i.val-4,by omega⟩)
    else if i.val = 1 then five 0 else fun _ => false

theorem select_expand (five : Fin 5 → Bits 8) : selected (expand five) = five := by
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => rfl

/-- The first read plus the four-byte opening expose exactly this tuple.
    The other read at address six repeats one of those four bytes. -/
def answers (r : Bits 8) (v : Bits 32) : Fin 5 → Bits 8 :=
  Fin.cases r (word (n := 4) (w := 8) v)

theorem selected_eq (d : Data) (t : Clocks) (r : Bits 8) (passReceipts : Bits 146) (v : Bits 32)
    (first : checkRead (audit d) t 0 ((audit d).addressChallenge 0) r = true)
    (opened : checkPass (audit d) t (audit d).seed passReceipts (audit d).position v = true) :
    answers r v = selected d := by
  have read : (List.finRange 8).all (fun i => r i == d 1 i) = true :=
    (Bool.and_eq_true_iff.mp first).2
  have bytes : (List.finRange 4).all (fun j => (List.finRange 8).all fun i =>
      word (n := 4) (w := 8) v j i == d (block 1 j) i) = true :=
    (Bool.and_eq_true_iff.mp opened).2
  funext j
  cases j using Fin.cases with
  | zero => exact funext fun i => eq_of_beq (List.all_eq_true.mp read i (List.mem_finRange i))
  | succ j =>
    have h := List.all_eq_true.mp bytes j (List.mem_finRange j)
    exact funext fun i => eq_of_beq (List.all_eq_true.mp h i (List.mem_finRange i))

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
    (observations : ∀ d, ∃ t r passReceipts v,
      checkRead (audit d) t 0 ((audit d).addressChallenge 0) r = true ∧
      checkPass (audit d) t (audit d).seed passReceipts (audit d).position v = true ∧
      answers r v = read (C.values (p.block devices ticks) (C.evaluate eval (x d)))) :
    40 ≤ (q.resident devices ticks.lower).length + q.delivered devices ticks + c := by
  have fact (d) : read (C.values (p.block devices ticks) (C.evaluate eval (x d))) = selected d := by
    obtain ⟨t,r,passReceipts,v,one,two,produced⟩ := observations d
    exact produced.symm.trans (selected_eq d t r passReceipts v one two)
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
    let audit : Audit := Store.audit d
    let k := plan audit.seed (position audit.position)
    (∀ j, checkRead audit onTime j (audit.addressChallenge j) (kept (address (audit.addressChallenge j))) = true) ∧
    checkPass audit onTime audit.seed (receipts kept audit.seed).get audit.position
      (opening kept k).get = true := by
  intro kept audit k
  constructor
  · intro j
    have keptEq : kept (address (audit.addressChallenge j)) = if j == 0 then d 1 else d 6 := by
      have addr : address (audit.addressChallenge j) = if j == 0 then 1 else 6 := by
        have addr : ∀ l, address ((Store.audit data).addressChallenge l) =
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
      (opening kept k).get = true at yes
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
