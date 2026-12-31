module

public import evidence.Examples.Rounds.Private
public import evidence.Proofs.Examples.Declaration
public import security.Definitions.Goals

/-! A private layout and sampling rule. Prove what the verifier learns
    from the ideal checker, and what the checker actually enforces. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples.Private
open Verity Verity.Security Declaration

-- An empty receipt is compatible with either bit. Each check can find
-- its preferred bit, yet they cannot both be true of a single opening.
theorem receipt_alone :
    let opens := fun (d : Message) (_ : Bool) => d = []
    (∀ i ∈ [false,true], ∃ x, opens [] x ∧ x = i) ∧
    ¬∃ x, opens [] x ∧ ∀ i ∈ [false,true], x = i := by decide

-- Empty groups are allowed. Two proof slots always suffice.
theorem capacity (x : Message) (a i : Nat) (r : Fin 4) :
    ((sampler x).perParent a r.val i).length ≤ 2 := by
  have bounded : ∀ adjacent : Bool, ∀ size r : Fin 4,
      ((List.finRange (2^size.val)).filter fun k =>
        (if adjacent then k.val / 2 else k.val) % 4 == r.val).length ≤ 2 := by decide
  exact bounded (x.headD false) (power x.tail i) r

-- Expand the actual party loop up to the only discretionary reply.
private def finish (x : Message) (reply : Message → Option Message) (w : Nat × Nat)
    (t : Option Message) :=
  ((protocol.drop 4).foldlM (RoundList.step (fun _ r xs => r.respond (supply x reply w) xs))
    #[some x, some [], some (bits 2 w.1), t]).toOption

def positive (x : Message) (reply : Message → Option Message) (w : Nat × Nat) :=
  ((run x reply w).bind fun h => h[7]?.join) = some [true]

private theorem decision (x : Message) (reply : Message → Option Message) (w : Nat × Nat) :
    positive x reply w ↔ ∃ t, reply (bits 2 w.1) = some t ∧ check x (bits 2 w.1) t (bits 2 w.2) = true := by
  unfold positive
  rw [show run x reply w = finish x reply w (reply (bits 2 w.1)) from rfl]
  cases reply (bits 2 w.1) with
  | none => change none = some [true] ↔ _; simp
  | some t =>
    change some [check x (bits 2 w.1) t (bits 2 w.2)] = some [true] ↔ _
    simp

private theorem decode (x : Message) (w : Nat × Nat) (mem : w ∈ pairs) :
    (sampler x).decode (bits 2 w.1) (bits 2 w.2) = some w := by
  have all : ∀ i : Fin 4, ∀ r : Fin 4,
      (sampler x).decode (bits 2 i.val) (bits 2 r.val) = some (i.val,r.val) := by
    change ∀ i r : Fin 4, (sampler []).decode (bits 2 i.val) (bits 2 r.val) = some (i.val,r.val)
    decide
  obtain ⟨i,hi,rest⟩ := List.mem_flatMap.mp mem
  obtain ⟨r,hr,rfl⟩ := List.mem_map.mp rest
  exact all ⟨i,List.mem_range.mp hi⟩ ⟨r,List.mem_range.mp hr⟩

private def correct (x : Message) (_ : Nat) (t : Message) (i : Nat)
    (k : Fin ((sampler x).children i)) :=
  let f := atIndex ((sampler x).children i) t (output x.tail i)
  f k.val = f (k.val+1)

-- The receipt refers to the value stored in this run. The receipt
-- alone has no binding property outside the ideal checker.
theorem sound (x : Message) (reply : Message → Option Message) :
    hits pairs (fun w => positive x reply w ∧ ¬(eligible x = true ∧
      ¬((Compute.Batch.ofTable (sampler x)).survivors (output x.tail)).length < threshold.minSurvivors)) ≤ 14 := by
  let opens := fun (_ : Unit) (z : Message) => x = z
  let later := fun (_ : Message) i (t : Message) => reply (bits 2 i) = some t
  have second (z) : Commitment.Binding (later z) :=
    fun _ _ _ h h' => Option.some.inj (h.symm.trans h')
  have bound := private_sampling (Block := fun _ => Nat) (Reply := fun _ => Message)
    pairs threshold.error (children := fun z => (sampler z).children) (fun z => (sampler z).design)
    (fun z => (sampler z).first) (fun z => (sampler z).second) (fun z => eligible z = true)
    (fun z M => ((Compute.Batch.ofTable (sampler z)).survivors M).length < threshold.minSurvivors)
    (fun z => output z.tail) correct (opens := opens) ()
    (fun _ _ _ h h' => h.symm.trans h') (refines := later) second
    (fun z _ => ⟨List.Perm.refl _,by
      unfold sampler
      exact batch.grouped_coverage 4 _ _ threshold (by decide)⟩)
    (by
      intro z _ a _ i _ lost t
      unfold correct
      rw [lost]
      exact Declaration.change _ (Nat.two_pow_pos _) t)
    (positive x reply) (fun _ => False) (by
      intro w mem yes _
      obtain ⟨t,ht,h⟩ := (decision x reply w).mp yes
      simp only [check] at h
      rw [decode x w mem,Option.any_some] at h
      obtain ⟨h₁,h₂⟩ := Bool.and_eq_true_iff.mp h
      refine ⟨x,rfl,(Bool.and_eq_true_iff.mp h₁).1,t,ht,?_⟩
      intro i hi
      exact eq_of_beq (Bool.and_eq_true_iff.mp (List.all_eq_true.mp h₂ i hi)).2)
  have size : threshold.error.allowance pairs.length = 14 := by decide
  have noError : hits pairs (fun _ => False) = 0 := by simp [hits]
  rw [size,noError,Nat.add_zero] at bound
  refine Nat.le_trans (hits.mono pairs ?_) bound
  rintro w ⟨yes,bad⟩
  refine ⟨yes,?_⟩
  rintro ⟨z,hz,good⟩
  exact bad ((show x = z from hz) ▸ good)

-- The honest chains output zero. Support also requires the prescribed length.
abbrev Request := {x : Message // ∀ i < 4, x.tail[8+i]? = some false}

private theorem honest_check (x : Request) (w : Nat × Nat) (mem : w ∈ pairs) :
    check x.val (bits 2 w.1) (List.replicate 7 false) (bits 2 w.2) = eligible x.val := by
  have hi : w.1 < 4 := by
    obtain ⟨i,h,hr⟩ := List.mem_flatMap.mp mem
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hr
    exact List.mem_range.mp h
  have ok := x.property w.1 hi
  have size : (sampler x.val).children w.1 ≤ 8 := by
    have small : ∀ i : Fin 4, 2^i.val ≤ 8 := by decide
    exact small (power x.val.tail w.1)
  have zero (j) (hj : j ≤ (sampler x.val).children w.1) :
      atIndex ((sampler x.val).children w.1) (List.replicate 7 false)
        (output x.val.tail w.1) j = some false := by
    by_cases start : j = 0
    · simp [atIndex,start]
    by_cases last : j = (sampler x.val).children w.1
    · simp [atIndex,start,ite_eq_left last,output,ok]
    simp only [atIndex,ite_eq_right start,ite_eq_right last,List.getElem?_replicate_of_lt
      (show j - 1 < 7 by omega)]
  have passed : checkChildren (sampler x.val) x.val.tail (List.replicate 7 false) w := by
    apply List.all_eq_true.mpr
    intro i h
    obtain ⟨j,hj,mem⟩ := List.mem_flatMap.mp h
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp mem
    obtain rfl : j = w.1 := List.mem_singleton.mp hj
    exact Bool.and_eq_true_iff.mpr ⟨by simp [ok],
      beq_iff_eq.mpr ((zero k.val (Nat.le_of_lt k.isLt)).trans (zero (k.val+1) k.isLt).symm)⟩
  simp only [check]
  rw [decode x.val w mem,Option.any_some,passed]
  simp

theorem complete (x : Request) (ok : eligible x.val = true) (w : Nat × Nat) (mem : w ∈ pairs) :
    positive x.val honest w :=
  (decision _ _ _).mpr ⟨_,rfl,(honest_check x w mem).trans ok⟩

def simulate := pairs.map fun w =>
  some [some [],some (bits 2 w.1),some [],some (bits 2 w.2),some [true],some [true]]

/-- For the fixed verifier and the ideal checker, simulate the entire
    verifier view without the declaration, the sampled indices or the verdict. -/
theorem privacy (efficient : List (Option (List (Option Message))) → Prop)
    (small : efficient simulate) :
    Security.Private (Dist := List)
      (fun (_ : Unit) (x : Request) => pairs.map fun w => (run x.val honest w).map view)
      (fun x => eligible x.val = true) efficient List.Perm := by
  intro _
  refine ⟨simulate,small,?_⟩
  intro x ok
  apply List.Perm.of_eq
  apply List.map_congr_left
  intro w mem
  have h := (honest_check x w mem).trans ok
  change _ = some [some [],some (bits 2 w.1),some [],some (bits 2 w.2),some [true],some [true]]
  rw [← h]
  rfl

end Rounds.Examples.Private
