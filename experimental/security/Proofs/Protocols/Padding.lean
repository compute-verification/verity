module

public import security.Proofs.Protocols.Normalize
public import security.Proofs.Finite

/-! Simulate the padded prover inside the original argument. A slot
    receives the verifier's challenge if active and a private sample
    otherwise. The two tapes are independent and indexed by scheduled
    challenge position, even for repeated requests. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Normalized
open Verity
variable {I : Inputs} {p v : Party} {n : Nat}

-- Each tape lists one message per reserved challenge. The verifier
-- never needs to deliver a message from an unused position.
abbrev Tape := List Message

def tapes (samples : Nat → List Message) : List (Slot I p v) → List Tape
  | [] => [[]]
  | .reply .. :: ss => tapes samples ss
  | .challenge (_,width) _ :: ss =>
    (samples width).flatMap fun m => (tapes samples ss).map (m :: ·)

/-- Fix the padded prover's private inputs and randomness in reply. Its
    only argument is the padded prefix. It runs once per reached reply,
    including padding. Aborting preserves the failed outcome. -/
def fill (reply : List Message → Option Message) :
    List (Slot I p v) → List Message → Tape → Tape → Option (List Message)
  | [],xs,_,_ => some xs
  | .reply .. :: ss,xs,rs,ds => (reply xs).bind fun m => fill reply ss (xs ++ [m]) rs ds
  | .challenge _ active :: ss,xs,r :: rs,d :: ds =>
    fill reply ss (xs ++ [if active xs then r else d]) rs ds
  | .challenge .. :: _,_,_,_ => none

section
variable {A B : Type}

private def total (xs : List A) (f : A → Nat) := (xs.map f).sum

private theorem total_add (xs : List A) (f g : A → Nat) :
    total xs (fun x => f x + g x) = total xs f + total xs g := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    simp only [total,List.map_cons,List.sum_cons] at *
    omega

private theorem total_mul (xs : List A) (k : Nat) (f : A → Nat) :
    total xs (fun x => k * f x) = k * total xs f := by
  induction xs with
  | nil => simp [total]
  | cons a as ih => simp [total,Nat.mul_add] at *; exact ih

private theorem exchange (xs : List A) (ys : List B) (f : A → B → Nat) :
    total xs (fun x => total ys (f x)) = total ys (fun y => total xs (fun x => f x y)) := by
  induction xs with
  | nil => simp [total,List.map_const',List.sum_replicate_nat]
  | cons x xs ih =>
    simp only [show ∀ g, total (x :: xs) g = g x + total xs g from fun _ => rfl]
    rw [total_add,ih]

private theorem total_pairs {C : Type} (ms : List A) (ts : List B) (pair : A → B → C) (f : C → Nat) :
    total (ms.flatMap fun m => ts.map (pair m)) f =
      total ms (fun m => total ts (fun t => f (pair m t))) := by
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    simp only [total,List.flatMap_cons,List.map_append,List.sum_append,List.map_map,
      Function.comp_def,List.map_cons,List.sum_cons] at *
    rw [ih]

end

private theorem total_const {A : Type} (xs : List A) (k : Nat) :
    total xs (fun _ => k) = xs.length * k := by
  simp [total,List.map_const',List.sum_replicate_nat]

private theorem extend (ms : List Message) (ts : List Tape)
    (f : Tape → Tape → Nat) :
    let us := ms.flatMap fun m => ts.map (m :: ·)
    total us (fun d => total us (f d)) =
      total ms (fun d => total ms (fun r => total ts (fun ds =>
        total ts (fun rs => f (d :: ds) (r :: rs))))) := by
  dsimp only
  simp only [total_pairs]
  congr 1
  funext d
  exact exchange ts ms (fun ds r => total ts (fun rs => f (d :: ds) (r :: rs)))

private theorem choose (ms : List Message) (active : Bool) (f : Message → Nat) :
    total ms (fun d => total ms (fun r => f (if active then r else d))) =
      ms.length * total ms f := by
  cases active <;> simp [total_const,total_mul]

variable (samples : Nat → List Message) (reply : List Message → Option Message)

-- The equality holds for any statistic, including counting aborts.
-- In the padded experiment both arguments point to the verifier tape.
private theorem average (slots : List (Slot I p v)) (xs : List Message)
    (f : Option (List Message) → Nat) :
    let ts := tapes samples slots
    total ts (fun ds => total ts (fun rs => f (fill reply slots xs rs ds))) =
      ts.length * total ts (fun rs => f (fill reply slots xs rs rs)) := by
  induction slots generalizing xs with
  | nil => simp [tapes,total]
  | cons s ss ih =>
    cases s with
    | reply =>
      simp only [tapes,fill]
      cases reply xs with
      | some m => exact ih (xs ++ [m])
      | none => simp [total_const]
    | challenge c active =>
      rcases c with ⟨_,width⟩
      simp only [tapes]
      rw [extend _ _ (fun ds rs => f (fill reply _ xs rs ds)),total_pairs]
      simp only [fill,ih,List.length_flatMap,List.length_map,List.map_const',
        List.sum_replicate_nat,ite_self]
      rw [choose _ _ (fun m => (tapes samples ss).length * total (tapes samples ss)
        (fun rs => f (fill reply ss (xs ++ [m]) rs rs))),total_mul,Nat.mul_assoc]

private theorem hits_total {A : Type} (xs : List A) (event : A → Prop) [DecidablePred event] :
    hits xs event = total xs (fun x => if event x then 1 else 0) := by
  rw [hits.count _ (fun x => Decidable.decide (event x)) (by simp)]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases hx : event x <;> simp [total,hx] at * <;> omega

/-- Averaging over independent private draws reproduces the exact
    padded transcript law. All continuations have their original weight.
    The common per-slot distribution need not even be uniform. -/
theorem distribution (slots : List (Slot I p v)) (xs : List Message)
    (event : Option (List Message) → Prop) :
    let ts := tapes samples slots
    hits (ts.flatMap fun ds => ts.map (Prod.mk ds))
        (fun w => event (fill reply slots xs w.2 w.1)) =
      ts.length * hits ts (fun rs => event (fill reply slots xs rs rs)) := by
  classical
  have law := average samples reply slots xs (fun out => if event out then 1 else 0)
  dsimp only at law ⊢
  rw [hits_total,hits_total,total_pairs]
  exact law

private theorem nonempty (available : ∀ width, samples width ≠ []) (slots : List (Slot I p v)) :
    0 < (tapes samples slots).length := by
  induction slots with
  | nil => simp [tapes]
  | cons s ss ih =>
    cases s with
    | reply => exact ih
    | challenge c _ =>
      rcases c with ⟨_,w⟩
      simp only [tapes,List.length_flatMap,List.length_map,List.map_const',List.sum_replicate_nat]
      exact Nat.mul_pos (List.length_pos_iff.mpr (available w)) ih

theorem extends_input {slots : List (Slot I p v)} {input xs : List Message} {rs ds : Tape}
    (ran : fill reply slots input rs ds = some xs) : input <+: xs := by
  induction slots generalizing input rs ds with
  | nil => simp only [fill,Option.some.injEq] at ran; simp [ran]
  | cons s ss ih =>
    cases s with
    | reply =>
      simp only [fill,Option.bind_eq_some_iff] at ran
      obtain ⟨m,_,rest⟩ := ran
      exact (List.prefix_append input [m]).trans (ih rest)
    | challenge =>
      cases rs <;> cases ds <;> simp [fill] at ran
      exact (List.prefix_append _ _).trans (ih ran)

/-- Charge the whole private tape, even though the simulator only
    uses the entries at inactive challenges. -/
theorem tape_width (sized : ∀ w, ∀ m ∈ samples w, m.length = w)
    {slots : List (Slot I p v)} {ds : Tape} (mem : ds ∈ tapes samples slots) :
    ds.map List.length = (slots.filterMap Slot.challenge?).map Prod.snd := by
  induction slots generalizing ds with
  | nil => simp [tapes] at mem; simp [mem]
  | cons s ss ih =>
    cases s with
    | reply => exact ih mem
    | challenge c _ =>
      rcases c with ⟨_,w⟩
      obtain ⟨m,hm,rest⟩ := List.mem_flatMap.mp mem
      obtain ⟨tail,ht,rfl⟩ := List.mem_map.mp rest
      simp [Slot.challenge?,sized w m hm,ih ht]

-- Some single choice of private tape attains at least the average.
private theorem fix_tape (slots : List (Slot I p v)) (input : List Message)
    (available : ∀ width, samples width ≠ []) (bad : Option (List Message) → Prop) :
    let ts := tapes samples slots
    ∃ ds ∈ ts, hits ts (fun rs => bad (fill reply slots input rs rs)) ≤
      hits ts (fun rs => bad (fill reply slots input rs ds)) := by
  intro ts
  have pos : 0 < ts.length := nonempty samples available slots
  let k := hits ts (fun rs => bad (fill reply slots input rs rs))
  apply Classical.byContradiction
  intro fail
  have small (ds : Tape) (mem : ds ∈ ts) :
      hits ts (fun rs => bad (fill reply slots input rs ds)) < k :=
    Nat.lt_of_not_ge fun le => fail ⟨ds,mem,le⟩
  have le : k ≤ k - 1 := by
    apply Nat.le_of_mul_le_mul_left _ pos
    unfold k
    rw [← distribution samples reply slots input bad,hits.restrict]
    refine hits.sequential ts ts (fun ds => ds ∈ ts) _ (by
      unfold hits
      exact List.countP_le_length) (fun w h => ?_) ?_
    · obtain ⟨ds,mem,eq⟩ := List.mem_flatMap.mp h.1
      obtain ⟨_,_,rfl⟩ := List.mem_map.mp eq
      exact mem
    intro ds mem
    exact Nat.le_trans (hits.mono ts (fun _ h => h.2)) (Nat.le_sub_one_of_lt (small ds mem))
  obtain ⟨ds,mem⟩ := List.exists_mem_of_length_pos pos
  have := small ds mem
  omega

/-- For each fixed input and padded prover, one private tape works
    across the entire verifier experiment. The source verifier checks
    only the projected messages. Aborts stay in the denominator. -/
theorem simulate_padded (g : Protocol I (Fin n) Unit (.publicCoin p v)) (input : List Message)
    (len : input.length = n) (available : ∀ width, samples width ≠ [])
    (failure : Normalize.Transcript I v → Prop) :
    let a := Normalize.schedule g
    let ts := tapes samples a.slots
    ∃ ds ∈ ts,
      hits ts (fun rs => ∃ xs,
        fill reply a.slots input rs rs = some xs ∧
        a.canonical xs = true ∧ a.decide xs = true ∧ failure (a.project xs)) ≤
      hits ts (fun rs => ∃ xs,
        fill reply a.slots input rs ds = some xs ∧
        (Normalize.replay g (fun i => input[i.val]?.getD [])).run (a.project xs) =
          some ((fun _ => [true]),[]) ∧ failure (a.project xs)) := by
  intro a ts
  let bad := fun out => ∃ xs, out = some xs ∧
    a.canonical xs = true ∧ a.decide xs = true ∧ failure (a.project xs)
  obtain ⟨ds,mem,bound⟩ := fix_tape samples reply a.slots input available bad
  refine ⟨ds,mem,Nat.le_trans bound (hits.mono ts ?_)⟩
  rintro rs ⟨xs,ran,canonical,yes,failed⟩
  have accepted := Normalize.erase g xs canonical yes
  have starts := List.prefix_iff_eq_take.mp (extends_input reply ran)
  have same : (fun i : Fin n => input[i.val]?.getD []) = (fun i : Fin n => xs[i.val]?.getD []) := by
    funext i
    rw [starts,List.getElem?_take_of_lt (show i.val < input.length by omega)]
  exact ⟨xs,ran,by rw [same]; exact accepted,failed⟩

private theorem head_project {xs input : List Message} {m : Message}
    (s : Slot I p v) (ss : List (Slot I p v)) (seen : input ++ [m] <+: xs) :
    Normalize.project input.length (s :: ss) xs =
      let rest := Normalize.project (input ++ [m]).length ss xs
      if s.active input then (s.challenge?,m) :: rest else rest := by
  obtain ⟨tail,rfl⟩ := seen
  simp [Normalize.project,List.zipIdx_cons,List.append_assoc]
  split <;> simp_all

/-- With one private tape, the first difference between completed
    simulations must be a *visible* verifier challenge, at the same
    request in both transcripts. In particular every next reply is
    determined by the source history alone on these runs. -/
theorem first_difference {slots : List (Slot I p v)} {input xs ys : List Message}
    {rs rs' ds : Tape} (left : fill reply slots input rs ds = some xs)
    (right : fill reply slots input rs' ds = some ys) (diff : xs ≠ ys) :
    ∃ past c r t ls us, r ≠ t ∧
      Normalize.project input.length slots xs = past ++ (some c,r) :: ls ∧
      Normalize.project input.length slots ys = past ++ (some c,t) :: us := by
  induction slots generalizing input rs rs' ds with
  | nil => simp [fill] at left right; exact (diff (left.symm.trans right)).elim
  | cons s ss ih =>
    have same {m : Message} {ts ts' localBits : Tape}
        (l : fill reply ss (input ++ [m]) ts localBits = some xs)
        (r : fill reply ss (input ++ [m]) ts' localBits = some ys) :
        ∃ past c a b ls us, a ≠ b ∧
          Normalize.project input.length (s :: ss) xs = past ++ (some c,a) :: ls ∧
          Normalize.project input.length (s :: ss) ys = past ++ (some c,b) :: us := by
      obtain ⟨past,c,a,b,ls,us,ne,ex,ey⟩ := ih l r
      rw [head_project s ss (extends_input reply l), head_project s ss (extends_input reply r)]
      cases h : s.active input
      · exact ⟨past,c,a,b,ls,us,ne,ex,ey⟩
      · exact ⟨(s.challenge?,m) :: past,c,a,b,ls,us,ne,congrArg _ ex,congrArg _ ey⟩
    cases s with
    | reply =>
      cases h : reply input <;> simp [fill,h] at left right
      exact same left right
    | challenge c active =>
      cases rs <;> cases rs' <;> cases ds <;> simp [fill] at left right
      rename_i a ts b ts' d us
      cases use : active input <;> simp [use] at left right
      · exact same left right
      by_cases eq : a = b
      · subst b; exact same left right
      rw [head_project _ _ (extends_input reply left),head_project _ _ (extends_input reply right)]
      exact ⟨[],c,a,b,Normalize.project (input.length+1) ss xs,
        Normalize.project (input.length+1) ss ys,eq,by simp [Slot.active,Slot.challenge?,use],
        by simp [Slot.active,Slot.challenge?,use]⟩

end Rounds.Normalized
