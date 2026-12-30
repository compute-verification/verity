module

public import security.Proofs.Dataflow
public import security.Definitions.Protocols.Recursion
public import security.Proofs.Finite
public import verity.protocols.Composition
public import verity.protocols.proof.Normalize
public import verity.protocols.proof.SPOT
public import verity.protocols.accounting.compute.PoUW
public import security.Properties.Recursion

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Security
open Rounds (Party Inputs Message Provider)

variable {I : Inputs} {v : Party} {n : Nat}

/-- Dispatch waits for every dependency and checks the width. For every
    possible challenge, the event of sending it is exactly the event of
    reaching the request and receiving those bits from the provider. -/
theorem challenge_issued (key : I v Message) (args : Option (List Message))
    (a : Rounds.Execution.Answers I) (diff : v ≠ a.prover) (i : Nat) (r : Bits n) :
    Rounds.Execution.answer a i (.issue (n := 1) v (key,n)) args = some (List.ofFn r) ↔
      args.isSome ∧ a.input i key = some (List.ofFn r) := by
  cases args with
  | none => simp [Rounds.Execution.answer]
  | some xs =>
    simp only [Rounds.Execution.answer,Rounds.Local.issue,Option.bind_eq_bind,
      Option.bind_some,beq_eq_false_iff_ne.mpr diff]
    change (a.input i key : Option Message).bind (fun bits => if bits.length = n then some bits else none) =
      some (List.ofFn r) ↔ true = true ∧ (a.input i key : Option Message) = some (List.ofFn r)
    cases (a.input i key : Option Message) with
    | none => simp
    | some bits =>
      by_cases length : bits.length = n
      · simp [Id,length]
      · have ne : bits ≠ List.ofFn r := fun eq => length (eq ▸ List.length_ofFn)
        simp [Id,length,ne]

/-- For the same pre-release history, the run has public coins exactly
    when the source does. No independence assumption about the prover's
    replies after the challenge is needed. -/
theorem publicCoins_iff {Run H : Type} (runs : List Run) (before : Run → Option H)
    (key : I v Message) (width : Nat) (args : Run → Option (List Message))
    (a : Run → Rounds.Execution.Answers I) (index : Run → Nat)
    (diff : ∀ w, v ≠ (a w).prover) (reached : ∀ w, (before w).isSome = (args w).isSome) :
    PublicCoins runs width before (fun w => Rounds.Execution.answer (a w) (index w) (.issue (n := 1) v (key,width)) (args w)) ↔
    PublicCoins runs width before (fun w => (a w).input (index w) key) := by
  unfold PublicCoins
  apply forall_congr'; intro h
  apply forall_congr'; intro r
  have same : (fun w => before w = some h ∧
      Rounds.Execution.answer (a w) (index w) (.issue (n := 1) v (key,width)) (args w) = some (List.ofFn r)) =
      (fun w => before w = some h ∧ (a w).input (index w) key = some (List.ofFn r)) := by
    funext w
    apply propext
    rw [challenge_issued _ _ _ (diff w)]
    rw [← reached]
    exact ⟨fun x => ⟨x.1,x.2.2⟩, fun x => ⟨x.1,by rw [x.1]; rfl,x.2⟩⟩
  rw [same]

/-- Fix everything before a slot and give each prefix all possible
    continuations. The prefix may already determine an abort. -/
theorem PublicCoins.product {A B H : Type} (past : List A) (fresh : List B)
    (before : A → Option H) (encode : B → Message)
    (size : fresh.length = 2^n)
    (once : ∀ r : Bits n, hits fresh (fun b => encode b = List.ofFn r) = 1) :
    PublicCoins (past.flatMap fun a => fresh.map (Prod.mk a)) n
      (fun w => before w.1) (fun w => some (encode w.2)) := by
  intro h r
  have each := once r
  rw [hits.count fresh (fun b => decide (encode b = List.ofFn r)) (by simp)] at each
  unfold hits at *
  induction past with
  | nil => simp
  | cons a rest ih =>
    rw [List.flatMap_cons,List.countP_append,List.countP_append,Nat.add_mul,ih]
    congr 1
    by_cases ready : before a = some h
    · simp [List.countP_map, Function.comp_def, ready, size, each]
    · simp [List.countP_map, Function.comp_def, ready]

/-- An active challenge can occupy different slots on different runs.
    Decide whether to keep each slot from its own pre-release history.
    Retain the index and the full history, including unused earlier challenges.
    The equivalence rules out selecting a slot after seeing its bits. -/
theorem PublicCoins.select {Run J H : Type} {runs : List Run} {width : Nat}
    {before : J → Run → Option H} {challenge : J → Run → Option Message}
    (fresh : ∀ j, PublicCoins runs width (before j) (challenge j))
    (keep : J → H → Bool) (active : Run → Option (J × H))
    (whenActive : ∀ w j h, active w = some (j,h) ↔ before j w = some h ∧ keep j h = true) :
    PublicCoins runs width active (fun w => (active w).bind fun (j,_) => challenge j w) := by
  rintro ⟨j,h⟩ bits
  by_cases use : keep j h = true
  · have prior : (fun w => active w = some (j,h)) = (fun w => before j w = some h) := by
      funext w
      simp [whenActive,use]
    have event : (fun w => active w = some (j,h) ∧
        (active w).bind (fun (i,_) => challenge i w) = some (List.ofFn bits)) =
        (fun w => before j w = some h ∧ challenge j w = some (List.ofFn bits)) := by
      funext w
      by_cases e : active w = some (j,h)
      · simp [e,((whenActive w j h).mp e).1]
      · have absent : before j w ≠ some h := fun a => e ((whenActive w j h).mpr ⟨a,use⟩)
        simp [e,absent]
    rw [event,prior]
    exact fresh j h bits
  · have skipped (w : Run) : active w ≠ some (j,h) :=
      fun e => use ((whenActive w j h).mp e).2
    simp [hits,skipped]

end Verity.Security

namespace Rounds
variable {I : Inputs} {p v : Party} {X : Type}

/-- Inspect the actual actions, including the prover function between
    challenges. Local wiring introduces no further requests here. -/
theorem spot_schedule (witness : I p X) (first second : I v Message × Nat)
    (commit : X → Message → Message → Option Message) :
    (spotStages (.issue v first) (Local.read₂ p witness commit) (.issue v second)).actions =
      [⟨1,.issue v first⟩,⟨2,.read₂ p witness commit⟩,⟨1,.issue v second⟩] := rfl

open Verity.Dataflow in
theorem pouw_schedule (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) (check : List Message → Bool) :
    (pouw p v witness salt sample form opening check).actions =
      [⟨1,.issue v salt⟩,⟨1,.read p witness form⟩,⟨1,.issue v sample⟩,
       ⟨2,.read₂ p witness opening⟩,⟨5,.test v check⟩] := by
  simp only [pouw, ticketAndOpening, Protocol.live, Send.placed, Placed.withInput, expand, atom, withInput,
    Internal.splice, rewire, comp, mapActions, Send.native]
  rfl

end Rounds

namespace Rounds.Normalized
open Verity.Security
variable {I : Inputs} {p v : Party} {n : Nat}

def slotAt (start : Nat) (slots : List (Slot I p v)) (i : Nat) :=
  if start ≤ i then slots[i-start]? else none

/-- Appending a message changes only the last position. The decision
    to include it uses the earlier messages alone. -/
theorem project_append (start : Nat) (slots : List (Slot I p v)) (xs : List Message) (m : Message) :
    Normalize.project start slots (xs ++ [m]) = Normalize.project start slots xs ++
      ((slotAt start slots xs.length).bind fun s =>
        if s.active xs then some (s.challenge?,m) else none).toList := by
  induction slots generalizing start with
  | nil => simp [Normalize.project,slotAt]
  | cons s ss ih =>
    have rest := ih (start+1)
    simp only [Normalize.project,List.zipIdx_cons,List.filterMap_cons] at rest ⊢
    rw [rest]
    unfold slotAt
    by_cases lt : start < xs.length
    · rw [List.getElem?_append_left lt,List.take_append_of_le_length (Nat.le_of_lt lt),
        ite_eq_left (show start + 1 ≤ xs.length from lt),ite_eq_left (Nat.le_of_lt lt),
        show xs.length-start=xs.length-(start+1)+1 by omega,
        List.getElem?_cons_succ]
      split <;> rfl
    · by_cases eq : start = xs.length
      · subst start
        have empty : Normalize.project (xs.length + 1) ss xs = [] := by
          apply List.filterMap_eq_nil_iff.mpr
          rintro ⟨t,i⟩ hi
          have le := (List.mem_zipIdx hi).1
          simp [List.getElem?_eq_none (show xs.length ≤ i by omega)]
        unfold Normalize.project at empty
        rw [empty]
        cases h : s.active xs <;> simp [h,show ¬xs.length+1 ≤ xs.length by omega]
      · have short : (xs ++ [m]).length ≤ start := by simp; omega
        simp [List.getElem?_eq_none short,List.getElem?_eq_none (Nat.le_of_not_gt lt),
          show ¬start ≤ xs.length by omega,show ¬start+1 ≤ xs.length by omega]

variable (a : Normalized I p v n)

/-- Challenges in source order. A repeated request still represents a
    separate draw at each active position. -/
def projectedChallenges (xs : List Message) : List Message :=
  (a.project xs).filterMap fun (tag,m) => tag.map (fun _ => m)

private def nextChallenge (xs : List Message) : Option Nat :=
  (slotAt n a.slots xs.length).bind fun s =>
    if s.active xs then s.challenge?.map Prod.snd else none

private theorem challenges_append (xs : List Message) (m : Message) :
    a.projectedChallenges (xs ++ [m]) = a.projectedChallenges xs ++
      ((a.nextChallenge xs).map fun _ => m).toList := by
  unfold projectedChallenges project nextChallenge
  rw [project_append,List.filterMap_append]
  cases slotAt n a.slots xs.length with
  | none => rfl
  | some s => cases h : s.active xs <;> cases e : s.challenge? <;> simp [h,e]

private theorem challenges_prefix (xs : List Message) {i j : Nat} (le : i ≤ j) (bound : j ≤ xs.length) :
    a.projectedChallenges (xs.take i) <+: a.projectedChallenges (xs.take j) := by
  induction j with
  | zero => simp [show i = 0 by omega]
  | succ j ih =>
    by_cases eq : i = j+1
    · simp [eq]
    rw [List.take_succ_eq_append_getElem (show j < xs.length by omega),challenges_append]
    exact List.prefix_append_of_prefix (ih (by omega) (by omega))

private def keep (width rank : Nat) (xs : List Message) : Bool :=
  a.nextChallenge xs == some width && (a.projectedChallenges xs).length == rank

private theorem challenge_at (xs : List Message) {i width rank : Nat} (le : i ≤ xs.length)
    (use : a.keep width rank (xs.take i) = true) :
    (a.projectedChallenges xs)[rank]? = xs[i]? := by
  simp only [keep,Bool.and_eq_true,beq_iff_eq] at use
  by_cases eq : i = xs.length
  · subst i
    rw [List.take_length] at use
    simp [← use.2]
  have lt : i < xs.length := by omega
  obtain ⟨tail,e⟩ := a.challenges_prefix xs (i := i+1) (j := xs.length) lt (by omega)
  rw [List.take_length,List.take_succ_eq_append_getElem lt,challenges_append,use.1] at e
  rw [← e,← use.2,List.append_assoc,List.getElem?_append_right (by omega)]
  simp [List.getElem?_eq_getElem lt]

private theorem unique (xs : List Message) {i j width rank : Nat} (hi : i ≤ xs.length)
    (hj : j ≤ xs.length) (u : a.keep width rank (xs.take i) = true)
    (v : a.keep width rank (xs.take j) = true) : i = j := by
  suffices ∀ x y, y ≤ xs.length → a.keep width rank (xs.take x) = true →
      a.keep width rank (xs.take y) = true → x ≤ y → y ≤ x by
    rcases Nat.le_total i j with le | le
    · exact Nat.le_antisymm le (this i j hj u v le)
    · exact Nat.le_antisymm (this j i hi v u le) le
  intro x y bound ux uy le
  have eq := a.challenge_at (xs.take y) (i := x) (width := width) (rank := rank)
    (by rw [List.length_take_of_le bound]; exact le) (by rwa [List.take_take,Nat.min_eq_left le])
  simp only [keep,Bool.and_eq_true,beq_iff_eq] at uy
  rw [List.getElem?_eq_none (Nat.le_of_eq uy.2)] at eq
  have h := List.getElem?_eq_none_iff.mp eq.symm
  rwa [List.length_take_of_le bound] at h

/-- Locate a source challenge in the fixed schedule. The last prefix
    is eligible even when there is no next message. -/
def locate (width rank : Nat) (xs : List Message) : Option Nat :=
  (List.range (xs.length+1)).find? fun i => a.keep width rank (xs.take i)

private theorem locate_eq (width rank : Nat) (xs : List Message) (i : Nat) :
    a.locate width rank xs = some i ↔ i ≤ xs.length ∧ a.keep width rank (xs.take i) = true := by
  have found : ∀ j, a.locate width rank xs = some j →
      j ≤ xs.length ∧ a.keep width rank (xs.take j) = true := by
    intro j h
    exact ⟨Nat.le_of_lt_succ (List.mem_range.mp (List.mem_of_find?_eq_some h)),List.find?_some (a := j) h⟩
  refine ⟨found i,?_⟩
  rintro ⟨bound,use⟩
  cases h : a.locate width rank xs with
  | none => exact False.elim (List.find?_eq_none.mp h i (List.mem_range.mpr (by omega)) use)
  | some j => exact congrArg some (a.unique xs (found j h).1 bound (found j h).2 use)

/-- The selector covers exactly the challenges that appear in the
    projection once the corresponding message is present. -/
theorem projected_iff (xs : List Message) (rank : Nat) (m : Message) :
    (a.projectedChallenges xs)[rank]? = some m ↔
      ∃ width i, a.locate width rank xs = some i ∧ xs[i]? = some m := by
  constructor
  · intro seen
    suffices ∀ j, j ≤ xs.length → (a.projectedChallenges (xs.take j))[rank]? = some m →
        ∃ width i, a.locate width rank xs = some i ∧ xs[i]? = some m from
      this xs.length (by omega) (by simpa)
    intro j
    induction j with
    | zero =>
      have empty : a.projectedChallenges [] = [] := by
        unfold projectedChallenges project Normalize.project
        simp
      simp [empty]
    | succ j ih =>
      intro bound h
      rw [List.take_succ_eq_append_getElem bound,challenges_append] at h
      by_cases earlier : rank < (a.projectedChallenges (xs.take j)).length
      · rw [List.getElem?_append_left earlier] at h
        exact ih (by omega) h
      rw [List.getElem?_append_right (by omega)] at h
      cases e : a.nextChallenge (xs.take j) with
      | none => simp [e] at h
      | some width =>
        simp only [e,Option.map_some,Option.toList_some,List.getElem?_singleton] at h
        split at h
        · have use : a.keep width rank (xs.take j) = true := by
            simp [keep,e,show (a.projectedChallenges (xs.take j)).length = rank by omega]
          exact ⟨width,j,(a.locate_eq ..).mpr ⟨by omega,use⟩,(List.getElem?_eq_getElem bound).trans h⟩
        · contradiction
  · rintro ⟨width,i,loc,seen⟩
    obtain ⟨bound,use⟩ := (a.locate_eq ..).mp loc
    exact (a.challenge_at xs bound use).trans seen

variable {Run H : Type} (width rank : Nat) (messages : Run → List Message) (side : Nat → Run → H)

/-- History before a reserved challenge, whether or not the source uses it.
    Include any other information available to the prover in side. -/
def before (i : Nat) (w : Run) : Option (List Message × H) :=
  if i ≤ (messages w).length ∧
      ((slotAt n a.slots i).bind Slot.challenge?).map Prod.snd = some width then
    some ((messages w).take i,side i w)
  else none

/-- Retain the position and full padded history before the source challenge. -/
def selected (w : Run) : Option (Nat × List Message × H) :=
  (a.locate width rank (messages w)).map fun i => (i,(messages w).take i,side i w)

private theorem whenSelected (w : Run) (i : Nat) (h : List Message × H) :
    a.selected width rank messages side w = some (i,h) ↔
      a.before width messages side i w = some h ∧ a.keep width rank h.1 = true := by
  simp only [selected,Option.map_eq_some_iff,Prod.mk.injEq,locate_eq]
  constructor
  · rintro ⟨j,⟨le,use⟩,eq,rfl⟩
    subst j
    refine ⟨?_,use⟩
    have active := (Bool.and_eq_true _ _ |>.mp use).1
    simp only [beq_iff_eq,nextChallenge,List.length_take_of_le le] at active
    unfold before
    cases e : slotAt n a.slots i with
    | none => simp [e] at active
    | some s =>
      simp only [e,Option.bind] at active
      split at active
      · simp only [Option.bind,le,active,and_self,ite_true]
      · contradiction
  · unfold before
    split
    next guard =>
      rintro ⟨e,use⟩
      cases e
      exact ⟨i,⟨guard.1,use⟩,rfl,rfl⟩
    · simp

/-- The challenge at a given source index is uniform conditional on
    its full pre-release history if all reserved challenges are. Supply
    the entire run population, including refusals, and the contiguous
    transcript up to the first unavailable message. -/
theorem publicCoins {runs : List Run}
    (fresh : ∀ i, PublicCoins runs width (a.before width messages side i)
      (fun w => (messages w)[i]?)) :
    PublicCoins runs width (a.selected width rank messages side)
      (fun w => (a.projectedChallenges (messages w))[rank]?) := by
  have law := PublicCoins.select fresh (fun _ h => a.keep width rank h.1)
    (a.selected width rank messages side) (a.whenSelected width rank messages side)
  rintro ⟨i,h⟩ bits
  refine Eq.trans ?_ (law (i,h) bits)
  congr 2
  funext w
  dsimp only
  cases e : a.selected width rank messages side w with
  | none => simp
  | some pair =>
    obtain ⟨j,loc,rfl⟩ := Option.map_eq_some_iff.mp e
    obtain ⟨bound,use⟩ := (a.locate_eq _ _ _ _).mp loc
    rw [a.challenge_at _ bound use]
    rfl

end Rounds.Normalized

namespace Rounds
open Verity.Dataflow
variable {I : Inputs} {p v : Party} {n : Nat}

private theorem normal_emit {X : Type} (ss : List (Normalized.Slot I p v)) (past : List X)
    (prev : Option X) (prior : ∀ x, prev = some x → x ∈ past)
    {k : Nat} (size : past.length + ss.length = n + k)
    {m : Nat} (args : Fin m → X ⊕ Fin k) (check : List Message → Bool) :
    NormalFrom p v prev (Internal.splice (Normalized.emit n k ss past size)
      (.letOp (.action (.test v check)) args (.ret Sum.inr))) := by
  induction ss generalizing X with
  | nil =>
    simp only [Normalized.emit, Internal.splice, rewire]
    exact .verdict _ _
  | cons s ss ih =>
    simp only [Normalized.emit, Internal.splice, rewire]
    refine .send ?_ ?_ (ih _ _ (by intro x eq; cases eq; simp) _ _)
    · intro x hx
      exact List.mem_iff_get.mp (prior x hx)
    · cases s with
      | reply => exact .inl rfl
      | challenge slot => exact .inr ⟨slot.1,slot.2,rfl⟩

theorem normalize_normal (g : Protocol (Send I p v) (Fin n) Unit) (distinct : p ≠ v) :
    Normal p v (normalize g) := by
  refine ⟨distinct,?_⟩
  unfold normalize Normalized.graph Normalized.transcript
  rw [comp_withInput]
  exact normal_emit _ _ none (by intros; contradiction) _ _ _

/-- On a normal graph the sender identifies every challenge. Drop the
    final decision before inspecting the sender, including on aborts. -/
theorem Normal.verifier
    {g : Protocol (Local I) (Fin n) Unit} (normal : Normal p v g)
    {a : Σ k, Local I k} (mem : a ∈ g.actions.dropLast) :
    a.2.party = v ↔ ∃ key width, a.2 = .issue v (key,width) := by
  obtain ⟨different,shape⟩ := normal
  suffices h : ∀ {X : Type} {past : Option X} {body : Protocol (Local I) X Unit},
      NormalFrom p v past body → a ∈ body.actions.dropLast →
        a.2.party = p ∨ ∃ key width, a.2 = .issue v (key,width) by
    constructor
    · intro atV
      exact (h shape mem).resolve_left (fun atP => different (atP.symm.trans atV))
    · rintro ⟨_,_,eq⟩
      rw [eq]
      rfl
  intro X past body h
  induction h with
  | verdict => simp [actions_action,actions_ret]
  | @send _ _ _ _ _ rest _ sender _ ih =>
    rw [actions_action]
    generalize rest.actions = xs at ih ⊢
    cases xs with
    | nil => simp
    | cons head tail =>
      rw [List.dropLast_cons_of_ne_nil (List.cons_ne_nil _ _), List.mem_cons]
      rintro (rfl | later)
      · exact sender
      · exact ih later

end Rounds
