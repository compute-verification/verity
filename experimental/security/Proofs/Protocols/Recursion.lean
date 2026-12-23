import security.Definitions.Protocols.Recursion
import security.Proofs.Finite
import verity.protocols.Composition
import verity.protocols.proof.Normalize
import verity.protocols.proof.SPOT
import verity.protocols.accounting.compute.PoUW
import verity.runtime.Runtime

set_option autoImplicit false
namespace Verity.Security
open Rounds (Party Inputs Message Provider challenge)

variable {I : Inputs} {v : Party} {n : Nat}

/-- Dispatch waits for every dependency and checks the width. For every
    possible challenge, the event of sending it is exactly the event of
    reaching the request and receiving those bits from the provider. -/
theorem challenge_issued (ids : List Nat) (key : I v Message)
    (read : Nat → Option Message) (provide : Provider I Id) (r : Bits n) :
    (challenge v ids (key,n)).run provide read = some (List.ofFn r) ↔
      (ids.mapM read).isSome ∧ provide key = some (List.ofFn r) := by
  simp only [Rounds.Round.run, Rounds.Round.dispatch, Rounds.Round.respond, challenge]
  cases ids.mapM read with
  | none => simp
  | some xs =>
    change (provide key : Option Message).bind (fun bits => if bits.length = n then some bits else none) =
      some (List.ofFn r) ↔ true = true ∧ (provide key : Option Message) = some (List.ofFn r)
    cases (provide key : Option Message) with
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
    (ids : List Nat) (key : I v Message) (width : Nat)
    (read : Run → Nat → Option Message) (provide : Run → Provider I Id)
    (reached : ∀ w, (before w).isSome = (ids.mapM (read w)).isSome) :
    PublicCoins runs width before (fun w => (challenge v ids (key,width)).run (provide w) (read w)) ↔
    PublicCoins runs width before (fun w => provide w key) := by
  unfold PublicCoins
  apply forall_congr'; intro h
  apply forall_congr'; intro r
  have same : (fun w => before w = some h ∧
      (challenge v ids (key,width)).run (provide w) (read w) = some (List.ofFn r)) =
      (fun w => before w = some h ∧ provide w key = some (List.ofFn r)) := by
    funext w
    apply propext
    rw [challenge_issued]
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
    Retain the index and the full history, including unused earlier coins.
    The equivalence rules out selecting a slot after seeing its bits. -/
theorem PublicCoins.select {Run J H : Type} {runs : List Run} {width : Nat}
    {before : J → Run → Option H} {coin : J → Run → Option Message}
    (fresh : ∀ j, PublicCoins runs width (before j) (coin j))
    (keep : J → H → Bool) (active : Run → Option (J × H))
    (whenActive : ∀ w j h, active w = some (j,h) ↔ before j w = some h ∧ keep j h = true) :
    PublicCoins runs width active (fun w => (active w).bind fun (j,_) => coin j w) := by
  rintro ⟨j,h⟩ bits
  by_cases use : keep j h = true
  · have prior : (fun w => active w = some (j,h)) = (fun w => before j w = some h) := by
      funext w
      simp [whenActive,use]
    have event : (fun w => active w = some (j,h) ∧
        (active w).bind (fun (i,_) => coin i w) = some (List.ofFn bits)) =
        (fun w => before j w = some h ∧ coin j w = some (List.ofFn bits)) := by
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

/-- SPOT prepends two challenges to the entire base argument schedule.
    The witness and the choice of intermediate commitments do not enter it. -/
theorem spot_schedule (separate : p ≠ v) (witness : I p X)
    (first second : I v Message × Nat) (commit : X → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I)
    {schedule : List (I v Message × Nat)}
    (rest : VerifierRounds (base 4 [1,3] [0,1,2,3]) v schedule) :
    VerifierRounds (spot p v witness first second commit base) v (first :: second :: schedule) := by
  change VerifierRounds ([challenge v [0] first, reply p witness 1 commit, challenge v [2] second] ++
    base 4 [1,3] [0,1,2,3]) v (first :: second :: schedule)
  have ne : base 4 [1,3] [0,1,2,3] ≠ [] := by
    intro empty
    obtain ⟨args,f,h⟩ := rest.2.2
    simp [empty] at h
  obtain ⟨len,agree,args,f,last⟩ := rest
  refine ⟨?_,?_,args,f,?_⟩
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Action.reply,Action.ofFn,Action.wire,separate,len]
  · simp [List.dropLast_cons_of_ne_nil ne,challenge,reply,Action.reply,Action.ofFn,Action.wire,separate]
    exact agree
  · simp [List.getLast?_cons,last]

theorem pouw_schedule (separate : p ≠ v) (witness : I p X)
    (salt sample : I v Message × Nat) (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) (check : List Message → Bool)
    {g : Protocol I} (built : lower (pouw p v witness salt sample form opening check) = .ok g) :
    VerifierRounds g v [salt,sample] := by
  change (Except.ok [challenge v [0] salt, reply p witness 1 form,
    challenge v [2] sample, (Action.reply₂ p witness opening).wire (fun i => if i.val == 0 then 1 else 3),
    verdict v [0,1,2,3,4] check] : Except String _) = Except.ok g at built
  cases built
  refine ⟨?_,?_,_,check,rfl⟩ <;>
    simp [reply,Action.reply,Action.reply₂,Action.ofFn,Action.wire,challenge,separate,List.dropLast]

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
        if s.active xs then some (s.coins,m) else none).toList := by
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
def projectedCoins (xs : List Message) : List Message :=
  (a.project xs).filterMap fun (tag,m) => tag.map (fun _ => m)

private def nextCoin (xs : List Message) : Option Nat :=
  (slotAt n a.slots xs.length).bind fun s =>
    if s.active xs then s.coins.map Prod.snd else none

private theorem coins_append (xs : List Message) (m : Message) :
    a.projectedCoins (xs ++ [m]) = a.projectedCoins xs ++
      ((a.nextCoin xs).map fun _ => m).toList := by
  unfold projectedCoins project nextCoin
  rw [project_append,List.filterMap_append]
  cases slotAt n a.slots xs.length with
  | none => rfl
  | some s => cases h : s.active xs <;> cases e : s.coins <;> simp [h,e]

private theorem coins_prefix (xs : List Message) {i j : Nat} (le : i ≤ j) (bound : j ≤ xs.length) :
    a.projectedCoins (xs.take i) <+: a.projectedCoins (xs.take j) := by
  induction j with
  | zero => simp [show i = 0 by omega]
  | succ j ih =>
    by_cases eq : i = j+1
    · simp [eq]
    rw [List.take_succ_eq_append_getElem (show j < xs.length by omega),coins_append]
    exact List.prefix_append_of_prefix (ih (by omega) (by omega))

private def keep (width rank : Nat) (xs : List Message) : Bool :=
  a.nextCoin xs == some width && (a.projectedCoins xs).length == rank

private theorem coin_at (xs : List Message) {i width rank : Nat} (le : i ≤ xs.length)
    (use : a.keep width rank (xs.take i) = true) :
    (a.projectedCoins xs)[rank]? = xs[i]? := by
  simp only [keep,Bool.and_eq_true,beq_iff_eq] at use
  by_cases eq : i = xs.length
  · subst i
    rw [List.take_length] at use
    simp [← use.2]
  have lt : i < xs.length := by omega
  obtain ⟨tail,e⟩ := a.coins_prefix xs (i := i+1) (j := xs.length) lt (by omega)
  rw [List.take_length,List.take_succ_eq_append_getElem lt,coins_append,use.1] at e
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
  have eq := a.coin_at (xs.take y) (i := x) (width := width) (rank := rank)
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
    (a.projectedCoins xs)[rank]? = some m ↔
      ∃ width i, a.locate width rank xs = some i ∧ xs[i]? = some m := by
  constructor
  · intro seen
    suffices ∀ j, j ≤ xs.length → (a.projectedCoins (xs.take j))[rank]? = some m →
        ∃ width i, a.locate width rank xs = some i ∧ xs[i]? = some m from
      this xs.length (by omega) (by simpa)
    intro j
    induction j with
    | zero =>
      have empty : a.projectedCoins [] = [] := by
        unfold projectedCoins project Normalize.project
        simp
      simp [empty]
    | succ j ih =>
      intro bound h
      rw [List.take_succ_eq_append_getElem bound,coins_append] at h
      by_cases earlier : rank < (a.projectedCoins (xs.take j)).length
      · rw [List.getElem?_append_left earlier] at h
        exact ih (by omega) h
      rw [List.getElem?_append_right (by omega)] at h
      cases e : a.nextCoin (xs.take j) with
      | none => simp [e] at h
      | some width =>
        simp only [e,Option.map_some,Option.toList_some,List.getElem?_singleton] at h
        split at h
        · have use : a.keep width rank (xs.take j) = true := by
            simp [keep,e,show (a.projectedCoins (xs.take j)).length = rank by omega]
          exact ⟨width,j,(a.locate_eq ..).mpr ⟨by omega,use⟩,(List.getElem?_eq_getElem bound).trans h⟩
        · contradiction
  · rintro ⟨width,i,loc,seen⟩
    obtain ⟨bound,use⟩ := (a.locate_eq ..).mp loc
    exact (a.coin_at xs bound use).trans seen

variable {Run H : Type} (width rank : Nat) (messages : Run → List Message) (side : Nat → Run → H)

/-- History before a reserved challenge, whether or not the source uses it.
    Include any other information available to the prover in side. -/
def before (i : Nat) (w : Run) : Option (List Message × H) :=
  if i ≤ (messages w).length ∧
      ((slotAt n a.slots i).bind Slot.coins).map Prod.snd = some width then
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
    simp only [beq_iff_eq,nextCoin,List.length_take_of_le le] at active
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
      (fun w => (a.projectedCoins (messages w))[rank]?) := by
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
    rw [a.coin_at _ bound use]
    rfl

end Rounds.Normalized
