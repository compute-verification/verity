module

public import constructions.FlockTyped.MaskedIOP
public import Proofs.Constructions.FlockTyped.HiddenSchedule
public import Proofs.Constructions.State

/-! The concrete tree may be an index, a cache or a closure. Its cap
and its replies are the only observations made by the compiler. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity Common MonadAttach

section implementation
variable {D E H : Type} {M : Type → Type} [Monad M] [MonadAttach M] [Inhabited D]
    (node : D → D → D) (leaf : Row → List Bool → D) (saltBits : Nat) (low : E → Nat)
    (prepare : Level → Codeword → List (List Bool) → M H)
    (cap : H → List D) (answer : H → Level → List Nat → M (Queried D))

def Represents (h : H) (tree : Committed D) : Prop :=
  cap h = tree.cap ∧ ∀ lv is, Refines Eq (answer h lv is) (answersAt tree lv is)

local notation "related" => Represents cap answer
local notation "build" => prepareTree node leaf
def CorrectTrees : Prop := ∀ lv rows salts,
  Refines related (prepare lv rows salts) (build lv rows salts)

variable [LawfulMonad M] [LawfulMonadAttach M] (ok : CorrectTrees node leaf prepare cap answer)

private def SameOpening (x : H × List (Fold D E) × Openings D)
    (y : Committed D × List (Fold D E) × Openings D) :=
  related x.1 y.1 ∧ x.2 = y.2

include ok in
private theorem opening_eq (sch : List Level) (tape : List Bool)
    (h : H) (tree : Committed D) (init : related h tree)
    (c : OpeningCoins E) (r : OpeningResponse Row E) :
    Refines Eq (compileOpeningM saltBits low prepare cap answer sch tape h c r)
      (compileOpeningM (M := Id) saltBits low build Merkle.Tree.cap answersAt sch tape tree c r) := by
  unfold compileOpeningM compileReadsM
  refine Refines.bind_rel (SameOpening (E := E) cap answer) ?_ ?_
  · refine Refines.fold_rel _ _ _ ?_ _ ?_
    · rintro ⟨a,x,y⟩ ⟨b,u,v⟩ ⟨rep,eq⟩ ⟨⟨i,fc⟩,m⟩
      change (x,y) = (u,v) at eq
      cases eq
      dsimp only
      unfold consumeRequestM
      refine Refines.bind_rel related ?_ ?_
      · exact ok _ _ _
      intro a' b' next
      refine Refines.bind_rel Eq ?_ ?_
      · exact rep.2 _ _
      rintro o _ rfl
      refine Refines.pure_rel ?_
      exact ⟨next,by change (_,_) = (_,_); rw [next.1]⟩
    · exact ⟨init,rfl⟩
  · rintro ⟨a,x,y⟩ ⟨b,u,v⟩ ⟨rep,eq⟩
    change (x,y) = (u,v) at eq
    cases eq
    refine Refines.bind_eq ?_ ?_
    · exact rep.2 _ _
    · intro; exact Refines.pure_rel rfl

variable {S : Constraints}
include ok in
private theorem repetition_eq (sch : List Level) (tape : List Bool)
    (h : H) (tree : Committed D) (init : related h tree)
    (c : RepetitionCoins E S) (r : RepetitionResponse Row E E S) :
    Refines Eq (compileRepetitionM saltBits low prepare cap answer sch tape h c r)
      (compileRepetitionM (M := Id) saltBits low build Merkle.Tree.cap answersAt sch tape tree c r) := by
  unfold compileRepetitionM
  refine Refines.bind_eq ?_ ?_
  · exact opening_eq node leaf saltBits low prepare cap answer ok sch tape h tree init _ _
  · intro; exact Refines.pure_rel rfl

include ok in
/-- Local agreement of each prepared tree is enough for both repetitions,
even if answering the first changes the state used by the second. -/
theorem compileM_refines (sch : List Level) (tape : List Bool) (c : SessionCoins E S)
    (m : Transcript E S) :
    Refines Eq (compileM saltBits low prepare cap answer tape c m sch)
      (compile node leaf saltBits low tape c m sch) := by
  unfold compile
  unfold compileM
  refine Refines.bind_rel related ?_ ?_
  · exact ok _ _ _
  intro a b rep
  refine Refines.bind_eq ?_ ?_
  · exact repetition_eq node leaf saltBits low prepare cap answer ok _ _ a b rep _ _
  intro left
  refine Refines.bind_eq ?_ ?_
  · exact repetition_eq node leaf saltBits low prepare cap answer ok _ _ a b rep _ _
  intro right
  refine Refines.pure_rel ?_
  exact congrArg (fun root => SessionResponse.mk root left.2 right.2 (left.1,right.1)) rep.1

/-- In a total stateful implementation this is ordinary equality from every initial state. -/
theorem compileM_eq {σ G : Type} (make : Level → Codeword → List (List Bool) → StateM σ G)
    (root : G → List D) (query : G → Level → List Nat → StateM σ (Queried D))
    (correct : CorrectTrees node leaf make root query)
    (sch : List Level) (tape : List Bool) (c : SessionCoins E S) (m : Transcript E S) (s : σ) :
    ((compileM saltBits low make root query tape c m sch).run s).1 =
      compile node leaf saltBits low tape c m sch :=
  StateM.refines_iff.mp (compileM_refines node leaf saltBits low make root query correct sch tape c m) s

end implementation

/-! The compiler only uses the salt bits reserved for the shared root
and the two repetitions. The tape itself can be short. -/

variable (w : Nat)
local notation "sizes" => (fun l : Level => 2 ^ Level.d l * w)

private theorem saltsAt_take (sch : List Level) (t : List Bool) (j : Nat) (valid : j < sch.length)
    (n : Nat) (fits : (sch.map sizes).sum ≤ n) :
    saltsAt w sch (t.take n) j = saltsAt w sch t j := by
  simp only [saltsAt_eq]
  refine List.map_congr_left fun p hp => ?_
  have bound := Nat.le_trans (salt_end w sch j p valid (List.mem_range.mp hp)) fits
  rw [List.drop_take,List.take_take,Nat.min_eq_left (by omega)]

private theorem repetition_take (sch : List Level) (t : List Bool) (i : Nat) (hi : i < 2) :
    let m := (sch.map sizes).sum
    (repetitionTape w (t.take (saltOffset w sch 2)) i sch).take m =
      (repetitionTape w t i sch).take m := by
  simp only [repetitionTape,saltOffset,Nat.zero_mul,Nat.add_zero]
  generalize sch.map sizes = ns
  cases ns with
  | nil => simp
  | cons a as =>
    simp only [List.headD_cons,List.sum_cons,Nat.add_sub_cancel_left]
    by_cases short : t.length ≤ a
    · rw [List.take_of_length_le (show t.length ≤ a + 2 * as.sum by omega)]
    have count : i = 0 ∨ i = 1 := by omega
    rw [List.take_take,Nat.min_eq_left (by omega),List.drop_take,List.take_append,List.take_append,
      List.length_take,Nat.min_eq_left (by omega)]
    apply congrArg (List.append _)
    rw [List.take_take]
    rcases count with rfl | rfl <;> rw [Nat.min_eq_left (by omega)]

variable {E D H : Type} {M : Type → Type} [Monad M] (low : E → Nat)
    (prepare : Level → Codeword → List (List Bool) → M H)
    (cap : H → List D) (answer : H → Level → List Nat → M (Queried D))

private theorem opening_prefix (sch : List Level) {s t : List Bool}
    (same : s.take (sch.map sizes).sum = t.take (sch.map sizes).sum)
    (root : H) (c : OpeningCoins E) (r : OpeningResponse Row E) :
    compileOpeningM w low prepare cap answer sch s root c r =
      compileOpeningM w low prepare cap answer sch t root c r := by
  have step (xs : List ((Nat × FoldCoins E) × Fold Row E))
      (valid : ∀ x ∈ xs, x.1.1 + 1 < sch.length) (a : H × List (Fold D E) × Openings D) :
      xs.foldlM (fun u (x,m) => consumeM w low prepare cap answer sch s u x m) a =
      xs.foldlM (fun u (x,m) => consumeM w low prepare cap answer sch t u x m) a := by
    induction xs generalizing a with
    | nil => rfl
    | cons x xs ih =>
      have ok := valid x (by simp)
      have eq := congrArg (fun b => saltsAt w sch b (x.1.1 + 1)) same
      simp only [saltsAt_take w sch _ _ ok _ (Nat.le_refl _)] at eq
      have next := ih (fun y hy => valid y (List.mem_cons_of_mem _ hy))
      simp only [List.foldlM_cons,consumeM,consumeRequestM,publishM,eq] at next ⊢
      rw [show _ = _ from funext next]
  have valid : ∀ x ∈ (rounds sch c).zip r.folds, x.1.1 + 1 < sch.length := by
    rintro ⟨⟨i,fc⟩,m⟩ mem
    have lt := List.mem_range.mp (List.of_mem_zip (List.of_mem_zip mem).1).1
    change i < sch.length - 1 at lt
    change i+1 < sch.length
    omega
  rw [compileOpeningM_eq,compileOpeningM_eq,step _ valid]

private theorem trim_salts (sch levels : List Level) (positive : 0 < sch.length)
    (dims : sch.map sizes = levels.map sizes) (t : List Bool) :
    let s := t.take (saltOffset w levels 2)
    saltsAt w sch s 0 = saltsAt w sch t 0 ∧
      ∀ i < 2, ∀ h c r,
        compileOpeningM w low prepare cap answer sch (repetitionTape w s i levels) h c r =
        compileOpeningM w low prepare cap answer sch (repetitionTape w t i levels) h c r := by
  refine ⟨saltsAt_take w sch t 0 positive _ ?_, fun i hi => opening_prefix w low prepare cap answer sch ?_⟩
  · unfold saltOffset
    rw [dims]
    dsimp only
    omega
  · rw [dims]
    exact repetition_take w levels t i hi

/-- No effect of the compiler depends on extra salt bits. This includes
rejected queries and partial transcripts. Both repetitions share the root. -/
theorem compileM_take {S : Constraints} (sch : List Level) (positive : 0 < sch.length)
    (t : List Bool) (c : SessionCoins E S) (r : Transcript E S) :
    compileM w low prepare cap answer (t.take (saltOffset w sch 2)) c r sch =
      compileM w low prepare cap answer t c r sch := by
  obtain ⟨root,play⟩ := trim_salts w low prepare cap answer sch sch positive rfl t
  simp only [compileM,publishM,root,compileRepetitionM,play 0 (by decide),play 1 (by decide)]

variable [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
    (tauLeaf : Word → List Bool → D) (point : Nat → E)
    [Zero E] [Add E] [Mul E] (packing : Packing E)

/-- Masking changes the query count but preserves all table heights.
Pad commitments use separate salts carried with the masked tables. -/
theorem compileMasked_take {S : Constraints} (t : List Bool) (c : MaskedSessionCoins E S)
    (r : MaskedTables E S) :
    compileMasked node leaf tauLeaf w point low packing (t.take (tapeBits w S)) c r =
      compileMasked node leaf tauLeaf w point low packing t c r := by
  have pos : 0 < (hiddenSchedule S.m).length := by
    rw [hiddenSchedule_length]
    exact Nat.lt_of_lt_of_le (by decide) (levelsAt_ge _)
  have dims := map_hiddenSchedule S.m sizes (fun _ _ => rfl)
  obtain ⟨root,play⟩ := trim_salts (M := Id) w low (prepareTree node leaf) Merkle.Tree.cap answersAt _ _ pos dims t
  simp only [tapeBits,compileMasked,publish,publishM,root,compileRound,compileHidden,compileOpening,
    play 0 (by decide),play 1 (by decide)]

end Constructions.FlockTyped.IOP
