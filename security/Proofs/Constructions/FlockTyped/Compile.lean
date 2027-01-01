module

public import constructions.FlockTyped.Compile
public import Proofs.Constructions.State

/-! The concrete tree may be an index, a cache or a closure. Its cap
and its replies are the only observations made by the compiler. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity Common MonadAttach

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

end Constructions.FlockTyped.IOP
