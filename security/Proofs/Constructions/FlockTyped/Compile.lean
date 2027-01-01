module

public import constructions.FlockTyped.Compile
public import Proofs.Constructions.State

/-! The concrete tree may be an index, a cache or a closure. Its cap
and its replies are the only observations made by the compiler. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity Common

variable {D E H σ : Type} [Inhabited D]
    (node : D → D → D) (leaf : Row → List Bool → D) (saltBits : Nat) (low : E → Nat)
    (prepare : Level → Codeword → List (List Bool) → StateM σ H)
    (cap : H → List D) (answer : H → Level → List Nat → StateM σ (Queried D))

def Represents (h : H) (tree : Committed D) : Prop :=
  cap h = tree.cap ∧ ∀ lv is s, ((answer h lv is).run s).1 = answersAt tree lv is

local notation "related" => Represents cap answer
local notation "build" => prepareTree node leaf
def CorrectTrees : Prop := ∀ lv rows salts s,
  related (((prepare lv rows salts).run s).1) (build lv rows salts)

variable (ok : CorrectTrees node leaf prepare cap answer)

private def SameOpening (x : H × List (Fold D E) × Openings D)
    (y : Committed D × List (Fold D E) × Openings D) :=
  related x.1 y.1 ∧ x.2 = y.2

include ok in
private theorem opening_eq (sch : List Level) (tape : List Bool)
    (h : H) (tree : Committed D) (init : related h tree)
    (c : OpeningCoins E) (r : OpeningResponse Row E) (s : σ) :
    ((compileOpeningM saltBits low prepare cap answer sch tape h c r).run s).1 =
      Id.run (compileOpeningM (M := Id) saltBits low build Merkle.Tree.cap answersAt sch tape tree c r) := by
  unfold compileOpeningM
  apply StateM.bind_rel (SameOpening (E := E) cap answer)
  · apply StateM.fold_rel
    · rintro ⟨a,x,y⟩ ⟨b,u,v⟩ ⟨rep,eq⟩ ⟨⟨i,fc⟩,m⟩ s
      change (x,y) = (u,v) at eq
      cases eq
      dsimp only
      unfold consumeM
      apply StateM.bind_rel related
      · exact ok _ _ _
      intro a' b' next t
      apply StateM.bind_rel Eq
      · exact rep.2 _ _
      rintro o _ rfl t
      exact ⟨next,by change (_,_) = (_,_); rw [next.1]⟩
    · exact ⟨init,rfl⟩
  · rintro ⟨a,x,y⟩ ⟨b,u,v⟩ ⟨rep,eq⟩
    change (x,y) = (u,v) at eq
    cases eq
    intro s
    apply StateM.bind_result
    · exact rep.2 _ _
    · intros; rfl

variable {S : Constraints}
include ok in
private theorem repetition_eq (sch : List Level) (tape : List Bool)
    (h : H) (tree : Committed D) (init : related h tree)
    (c : RepetitionCoins E S) (r : RepetitionResponse Row E E S) (s : σ) :
    ((compileRepetitionM saltBits low prepare cap answer sch tape h c r).run s).1 =
      Id.run (compileRepetitionM (M := Id) saltBits low build Merkle.Tree.cap answersAt sch tape tree c r) := by
  unfold compileRepetitionM
  apply StateM.bind_result
  · intro; apply opening_eq node leaf saltBits low prepare cap answer ok sch tape h tree init
  · intros; rfl

include ok in
/-- Local agreement of each prepared tree is enough for both repetitions,
even if answering the first changes the state used by the second. -/
theorem compileM_eq (sch : List Level) (tape : List Bool) (c : SessionCoins E S)
    (m : Transcript E S) (s : σ) :
    ((compileM saltBits low prepare cap answer tape c m sch).run s).1 =
      compile node leaf saltBits low tape c m sch := by
  unfold compile
  change _ = Id.run (compileM (M := Id) saltBits low build Merkle.Tree.cap answersAt tape c m sch)
  unfold compileM
  apply StateM.bind_rel related
  · exact ok _ _ _
  intro a b rep u
  apply StateM.bind_result
  · intro; apply repetition_eq node leaf saltBits low prepare cap answer ok _ _ a b rep
  intro left v
  apply StateM.bind_result
  · intro; apply repetition_eq node leaf saltBits low prepare cap answer ok _ _ a b rep
  intro right t
  exact congrArg (fun root => SessionResponse.mk root left.2 right.2 (left.1,right.1)) rep.1

end Constructions.FlockTyped.IOP
