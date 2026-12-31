module

public import Proofs.Constructions.FlockTyped.FrontCount
public import Proofs.Constructions.FlockTyped.ConversationLaw
public import Proofs.Constructions.FlockTyped.CausalTurns
public import Proofs.Constructions.FlockTyped.SessionCausal

/-! The common challenge order of plain and masked front checks. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E : Type} [Field E] {S : Constraints}
  (reply : FrontDraw E S → ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S)

/-- Read each message at its challenge prefix. The remaining challenges
are set to zero. For a causal family the choice has no effect. -/
def FrontMoves.ofReplies : FrontMoves E S where
  rows o :=
    let f := reply (o, 0, 0, 0, 0, 0, 0, 0); (f.1.rowAB, f.1.rowC)
  rounds o z r := (reply (o, z, r, 0, 0, 0, 0, 0)).1.rounds
  ab o z r := let f := reply (o, z, r, 0, 0, 0, 0, 0); (f.1.a, f.1.b)
  lrounds o z r ab lr :=
    (reply (o, z, r, ab, lr, 0, 0, 0)).2.1.rounds
  row o z r ab lr := (reply (o, z, r, ab, lr, 0, 0, 0)).2.1.row
  slices o z r ab lr last p :=
    (reply (o, z, r, ab, lr, last, p, 0)).2.2.slices

def frontChallenges (t : FrontDraw E S) :
    ZerocheckCoins E S × LincheckCoins E S × RingSwitchCoins E S :=
  let c := frontCoins (zeroOpeningCoins S.m) t
  (c.zerocheck, c.lincheck, c.ringSwitch)

variable (coin : Codec E) (numberBits : Nat)
  (F : ∀ t u, (frontPhase coin numberBits S).Follows
    (frontChallenges t) (frontChallenges u) (reply t) (reply u))

include F in
theorem FrontMoves.ofReplies_causal : (FrontMoves.ofReplies reply).Causal := by
  refine ⟨fun o z r r' i agree => ?_, fun o z ρ ab r r' i agree => ?_, fun o z ρ ab lr last p p' k agree => ?_⟩
  · have := F (o, z, r, 0, 0, 0, 0, 0) (o, z, r', 0, 0, 0, 0, 0)
    simp only [frontChallenges, frontCoins, phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [FrontMoves.ofReplies]
    exact this.1.2.1 i (before_congr agree)
  · have := F (o, z, ρ, ab, r, 0, 0, 0) (o, z, ρ, ab, r', 0, 0, 0)
    simp only [frontChallenges, frontCoins, phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [FrontMoves.ofReplies]
    exact this.2.1.1 i (before_congr agree)
  · have := F (o, z, ρ, ab, lr, last, p, 0) (o, z, ρ, ab, lr, last, p', 0)
    simp only [frontChallenges, frontCoins, phase, true_and, and_true, implies_true, forall_const] at this
    dsimp only [FrontMoves.ofReplies]
    exact this.2.2 k (before_congr agree)

include F in
theorem FrontMoves.ofReplies_response {Digest : Type} (op : OpeningResponse Digest E)
    (t : FrontDraw E S) :
    let m := (FrontMoves.ofReplies reply).response op t
    reply t = (m.zerocheck, m.lincheck, m.ringSwitch) := by
  have z := F (t.1, 0, 0, 0, 0, 0, 0, 0) t
  have zr := F (t.1, t.2.1, t.2.2.1, 0, 0, 0, 0, 0) t
  have l := F (t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2.1, 0, 0, 0) t
  have r := F (t.1, t.2.1, t.2.2.1, t.2.2.2.1, t.2.2.2.2.1, t.2.2.2.2.2.1, t.2.2.2.2.2.2.1, 0) t
  simp only [frontChallenges, frontCoins, phase, true_and, and_true, implies_true, forall_const] at z zr l r
  simp only [FrontMoves.response, FrontMoves.ofReplies]
  obtain ⟨e₁, e₂⟩ := Prod.mk.inj z.1.1
  obtain ⟨e₃, e₄⟩ := Prod.mk.inj zr.1.2.2
  rw [e₁, e₂, funext zr.1.2.1, e₃, e₄, funext l.2.1.1, l.2.1.2, funext r.2.2]

end Constructions.FlockTyped
