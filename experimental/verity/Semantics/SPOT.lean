import verity.Semantics.Parties
namespace Verity
open Party Protocol Parties

namespace SPOT

/-- One assignment explains every selected block. Only the boundaries
    must open and only the selected equations must hold. -/
def sampled {I Block Trace : Type} (ids : I → Block)
    (opens correct : Block → Trace → Prop) : Prop :=
  ∃ τ, ∀ i, opens (ids i) τ ∧ correct (ids i) τ

/-- The claim depends on which blocks were selected. Order and
    repetitions can still matter to the sampler and the proof transcript. -/
theorem sampled_iff {I J Block Trace : Type} {ids : I → Block} {other : J → Block}
    (same : ∀ b, (∃ i, ids i = b) ↔ ∃ j, other j = b)
    (opens correct : Block → Trace → Prop) :
    sampled ids opens correct ↔ sampled other opens correct := by
  apply exists_congr
  intro τ
  constructor
  · intro h j
    obtain ⟨i,eq⟩ := (same _).mpr ⟨j,rfl⟩
    rw [← eq]
    exact h i
  · intro h i
    obtain ⟨j,eq⟩ := (same _).mp ⟨i,rfl⟩
    rw [← eq]
    exact h j

/-- Fix one message before revealing the challenge that selects from it.
    The caller decides what both endpoints compute from those two words. -/
def level {O : Inputs} {D W S : Type} (c b : Nat)
    (commit : D → W → Message c) (derive : D → Bits c → Bits b → S) :
    Protocol O (Parties D W) (Parties S W) :=
  route d with
    root ← publish c := commit d;
    member ← random b;
    return mapShared => derive d root member

variable {O : Inputs} {D W S V : Type} (a c b : Nat)
  (commit : D → Bits a → W → Message c)
  (derive : D → Bits a → Bits c → Bits b → Option S)

def sample : Protocol O (Parties D W) (Parties (Option S) W) :=
  (random a).andThen (level c b
    (fun (group,d) => commit d group)
    (fun (group,d) => derive d group))

def audit (project : S → W → V) (proof : Protocol O (Parties S V) Done) : Protocol O (Parties D W) Done :=
  (sample a c b commit derive).andThen (prove project proof)

/-- Read the two challenges, intermediate commitment and proof in order. -/
structure Transcript (A M B H : Type) where
  group : A
  commitment : M
  member : B
  proof : H

def messages {A M B H : Type} (t : (A × M × B) × H) : Transcript A M B H :=
  ⟨t.1.1,t.1.2.1,t.1.2.2,t.2⟩

theorem checked (project : S → W → V) (proof : Protocol O (Parties S V) Done) (d : D)
    (t : (audit a c b commit derive project proof).order.Seen verifier) :
    let m := messages t
    (audit a c b commit derive project proof).verify d t = true ↔
      ∃ claim, derive d m.group m.commitment m.member = some claim ∧ proof.verify claim m.proof = true := by
  intro m
  exact valid project proof (derive d m.group m.commitment m.member) m.proof

theorem agreement : Parties.agree (sample (O := O) a c b commit derive) := fun _ _ _ => rfl

end SPOT
end Verity
