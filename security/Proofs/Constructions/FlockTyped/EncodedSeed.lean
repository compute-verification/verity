module
public import Proofs.Constructions.FlockTyped.ReadOn

@[expose] public section
set_option autoImplicit false

namespace Verity.Security.Extractor

variable {C B T W : Type}

/-- Issue the same queries through an encoding of the verifier challenges. -/
def mapChallenges (write : C → B) : Extractor C T W → Extractor B T W
  | output w => output w
  | rerun c next => rerun (write c) fun t => (next t).mapChallenges write

theorem extract_mapChallenges (write : C → B) (oracle : B → T) :
    ∀ E : Extractor C T W, (E.mapChallenges write).extract oracle = E.extract (oracle ∘ write)
  | output _ => rfl
  | rerun c next => extract_mapChallenges write oracle (next (oracle (write c)))

end Verity.Security.Extractor

namespace Constructions.FlockTyped.UsesSeed
open Verity.Security

variable {C B T W : Type} [DecidableEq B] (write : C → B) (read : B → C)
    (E : Unit → List C → Extractor C T W)

/-- Refuse a malformed seed. On canonical seeds, translate every query,
including adaptive queries, while keeping the same answer type. -/
def encode (x : Unit) (bs : List B) : Extractor B T W :=
  if ∀ b ∈ bs, write (read b) = b then (E x (bs.map read)).mapChallenges write
  else .output none

theorem encoded (uses : UsesSeed E) : UsesSeed (encode write read E) := by
  intro x seed f g agree
  unfold encode
  split
  · rename_i good
    rw [Extractor.extract_mapChallenges,Extractor.extract_mapChallenges]
    apply uses
    intro c hc
    obtain ⟨b,hb,rfl⟩ := List.mem_map.mp hc
    simpa only [Function.comp_apply,good b hb] using agree b hb
  · rfl

theorem extract_encode (uses : UsesSeed E) (x : Unit) (seed : List C)
    (good : ∀ c ∈ seed, read (write c) = c) (oracle : C → T)
    (other : B → T) (agree : ∀ c ∈ seed, other (write c) = oracle c) :
    (encode write read E x (seed.map write)).extract other =
      (E x seed).extract oracle := by
  have canon : ∀ b ∈ seed.map write, write (read b) = b := by
    intro b hb
    obtain ⟨c,hc,rfl⟩ := List.mem_map.mp hb
    rw [good c hc]
  rw [encode,ite_eq_left canon,Extractor.extract_mapChallenges,List.map_map,
    List.map_congr_left (f := read ∘ write) (g := id) good,List.map_id]
  exact uses _ _ _ _ agree

end Constructions.FlockTyped.UsesSeed

namespace Constructions.FlockTyped.Network
open Verity.Security

/-- Transport knowledge soundness through a challenge encoding. The
decoder and transcript recovery laws are needed only on sampled inputs.
All error events are measured on the image of the original experiment. -/
theorem encodeChallenges {P C B T U W : Type} [DecidableEq B]
    (valid : C → Prop) (write : C → B) (read : B → C) (restore : U → T)
    {play : P → C → Unit → T} {record : P → B → Unit → U}
    {relation : Unit → W → Prop} {accepts : Unit → T → Prop} {check : Unit → U → Prop}
    {within : P → Unit → (C × List C → Prop) → Prop}
    (back : ∀ c, valid c → read (write c) = c)
    (replay : ∀ p c x, valid c → restore (record p (write c) x) = play p c x)
    (verdict : ∀ p c x, valid c → (check x (record p (write c) x) ↔ accepts x (play p c x)))
    (localBound : ∀ p x bad bad', (∀ r : C × List C, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within p x bad → within p x bad')
    (h : KnowledgeSound relation id play accepts UsesSeed within) :
    KnowledgeSound relation id record check UsesSeed (fun p x bad =>
      within p x (fun r => bad (Prod.map write (List.map write) r))) := by
  obtain ⟨E,uses,sound⟩ := h
  refine ⟨fun x bs => (UsesSeed.encode write read E x bs).comap restore,?_,fun p x => ?_⟩
  · intro x bs f g agree
    rw [Extractor.extract_comap,Extractor.extract_comap]
    exact UsesSeed.encoded write read E uses x bs _ _ fun b hb => congrArg restore (agree b hb)
  refine localBound p x _ _ ?_ (sound p x)
  intro r hc hs
  simp only [Prod.map,id_eq,Extractor.extract_comap,verdict p r.1 x hc]
  rw [UsesSeed.extract_encode write read E uses x r.2 (fun c h => back c (hs c h))
    (fun c => play p c x) (fun b => restore (record p b x)) (fun c h => replay p c x (hs c h))]

end Constructions.FlockTyped.Network
