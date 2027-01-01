module

public import security.Proofs.Argument
public import Proofs.Constructions.FlockTyped.Reruns

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Security

/-- Parsing a rerun locally cannot add oracle queries. -/
theorem UsesSeed.comap {C T U W : Type} {e : Unit → List C → Extractor C T W}
    (uses : UsesSeed e) (read : U → T) : UsesSeed fun x seed => (e x seed).comap read := by
  intro x seed f g agree
  rw [Extractor.extract_comap, Extractor.extract_comap]
  exact uses x seed _ _ fun c hc => congrArg read (agree c hc)

/-- Recover the extractor's observations only on the challenge support.
No equality on unsupported reruns is needed when the seed confines all queries. -/
theorem Network.readOn {P C T U W : Type} (valid : C → Prop) (read : U → T)
    {play : P → C → Unit → T} {record : P → C → Unit → U}
    {relation : Unit → W → Prop} {accepts : Unit → T → Prop}
    {within : P → Unit → (C × List C → Prop) → Prop}
    (replay : ∀ p c x, valid c → read (record p c x) = play p c x)
    (localBound : ∀ p x bad bad', (∀ r : C × List C, valid r.1 → (∀ c ∈ r.2, valid c) →
      (bad r ↔ bad' r)) → within p x bad → within p x bad')
    (h : KnowledgeSound relation id play accepts UsesSeed within) :
    KnowledgeSound relation id record (fun x t => accepts x (read t)) UsesSeed within := by
  obtain ⟨E,uses,sound⟩ := h
  refine ⟨fun x seed => (E x seed).comap read,?_,fun p x => ?_⟩
  · exact uses.comap read
  refine localBound p x _ _ ?_ (sound p x)
  intro r hc hs
  have same := uses x r.2 (fun c => read (record p c x)) (fun c => play p c x)
    (fun c h => replay p c x (hs c h))
  simp only [id_eq,Extractor.extract_comap,replay p r.1 x hc,same]

end Constructions.FlockTyped
