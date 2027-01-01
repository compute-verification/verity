module

public import Proofs.Constructions.FlockTyped.Reruns
public import security.Proofs.Argument

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Security

/-- The extractor can do its own parsing. The verifier only has to agree
on supported challenges, and the parser sees exactly the raw transcript
returned by each rerun. -/
theorem knowledgeSound_parse {P C W T R : Type}
    (run : P → C → T) (parse : T → R)
    {relation : Unit → W → Prop} {test : Unit → R → Prop} {check : Unit → T → Prop}
    {within : P → Unit → (C × List C → Prop) → Prop}
    (valid : C → Prop)
    (agree : ∀ p c x, valid c → (check x (run p c) ↔ test x (parse (run p c))))
    (support : ∀ p x bad bad', (∀ r : C × List C, valid r.1 → (bad r ↔ bad' r)) →
      within p x bad → within p x bad')
    (sound : KnowledgeSound relation id (fun p c _ => parse (run p c)) test UsesSeed within) :
    KnowledgeSound relation id (fun p c _ => run p c) check UsesSeed within := by
  obtain ⟨E,seed,ok⟩ := sound
  refine ⟨fun x r => (E x r).comap parse, ?_, ?_⟩
  · intro x r f g h
    rw [Extractor.extract_comap, Extractor.extract_comap]
    exact seed x r _ _ fun c hc => congrArg parse (h c hc)
  intro p x
  unfold Sound at ok ⊢
  refine support p x _ _ ?_ (ok p x)
  intro r hr
  simp only [id_eq, agree p r.1 x hr, Extractor.extract_comap]

end Constructions.FlockTyped
