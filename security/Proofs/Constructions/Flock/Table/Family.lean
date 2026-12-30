module

public import Proofs.Core.Game.Rerun

/-!
# One extractor for every statement

A table game's strategies and coins depend on its statement. `KnowledgeSound.family` turns an extractor at each
statement into one extractor for a prover that has a strategy, and coins, at every statement.
-/

@[expose] public section

namespace Verity.Security

namespace Extractor

variable {C C' T W : Type}

/-- An extractor that reruns on coins read through `φ`. -/
def mapCoins (φ : C → C') : Extractor C T W → Extractor C' T W
  | output w => output w
  | rerun c next => rerun (φ c) fun t => mapCoins φ (next t)

theorem extract_mapCoins (φ : C → C') (oracle : C' → T) :
    ∀ e : Extractor C T W, (e.mapCoins φ).extract oracle = e.extract fun c => oracle (φ c)
  | output _ => rfl
  | rerun c next => extract_mapCoins φ oracle (next (oracle (φ c)))

theorem reruns_mapCoins (φ : C → C') (oracle : C' → T) :
    ∀ e : Extractor C T W, (e.mapCoins φ).reruns oracle = e.reruns fun c => oracle (φ c)
  | output _ => rfl
  | rerun c next => congrArg (· + 1) (reruns_mapCoins φ oracle (next (oracle (φ c))))

end Extractor

open Classical in
/-- One extractor for a family of statements, from an extractor of exactly `Kr` reruns at each. The bound at `x` holds
whatever the coins and the seed are at the other statements. -/
theorem KnowledgeSound.family.{u} {X W T : Type} {Pv : X → Type u} {Co Sd : X → Type} [∀ x, Nonempty (Co x)] (R : X → W → Prop)
    (run : (x : X) → Pv x → Co x → T) (acc : X → T → Prop) (Kr : ℕ)
    (within : (x : X) → Pv x → (Co x × Sd x → Prop) → Prop)
    (h : ∀ x, KnowledgeSound (Statement := Unit) (Prover := Pv x) (Seed := Sd x) (fun _ w => R x w) id
      (fun P c _ => run x P c) (fun _ t => acc x t)
      (fun Ex => ∀ u seed oracle, (Ex u seed).reruns oracle = Kr) (fun P _ ev => within x P ev)) :
    KnowledgeSound (Statement := X) (Prover := (x : X) → Pv x) (Seed := (x : X) → Sd x) R id
      (fun P (c : (x : X) → Co x) x => run x (P x) (c x)) acc
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun P x ev => ∀ (c₀ : (x : X) → Co x) (s₀ : (x : X) → Sd x),
        within x (P x) fun r => ev (Function.update c₀ x r.1, Function.update s₀ x r.2)) := by
  let lift : (x : X) → Co x → (x' : X) → Co x' := fun x c =>
    Function.update (fun x' => Classical.arbitrary (Co x')) x c
  refine ⟨fun x seed => ((Classical.choose (h x)) () (seed x)).mapCoins (lift x), fun x seed oracle => ?_,
    fun P x c₀ s₀ => ?_⟩
  · rw [Extractor.reruns_mapCoins]
    exact (Classical.choose_spec (h x)).1 () (seed x) _
  · have hx := (Classical.choose_spec (h x)).2 (P x) ()
    simp only [Sound, id, Function.update_self, Extractor.extract_mapCoins, lift] at hx ⊢
    exact hx

end Verity.Security
