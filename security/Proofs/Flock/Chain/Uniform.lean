import Proofs.Flock.Chain.Knowledge

/-!
# One extractor for every statement

`Security.KnowledgeSound` asks for one extractor before the prover and the statement. A table game's
strategies and coins depend on its statement, so `knowledge_sound` is stated at one statement with
`Statement := Unit`. This module gives the instance over a family of statements.

* **The prover** is a strategy for every statement, `(x : X) → Pv x`; **the coins** are coins for every
  statement, `(x : X) → Co x`; a run at `x` reads both at `x`. No run refuses: a prover has a strategy at
  each statement, so no statement is mismatched.
* `KnowledgeSound.family`: if every statement has an extractor of exactly `Kr` reruns with the bound
  `within x`, one extractor serves them all. At `x` it runs `x`'s extractor on the seed's part for `x`,
  and reruns on coins that are the chosen ones at `x` and arbitrary elsewhere (`Extractor.mapCoins`).
  The bound at `x` is `within x` at the prover's strategy for `x`, whatever the coins and seed elsewhere.
* `knowledge_sound_uniform`: the instance for plain Flock tables (`PlainTable`).

`Security.KnowledgeSound` itself needs no change.
-/

set_option autoImplicit false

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
/-- **One extractor for a family of statements**, from an extractor of exactly `Kr` reruns at each. -/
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

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

noncomputable instance {β : Type} (g : Game β) : Nonempty (Coins g) := ⟨Coins.arb g⟩

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

open Classical in
/-- **Knowledge soundness of plain Flock tables, one extractor for every statement**, under any leaf scheme.
Statements are indexed by `X`; the prover holds a strategy for each and the coins and seed a part for each. For every
prover `P` and statement `x`, whatever the coins and seed at the other statements, the verifier accepts at `x` while
the extractor returns no witness in `R x` with probability at most `ε_know(P x, reruns)`. At `x` the extractor is
`x`'s (`rerunAll reruns seed answer`, `listAll` its decoder), and makes exactly `reruns` reruns. -/
theorem knowledge_sound_uniform {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) {X W : Type} (I : X → PlainTable A) (R : X → W → Prop)
    (f : (x : X) → Witness (I x).S.m → W) (hf : ∀ x z, (I x).S.Satisfies z → R x (f x z)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := X) (Prover := (x : X) → Strategy ((I x).game H E Lf))
      (Seed := (x : X) → Fin reruns → Coins ((I x).game H E Lf)) R id
      (fun P (c : (x : X) → Coins ((I x).game H E Lf)) x => play ((I x).game H E Lf) (P x) (c x))
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun P x ev => ∀ (c₀ : (x : X) → Coins ((I x).game H E Lf))
          (s₀ : (x : X) → Fin reruns → Coins ((I x).game H E Lf)),
        mean (fun r : Tape ((I x).game H E Lf) (P x) × (Fin reruns → Tape ((I x).game H E Lf) (P x)) =>
            ind ev (Function.update c₀ x (embed _ (P x) r.1), Function.update s₀ x fun i => embed _ (P x) (r.2 i))) ≤
          (I x).knowledgeError H E Lf (P x) reruns) :=
  Security.KnowledgeSound.family (Pv := fun x => Strategy ((I x).game H E Lf))
    (Co := fun x => Coins ((I x).game H E Lf)) (Sd := fun x => Fin reruns → Coins ((I x).game H E Lf)) R
    (fun x σ c => play ((I x).game H E Lf) σ c) (fun _ out => out.accepted = true) reruns
    (fun x σ ev => mean (fun r : Tape ((I x).game H E Lf) σ × (Fin reruns → Tape ((I x).game H E Lf) σ) =>
        ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ (I x).knowledgeError H E Lf σ reruns)
    fun x => (rerun_sound hA H E Lf (I x) (listAll A (I x).sch) (listAll_decodes A (I x).sch) (R x) (f x) (hf x) reruns
      hK).knowledgeSound _ fun _ _ _ => reruns_rerunAll _ _ _ _

end FlockChain
