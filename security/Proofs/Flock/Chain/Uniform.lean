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
* `TableStatement` and `knowledge_sound_uniform`: the instance for plain Flock tables.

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
theorem KnowledgeSound.family {X W T : Type} {Pv Co Sd : X → Type} [∀ x, Nonempty (Co x)] (R : X → W → Prop)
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

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

/-- **One table's statement with what `knowledge_sound` takes of it**: its schedule, its link layout and a
decoder meeting the list-decoding spec. -/
structure TableStatement (A : Arith F K) where
  S : Statement
  m : ℕ
  k0 : ℕ
  l₀ : Level
  l₁ : Level
  rest : List Level
  ext : ℕ
  hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  hm : 13 ≤ S.m
  ptLocal : ℕ
  mPts : ℕ
  hlay : S.LinkLayout ptLocal mPts
  dec : Oracle F → List (Message F k0 l₀.logCols)
  hdec : DecodesWithin A ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ dec

/-- The statement's compiled table game. -/
noncomputable abbrev TableStatement.game {A : Arith F K} (I : TableStatement A) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) : Game (OutC F D) :=
  tableC A H E I.S ⟨I.m, I.k0, I.l₀ :: I.l₁ :: I.rest, I.ext⟩ I.hm I.ptLocal I.mPts

noncomputable instance (g : Game (OutC F D)) : Nonempty (Coins g) := ⟨Coins.arb g⟩

open Classical in
/-- **Knowledge soundness of plain Flock tables, one extractor for every statement.** Statements are indexed
by `X`; the prover holds a strategy for each and the coins and seed a part for each. For every prover `P` and
statement `x`, whatever the coins and seed at the other statements, the verifier accepts at `x` while the
extractor returns no witness in `R x` with probability at most `ε_c⁻ + K·adv₀ + N₀/(e·K)` at `P x`. -/
theorem knowledge_sound_uniform (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    {X W : Type} (I : X → TableStatement A) (R : X → W → Prop) (f : (x : X) → Witness (I x).S.m → W)
    (hf : ∀ x z, (I x).S.Satisfies z → R x (f x z)) (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := X) (Prover := (x : X) → Strategy ((I x).game H E))
      (Seed := (x : X) → Fin Kr → Coins ((I x).game H E)) R id
      (fun P (c : (x : X) → Coins ((I x).game H E)) x => play ((I x).game H E) (P x) (c x))
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun P x ev => ∀ (c₀ : (x : X) → Coins ((I x).game H E)) (s₀ : (x : X) → Fin Kr → Coins ((I x).game H E)),
        mean (fun r : Tape ((I x).game H E) (P x) × (Fin Kr → Tape ((I x).game H E) (P x)) =>
            ind ev (Function.update c₀ x (embed _ (P x) r.1), Function.update s₀ x fun i => embed _ (P x) (r.2 i))) ≤
          epsCminus A H E (I x).S (I x).m (I x).k0 (I x).l₀ (I x).l₁ (I x).rest (I x).ext
              (fast100_shape (I x).S.m _ (I x).hsch).2.1 (I x).hm (I x).ptLocal (I x).mPts (P x) +
            (Kr * adv₀ A H E (I x).S ⟨(I x).m, (I x).k0, (I x).l₀ :: (I x).l₁ :: (I x).rest, (I x).ext⟩ (I x).hm
                (I x).ptLocal (I x).mPts (P x) +
              2 ^ (I x).l₀.logLen / (Real.exp 1 * Kr))) :=
  Security.KnowledgeSound.family (Pv := fun x => Strategy ((I x).game H E)) (Co := fun x => Coins ((I x).game H E))
    (Sd := fun x => Fin Kr → Coins ((I x).game H E)) R
    (fun x σ c => play ((I x).game H E) σ c) (fun _ out => out.accepted = true) Kr
    (fun x σ ev => mean (fun r : Tape ((I x).game H E) σ × (Fin Kr → Tape ((I x).game H E) σ) =>
        ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
      epsCminus A H E (I x).S (I x).m (I x).k0 (I x).l₀ (I x).l₁ (I x).rest (I x).ext
          (fast100_shape (I x).S.m _ (I x).hsch).2.1 (I x).hm (I x).ptLocal (I x).mPts σ +
        (Kr * adv₀ A H E (I x).S ⟨(I x).m, (I x).k0, (I x).l₀ :: (I x).l₁ :: (I x).rest, (I x).ext⟩ (I x).hm
            (I x).ptLocal (I x).mPts σ +
          2 ^ (I x).l₀.logLen / (Real.exp 1 * Kr)))
    fun x => knowledge_sound A hA H E (I x).S (I x).m (I x).k0 (I x).l₀ (I x).l₁ (I x).rest (I x).ext (I x).hsch
      (I x).hm (I x).ptLocal (I x).mPts (I x).hlay (I x).dec (I x).hdec (R x) (f x) (hf x) Kr hK

end FlockChain
