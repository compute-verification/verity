module

public import security.Definitions.Argument

/-! SPOT as a transformation of an argument. The prover sends stage-one
    commitments, receives the first sample, sends stage-two commitments
    and receives the second sample. A design then selects, from those
    public messages alone, the statements the base argument must
    establish, and the base argument runs once on each. SPOT reads the
    base argument only through its `run` and `accepts`, and the base
    argument reads nothing of SPOT. What the selected statements say, and
    what surviving them is worth, belong to the callers. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Sampled
universe u
variable {X W C₁ S₁ C₂ S₂ J Statement Witness V Coins T Tape Tape₁ Tape₂ : Type} {P : Type u}

/-- Which base statements a pair of samples selects, and each statement
    as a function of the public messages. A design that read anything
    else would let the prover choose what is proved. -/
structure Design (X C₁ S₁ C₂ S₂ J Statement : Type) where
  selected : X → S₁ → S₂ → List J
  statement : X → C₁ → S₁ → C₂ → S₂ → J → Statement

/-- A prover fixes its stage-one commitments before the first sample, its
    stage-two commitments given the first sample alone, and one base
    prover for each selected statement given both. -/
structure Prover (C₁ S₁ C₂ S₂ J : Type) (P : Type u) where
  first : C₁
  second : S₁ → C₂
  base : S₁ → S₂ → J → P

/-- The public messages in order, then one base transcript for each
    selected statement. -/
structure Transcript (C₁ S₁ C₂ S₂ T : Type) where
  first : C₁
  sample₁ : S₁
  second : C₂
  sample₂ : S₂
  proofs : List T

/-- The honest verifier sends its two samples as coins and runs the base
    verifier, on the same base coins for every selected statement. -/
def verifier (base : Coins → V) (c : S₁ × S₂ × Coins) : S₁ × S₂ × V :=
  (c.1, c.2.1, base c.2.2)

def run (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : P → V → Statement → T)
    (p : Prover C₁ S₁ C₂ S₂ J P) (v : S₁ × S₂ × V) (x : X) : Transcript C₁ S₁ C₂ S₂ T :=
  let second := p.second v.1
  ⟨p.first, v.1, second, v.2.1, (d.selected x v.1 v.2.1).map fun j =>
    base (p.base v.1 v.2.1 j) v.2.2 (d.statement x p.first v.1 second v.2.1 j)⟩

/-- A verifier that chooses each sample, and then its base verifier,
    from the commitments it has seen. -/
structure Chooser (C₁ S₁ C₂ S₂ V : Type) where
  first : C₁ → S₁
  second : C₁ → C₂ → S₂
  base : C₁ → C₂ → V

/-- A run against a chooser is the run on the samples it chooses. -/
def play (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : P → V → Statement → T)
    (p : Prover C₁ S₁ C₂ S₂ J P) (v : Chooser C₁ S₁ C₂ S₂ V) (x : X) : Transcript C₁ S₁ C₂ S₂ T :=
  run d base p (v.first p.first, v.second p.first (p.second (v.first p.first)),
    v.base p.first (p.second (v.first p.first))) x

/-- Every selected statement has its own accepting base transcript. -/
def accepts (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : Statement → T → Prop) (x : X)
    (t : Transcript C₁ S₁ C₂ S₂ T) : Prop :=
  t.proofs.length = (d.selected x t.sample₁ t.sample₂).length ∧
    ∀ p ∈ (d.selected x t.sample₁ t.sample₂).zip t.proofs,
      base (d.statement x t.first t.sample₁ t.second t.sample₂ p.1) p.2

/-- What the honest prover computes from its private input: both stages
    of commitments and the witness of each selected statement. -/
structure Honest (X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness : Type) where
  first : X → W → Tape₁ → C₁
  second : X → W → Tape₁ → S₁ → Tape₂ → C₂
  witness : X → W → Tape₁ → S₁ → Tape₂ → S₂ → J → Witness

/-- The honest prover on one tape: the randomness of each stage and one
    base tape for each statement. -/
def Honest.prover (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness) (d : Design X C₁ S₁ C₂ S₂ J Statement)
    (base : Statement → Witness → Tape → P) (x : X) (w : W) (ρ : Tape₁ × Tape₂ × (J → Tape)) :
    Prover C₁ S₁ C₂ S₂ J P where
  first := h.first x w ρ.1
  second s₁ := h.second x w ρ.1 s₁ ρ.2.1
  base s₁ s₂ j := base (d.statement x (h.first x w ρ.1) s₁ (h.second x w ρ.1 s₁ ρ.2.1) s₂ j)
    (h.witness x w ρ.1 s₁ ρ.2.1 s₂ j) (ρ.2.2 j)

/-- Both stages of the honest prover's commitments when the first sample
    is chosen from the stage-one commitments. -/
def Honest.commitments (h : Honest X W Tape₁ S₁ Tape₂ S₂ C₁ C₂ J Witness) (x : X) (w : W) (first : C₁ → S₁)
    (ρ : Tape₁ × Tape₂) : C₁ × C₂ :=
  (h.first x w ρ.1, h.second x w ρ.1 (first (h.first x w ρ.1)) ρ.2)

variable {Dist : Type → Type} [Monad Dist]

/-- Closeness of distributions with an additive error, as far as a
    composition reads it. Statistical distance in any fixed unit is one
    model, and equality with every error is another. -/
structure Closeness (Dist : Type → Type) [Monad Dist] where
  close : {α : Type} → Nat → Dist α → Dist α → Prop
  refl : ∀ {α : Type} (p : Dist α), close 0 p p
  mono : ∀ {α : Type} {a b : Nat} {p q : Dist α}, a ≤ b → close a p q → close b p q
  trans : ∀ {α : Type} {a b : Nat} {p q r : Dist α}, close a p q → close b q r → close (a + b) p r
  bind : ∀ {α β : Type} {a b : Nat} {p q : Dist α} {f g : α → Dist β},
    close a p q → (∀ x, close b (f x) (g x)) → close (a + b) (p >>= f) (q >>= g)

/-- Hiding. One simulator reproduces the distribution of the commitment
    messages from the shape of what was committed. For SPOT against the
    honest verifier the shape is the statement and the first sample, which
    fix the slots and sizes. Against a verifier that chooses its first
    sample from the stage-one commitments, the value and the shape also
    hold that choice (`Honest.commitments`): the same definition, and a
    stronger property. -/
def Hiding {Value Shape C : Type} (shape : Value → Shape) (commit : Value → Tape → C) (tape : Dist Tape)
    (efficient : (Shape → Dist C) → Prop) (close : Dist C → Dist C → Prop) : Prop :=
  Simulated (Auditor := Unit) (fun _ (_ : Shape) (v : Value) => commit v <$> tape) (fun u v => shape v = u)
    efficient close

/-- The base tapes of the selected statements are independent draws,
    independent of the randomness of both stages, which may decide which
    statements are selected. -/
def Independent (tapes : Dist (Tape₁ × Tape₂ × (J → Tape))) (stages : Dist (Tape₁ × Tape₂)) (tape : Dist Tape)
    (selected : Tape₁ × Tape₂ → List J) : Prop :=
  (fun ρ => (ρ.1, ρ.2.1, (selected (ρ.1, ρ.2.1)).map ρ.2.2)) <$> tapes =
    stages >>= fun a => ((selected a).mapM fun _ => tape) >>= fun ts => pure (a.1, a.2, ts)

/-- The rest of a simulated view once both stages of commitments are
    fixed: a simulated base transcript for each statement the samples
    select over those commitments. -/
def extend (d : Design X C₁ S₁ C₂ S₂ J Statement) (base : Statement × Coins → Dist T)
    (r : X × (S₁ × S₂ × Coins)) (c : C₁ × C₂) : Dist (Transcript C₁ S₁ C₂ S₂ T) :=
  ((d.selected r.1 r.2.1 r.2.2.1).mapM fun j => base (d.statement r.1 c.1 r.2.1 c.2 r.2.2.1 j, r.2.2.2)) >>=
    fun proofs => pure ⟨c.1, r.2.1, c.2, r.2.2.1, proofs⟩

/-- SPOT's simulator. It reads the statement and the coins and nothing
    else: the shape of the commitments, the indices the samples select,
    and the selected statements over its own simulated commitments. -/
def simulator (d : Design X C₁ S₁ C₂ S₂ J Statement) (commitments : X × S₁ → Dist (C₁ × C₂))
    (base : Statement × Coins → Dist T) (r : X × (S₁ × S₂ × Coins)) : Dist (Transcript C₁ S₁ C₂ S₂ T) :=
  commitments (r.1, r.2.1) >>= extend d base r

end Verity.Security.Sampled
