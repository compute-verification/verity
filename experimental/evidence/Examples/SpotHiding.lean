module

import all Init.Data.Array.Basic
public import security.Proofs.Protocols.Sampled
public import verity.protocols.proof.SPOT
public import security.Properties.Argument

/-! SPOT's zero knowledge on two negations of one private bit. Stage one
    commits to the input and the output, stage two to the middle gate, and
    the second sample selects one negation. The base argument shows that
    two commitments hold complementary bits by sending the XOR of their
    pads. Outcomes are counted as lists and compared up to order.

    With a one-time pad as the commitment the view is simulated exactly
    from the statement and the coins. With a commitment that publishes its
    pad, which binds the bit, no simulator exists. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Examples.SpotHiding
open Security Security.Sampled

/-! ## Outcomes as lists -/

/-- Equally likely outcomes, with repetition. -/
local instance : Monad List where
  pure a := [a]
  bind l f := l.flatMap f
  map f l := l.map f

local instance : LawfulMonad List := LawfulMonad.mk' List
  (id_map := fun x => List.map_id x)
  (pure_bind := fun a f => List.flatMap_singleton f a)
  (bind_assoc := fun x f g => List.flatMap_assoc)
  (bind_pure_comp := fun f x => by
    show x.flatMap (fun a => [f a]) = x.map f
    induction x with
    | nil => rfl
    | cons a x ih => simp [List.flatMap_cons, ih])

theorem flatMap_perm {A B : Type} (l : List A) (f g : A → List B) (each : ∀ a, (f a).Perm (g a)) :
    (l.flatMap f).Perm (l.flatMap g) := by
  induction l with
  | nil => exact List.Perm.refl _
  | cons a l ih =>
    rw [List.flatMap_cons, List.flatMap_cons]
    exact (each a).append ih

/-- Exact closeness: the same outcomes with the same counts. -/
def exact : Closeness List where
  close _ p q := p.Perm q
  refl p := List.Perm.refl p
  mono _ h := h
  trans h h' := h.trans h'
  bind h each := (List.Perm.flatMap_right _ h).trans (flatMap_perm _ _ _ each)

/-! ## The protocol -/

variable {C : Type} (commit : Bool → Bool → C)

/-- A base statement: commitments to the input and output of one
    negation. Its witness is the input bit and both pads. -/
def relation (s : C × C) (a : Bool × Bool × Bool) : Prop :=
  s.1 = commit a.1 a.2.1 ∧ s.2 = commit (!a.1) a.2.2

/-- The base prover's one message: the XOR of the pads. -/
def baseHonest (_ : C × C) (a : Bool × Bool × Bool) (_ : Unit) : Bool := a.2.1 ^^ a.2.2

def baseRun (p : Bool) (_ : Unit) (_ : C × C) : Bool := p

/-- The second sample selects the first or the second negation, and the
    statement lists the commitments of its input and output. -/
def design : Design Unit (C × C) Unit C (Fin 2) Unit (C × C) where
  selected _ _ _ := [()]
  statement _ c₁ _ c₂ k _ := if k.val = 0 then (c₁.1, c₂) else (c₂, c₁.2)

/-- On private bit w: input w, middle !w, output w, each under its pad. -/
def honest : Honest Unit Bool (Bool × Bool) Unit Bool (Fin 2) (C × C) C Unit (Bool × Bool × Bool) where
  first _ w ρ := (commit w ρ.1, commit w ρ.2)
  second _ w _ _ ρ := commit (!w) ρ
  witness _ w ρ₁ _ ρ₂ k _ := if k.val = 0 then (w, ρ₁.1, ρ₂) else (!w, ρ₂, ρ₁.2)

def bits : List Bool := [false, true]

/-- The pads of both stages, uniform. -/
def stages : List ((Bool × Bool) × Bool) := bits.flatMap fun a => bits.flatMap fun b => bits.map fun c => ((a, b), c)

def tapes : List ((Bool × Bool) × Bool × (Unit → Unit)) := stages.map fun a => (a.1, a.2, fun _ => ())

theorem related (w : Bool) (ρ₁ : Bool × Bool) (ρ₂ : Bool) (k : Fin 2) :
    relation commit ((design (C := C)).statement () ((honest commit).first () w ρ₁) () ((honest commit).second () w ρ₁ () ρ₂) k ())
      ((honest commit).witness () w ρ₁ () ρ₂ k ()) := by
  simp only [design, honest, relation]
  split <;> simp

theorem independent : Independent tapes stages [()] (fun _ => [()]) := by
  unfold Independent
  decide

/-! ## A one-time pad hides -/

def mask (v pad : Bool) : Bool := v ^^ pad

/-- The base argument is special honest-verifier zero knowledge: the
    statement fixes the XOR of the pads. -/
theorem base_shvzk : SHVZK (relation mask) baseHonest (fun _ : Unit => ()) baseRun [()]
    (fun sim => sim = fun r => [!(r.1.1 ^^ r.1.2)]) (exact.close 0) := by
  refine fun _ => ⟨_, rfl, fun u w related => ?_⟩
  obtain ⟨⟨a, b⟩, _⟩ := u
  obtain ⟨v, p, q⟩ := w
  obtain ⟨ha, hb⟩ := related
  change a = (v ^^ p) at ha
  change b = (!v ^^ q) at hb
  subst ha hb
  cases v <;> cases p <;> cases q <;> exact List.Perm.refl _

theorem uniform (w : Bool) : (stages.map fun ρ => ((mask w ρ.1.1, mask w ρ.1.2), mask (!w) ρ.2)).Perm
    (stages.map fun a => (a.1, a.2)) := by
  cases w <;> decide

/-- Both stages of commitments are uniform bits whatever the private bit. -/
theorem hides : Hiding (Value := {_xw : Unit × Bool // True} × Unit) (fun v => (v.1.1.1, v.2))
    (fun v ρ => ((honest mask).first v.1.1.1 v.1.1.2 ρ.1, (honest mask).second v.1.1.1 v.1.1.2 ρ.1 v.2 ρ.2)) stages
    (fun sim => sim = fun _ => stages.map fun a => (a.1, a.2)) (exact.close 0) := by
  refine fun _ => ⟨_, rfl, fun _ v _ => ?_⟩
  obtain ⟨⟨⟨_, w⟩, _⟩, _⟩ := v
  exact uniform w

/-- **SPOT over the base argument is special honest-verifier zero
    knowledge.** The simulator draws uniform bits for the three
    commitments and computes each selected statement's proof from them. -/
theorem shvzk : SHVZK (fun (_ : Unit) (_ : Bool) => True) ((honest mask).prover design baseHonest)
    (verifier fun _ : Unit => ()) (run design baseRun) tapes
    (fun sim => sim = simulator design (fun _ => stages.map fun a => (a.1, a.2)) fun r => [!(r.1.1 ^^ r.1.2)])
    (exact.close 0) := by
  have composed := Security.Sampled.shvzk exact (relation mask) baseHonest (fun _ : Unit => ()) baseRun [()] _ base_shvzk
    design (honest mask) (fun _ _ => True) (fun _ w _ ρ₁ _ ρ₂ k _ _ => related mask w ρ₁ ρ₂ k) (n := 1)
    (fun _ _ _ => Nat.le_refl 1) stages tapes (fun _ _ _ => independent) _ hides
  intro auditor
  obtain ⟨sim, ⟨commitments, proofs, rfl, rfl, rfl⟩, close⟩ := composed auditor
  exact ⟨_, rfl, close⟩

/-! ## Against a verifier that chooses its samples

    A variant with a first sample of two outcomes: it flips the pad of
    the stage-two commitment. The verifier may choose it from the stage-one
    commitments, and the negation to open from all three. -/

def flipped : Honest Unit Bool (Bool × Bool) Bool Bool (Fin 2) (Bool × Bool) Bool Unit (Bool × Bool × Bool) where
  first _ w ρ := (mask w ρ.1, mask w ρ.2)
  second _ w _ s ρ := mask (!w) (ρ ^^ s)
  witness _ w ρ₁ s ρ₂ k _ := if k.val = 0 then (w, ρ₁.1, ρ₂ ^^ s) else (!w, ρ₂ ^^ s, ρ₁.2)

def chosen : Design Unit (Bool × Bool) Bool Bool (Fin 2) Unit (Bool × Bool) where
  selected _ _ _ := [()]
  statement _ c₁ _ c₂ k _ := if k.val = 0 then (c₁.1, c₂) else (c₂, c₁.2)

/-- A choice of the first sample as its four values. -/
def choice (a b c d : Bool) (p : Bool × Bool) : Bool :=
  if p.1 then (if p.2 then d else c) else (if p.2 then b else a)

theorem choice_eq (f : Bool × Bool → Bool) :
    f = choice (f (false, false)) (f (false, true)) (f (true, false)) (f (true, true)) := by
  funext ⟨x, y⟩
  cases x <;> cases y <;> rfl

theorem uniform_chosen (w a b c d : Bool) :
    (stages.map fun ρ => flipped.commitments () w (choice a b c d) ρ).Perm (stages.map fun ρ => (ρ.1, ρ.2)) := by
  cases w <;> cases a <;> cases b <;> cases c <;> cases d <;> decide

/-- Both stages stay uniform bits however the first sample is chosen. -/
theorem hides_chosen : Hiding (Value := {_xw : Unit × Bool // True} × (Bool × Bool → Bool)) (fun v => (v.1.1.1, v.2))
    (fun v ρ => flipped.commitments v.1.1.1 v.1.1.2 v.2 ρ) stages
    (fun sim => sim = fun _ => stages.map fun a => (a.1, a.2)) (exact.close 0) := by
  refine fun _ => ⟨_, rfl, fun _ v _ => ?_⟩
  obtain ⟨⟨⟨_, w⟩, _⟩, f⟩ := v
  rw [choice_eq f]
  exact uniform_chosen w _ _ _ _

theorem draws (l : List Unit) : (l.mapM fun _ => [()]) = [l.map fun _ => ()] := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.mapM_cons, ih]; rfl

/-- One base tape for each selected statement, whichever are selected. -/
theorem independent_chosen (selected : (Bool × Bool) × Bool → List Unit) :
    Independent tapes stages [()] selected := by
  unfold Independent tapes
  simp only [draws]
  generalize stages = l
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg (_ :: ·) ih

/-- **`Sampled.adaptive` on this protocol.** For every way of choosing
    the first sample from the stage-one commitments and the negation from
    all three, the view is simulated exactly from the base coins alone. -/
theorem adaptive : Simulated (Auditor := (Bool × Bool → Bool) × (Bool × Bool → Bool → Fin 2))
    (fun v (u : Unit × Unit) (w : Bool) =>
      (fun ρ => play chosen baseRun (flipped.prover chosen baseHonest u.1 w ρ)
        ⟨v.1, v.2, fun _ _ => ()⟩ u.1) <$> tapes)
    (fun _ _ => True) (fun _ => True) (exact.close 0) := by
  intro v
  obtain ⟨sim, -, close⟩ := Security.Sampled.adaptive exact (relation mask) baseHonest (fun _ : Unit => ()) baseRun [()] _
    base_shvzk chosen flipped (fun _ _ => True)
    (fun _ w _ ρ₁ s ρ₂ k _ _ => by
      simp only [chosen, flipped, relation, mask]
      split <;> simp)
    (n := 1) (fun _ _ _ => Nat.le_refl 1) stages tapes independent_chosen _ hides_chosen v
  exact ⟨sim, trivial, close⟩

/-! ## A commitment that publishes its pad does not -/

/-- The pad and the padded bit. The two together fix the bit. -/
def reveal (v pad : Bool) : Bool × Bool := (pad, v ^^ pad)

/-- With this commitment no simulator reproduces the view from the
    statement and the coins: the first commitment alone tells the private
    bit, and the simulator's input is the same for both bits. -/
theorem not_shvzk : ¬SHVZK (fun (_ : Unit) (_ : Bool) => True) ((honest reveal).prover design baseHonest)
    (verifier fun _ : Unit => ()) (run design baseRun) tapes (fun _ => True) List.Perm := by
  intro zk
  obtain ⟨sim, -, close⟩ := zk ()
  have same := (close ((), (), 0, ()) true trivial).trans (close ((), (), 0, ()) false trivial).symm
  have shown : run design baseRun ((honest reveal).prover design baseHonest () true ((false, false), false, fun _ => ()))
      (verifier (fun _ : Unit => ()) ((), 0, ())) () ∈
      (fun ρ => run design baseRun ((honest reveal).prover design baseHonest () true ρ)
        (verifier (fun _ : Unit => ()) ((), 0, ())) ()) <$> tapes := by
    exact List.mem_map_of_mem (List.mem_map.mpr ⟨((false, false), false), by decide, rfl⟩)
  obtain ⟨ρ, -, eq⟩ := List.mem_map.mp (same.mem_iff.mp shown)
  have first := congrArg (fun t => t.first.1) eq
  simp only [run, Honest.prover, honest, reveal] at first
  cases h : ρ.1.1 <;> simp [h] at first

/-- The view is still simulated once both stages of commitments are
    disclosed with the statement and the coins: they are exactly what this
    protocol leaks. -/
theorem given_commitments :
    ∃ sim : (Unit × (Unit × Fin 2 × Unit)) × ((Bool × Bool) × (Bool × Bool)) × (Bool × Bool) →
        List (Transcript ((Bool × Bool) × (Bool × Bool)) Unit (Bool × Bool) (Fin 2) Bool),
      ∀ (u : Unit × (Unit × Fin 2 × Unit)) (w : Bool), exact.close 0
        ((fun ρ => run design baseRun ((honest reveal).prover design baseHonest u.1 w ρ)
          (verifier (fun _ : Unit => ()) u.2) u.1) <$> tapes)
        ((fun a => (u, ((honest reveal).first u.1 w a.1, (honest reveal).second u.1 w a.1 u.2.1 a.2))) <$> stages >>= sim) := by
  have base : SHVZK (relation reveal) baseHonest (fun _ : Unit => ()) baseRun [()]
      (fun _ => True) (exact.close 0) := by
    refine fun _ => ⟨fun r => [r.1.1.1 ^^ r.1.2.1], trivial, fun u w related => ?_⟩
    obtain ⟨⟨a, b⟩, _⟩ := u
    obtain ⟨v, p, q⟩ := w
    obtain ⟨ha, hb⟩ := related
    change a = (p, v ^^ p) at ha
    change b = (q, !v ^^ q) at hb
    subst ha hb
    exact List.Perm.refl _
  obtain ⟨sim, -, close⟩ := Security.Sampled.given_commitments exact (relation reveal) baseHonest (fun _ : Unit => ())
    baseRun [()] _ base design (honest reveal) (fun _ _ => True) (fun _ w _ ρ₁ _ ρ₂ k _ _ => related reveal w ρ₁ ρ₂ k)
    (n := 1) (fun _ _ _ => Nat.le_refl 1) stages tapes (fun _ _ _ => independent)
  exact ⟨sim, fun u w => close u w trivial⟩

/-! ## As a Core graph

    The same protocol as a graph: the prover's stage-one commitments, the
    two challenges around its stage-two commitment, the base argument's
    message and the verdict. Executed with every party following, the
    record the verdict reads is exactly the transcript of `Sampled.run`. -/
namespace Core
open Rounds

/-- The prover's private bit and pads, and the verifier's two samples. -/
inductive Ask : Party → Type → Type where
  | secret : Ask "prover" (Bool × (Bool × Bool) × Bool)
  | first : Ask "verifier" Message
  | second : Ask "verifier" Message

def sampled (ms : List Message) : Fin 2 := if ms.getLast? = some [true] then 1 else 0

/-- The verifier's check of the selected statement: the two commitments
    and the message XOR to true. -/
def check : List Message → Bool
  | [[a, b], _, [c], [k], [m]] => if k then (c ^^ b ^^ m) else (a ^^ c ^^ m)
  | _ => false

/-- The base argument's message reads the two samples. The verdict reads
    the statement's four messages and that message. -/
def graph : Protocol Ask (Fin 0) Unit :=
  .step (.atParty "prover" (.ask .secret) (fun x _ => some [mask x.1 x.2.1.1, mask x.1 x.2.1.2])) #v[] <|
  .step (Protocol.Op.issue "verifier" (.first, 0)) #v[0] <|
  .step (Protocol.Op.read "prover" .secret fun x _ => some [mask (!x.1) x.2.2]) #v[1] <|
  .step (Protocol.Op.issue "verifier" (.second, 1)) #v[2] <|
  .step (.atParty "prover" (.ask .secret) (fun x ms => some [baseHonest
      ((design (C := Bool)).statement () ((honest mask).first () x.1 x.2.1) () ((honest mask).second () x.1 x.2.1 () x.2.2)
        (sampled ms) ())
      ((honest mask).witness () x.1 x.2.1 () x.2.2 (sampled ms) ()) ()])) #v[1,3] <|
  .step (Protocol.Op.test "verifier" check) #v[0,1,2,3,4] <|
  .ret fun _ => 5

def provider (x : Bool × (Bool × Bool) × Bool) (k : Bool) : Provider Ask (Except String) := fun
  | .secret => pure (some x)
  | .first => pure (some [])
  | .second => pure (some [k])

/-- A transcript as the messages of the record. -/
def messages (t : Transcript (Bool × Bool) Unit Bool (Fin 2) Bool) : Record :=
  #[some [t.first.1, t.first.2], some [], some [t.second], some [t.sample₂.val == 1], some t.proofs]

/-- The graph's execution on the honest prover records the transcript of
    `Sampled.run`, then a positive verdict, which is its result. -/
theorem runs (w a b c k : Bool) :
    graph.interact (fun _ op xs => op.respond (provider (w, (a, b), c) k) xs) Fin.elim0 =
    .ok (some [true],
      (messages (run design baseRun ((honest mask).prover design baseHonest () w ((a, b), c, fun _ => ()))
        (verifier (fun _ : Unit => ()) ((), (if k then 1 else 0), ())) ())).push (some [true])) := by
  cases w <;> cases a <;> cases b <;> cases c <;> cases k <;> rfl

end Core

end Verity.Examples.SpotHiding
