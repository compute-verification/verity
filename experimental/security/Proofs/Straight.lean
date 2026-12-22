import security.Proofs.Computation

/-! When the unrolled circuit cannot depend on the run. A program without
    branches executes the same instructions whatever bits it holds. -/
set_option autoImplicit false
namespace Verity.Program
open Rounds (Party Inputs)
variable {Op : Nat → Type} {I : Inputs} {n : Nat}

/-- No instruction of P is chosen by a bit. -/
def straight : {n : Nat} → Program Op n → Prop
  | _, .halt => True
  | _, .receive _ next | _, .compute _ _ next | _, .send _ next => next.straight
  | _, .branch .. => False

/-- An event without the delivered bit. -/
def Event.shape : Event → Option Source
  | .deliver s _ => some s
  | .transmit => none

private theorem straight_execute {eval : ∀ {k}, Op k → Bits k → Bool} (halt : Bool)
    (P : Program Op n) (ok : P.straight) :
    ∀ (h h' : History Op n) (es es' : List Event) (z z' : Σ k, History Op k),
      h.gate = h'.gate → h.outputs = h'.outputs → es.map Event.shape = es'.map Event.shape →
      execute eval halt P h es = some z → execute eval halt P h' es' = some z' →
      ∃ e : z.1 = z'.1, (∀ g : Fin z.1, z'.2.gate (g.cast e) = z.2.gate g) ∧
        z'.2.outputs = z.2.outputs.map (Fin.cast e) := by
  have stopped {k : Nat} (h h' : History Op k) (gates : h.gate = h'.gate)
      (outs : h.outputs = h'.outputs) :
      ∃ e : k = k, (∀ g : Fin k, h'.gate (g.cast e) = h.gate g) ∧
        h'.outputs = h.outputs.map (Fin.cast e) :=
    ⟨rfl,fun g => (congrFun gates g).symm,by rw [outs]; exact (List.map_id _).symm⟩
  induction P with
  | halt =>
    intro h h' es es' z z' gates outs shape a b
    cases es with
    | cons e es => cases e <;> cases a
    | nil =>
      cases es' with
      | cons e es' => cases shape
      | nil =>
        cases Option.some.inj a
        cases Option.some.inj b
        exact stopped h h' gates outs
  | compute op args next ih =>
    intro h h' es es' z z' gates outs shape a b
    rw [execute] at a b
    exact ih ok _ _ es es' z z' (by simp only [History.gate,gates])
      (by simp only [History.outputs,outs]) shape a b
  | branch => exact ok.elim
  | receive s next ih =>
    intro h h' es es' z z' gates outs shape a b
    cases es with
    | nil =>
      cases es' with
      | cons e es' => cases shape
      | nil =>
        cases halt
        · cases Option.some.inj a
          cases Option.some.inj b
          exact stopped h h' gates outs
        · cases a
    | cons e es =>
      cases es' with
      | nil => cases shape
      | cons e' es' =>
        obtain ⟨head,tail⟩ := List.cons.inj shape
        cases e with
        | transmit => cases a
        | deliver t bit =>
          cases e' with
          | transmit => cases head
          | deliver t' bit' =>
            cases Option.some.inj head
            rw [execute] at a b
            by_cases eq : s = t
            · rw [ite_eq_left eq] at a b
              exact ih ok _ _ es es' z z' (by simp only [History.gate,gates])
                (by simp only [History.outputs,outs]) tail a b
            · rw [ite_eq_right eq] at a
              cases a
  | send i next ih =>
    intro h h' es es' z z' gates outs shape a b
    cases es with
    | nil =>
      cases es' with
      | cons e es' => cases shape
      | nil =>
        cases halt
        · cases Option.some.inj a
          cases Option.some.inj b
          exact stopped h h' gates outs
        · cases a
    | cons e es =>
      cases es' with
      | nil => cases shape
      | cons e' es' =>
        obtain ⟨head,tail⟩ := List.cons.inj shape
        cases e with
        | deliver t bit => cases a
        | transmit =>
          cases e' with
          | deliver t' bit' => cases head
          | transmit =>
            rw [execute] at a b
            exact ih ok (h.emit i) (h'.emit i) es es' z z' gates
              (by simp only [History.outputs,outs]) tail a b

variable {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Party} {input : Nat → Rounds.Provider I Id}
    {m : Rounds.History} {cut : Nat}

/-- **One unrolling.** A program without branches that receives and
    sends in the same pattern executes the same gates and sends from the
    same positions, whatever the bits. A branch can break this. -/
theorem Realizes.unrolled {h h' : Σ k, History Op k}
    {initial' : Fin n → Initial × Bool} {fresh' : Nat → List Fresh}
    {input' : Nat → Rounds.Provider I Id} {m' : Rounds.History} (straight : P.straight)
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial' fresh' a p input' m' cut h')
    (shape : (events ((turns a p m).take cut) fresh).map Event.shape =
      (events ((turns a p m').take cut) fresh').map Event.shape) :
    h.2.circuit = h'.2.circuit := by
  have ran {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
      {input : Nat → Rounds.Provider I Id} {m : Rounds.History} {z : Σ k, History Op k}
      (ok : Realizes eval P initial fresh a p input m cut z) :
      execute eval false P (.start initial) (events ((turns a p m).take cut) fresh) = some z := by
    have played := ok.1
    dsimp only [replay,Option.getD,Option.isNone] at played
    split at played <;> try contradiction
    exact (Option.filter_eq_some_iff.mp played).1
  obtain ⟨e,gates,outs⟩ := straight_execute false P straight (.start initial) (.start initial')
    _ _ _ _ rfl rfl shape (ran l) (ran r)
  obtain ⟨k,h⟩ := h
  obtain ⟨k',h'⟩ := h'
  cases e
  have table : h.gate = h'.gate := funext fun g => (gates g).symm
  have sent : h.outputs = h'.outputs := by rw [outs]; exact (List.map_id _).symm
  have build (g g' : (i : Fin k) → Gate Op i.val) (o o' : List (Fin k)) (eg : g = g') (eo : o = o') :
      (⟨k,g,o.length,o.get,.empty⟩ : CircuitDescription Op) = ⟨k,g',o'.length,o'.get,.empty⟩ := by
    cases eg; cases eo; rfl
  exact build _ _ _ _ table sent

end Verity.Program
