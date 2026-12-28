import Lean.Elab.Command
import constructions.Spot.Protocol
import security.Proofs.Protocols.SPOTExecution

/-! The join of the count to ONE execution of the graph: an accepted replay of SPOT over any stages
    calls the base argument on exactly the requests the messages select (`stage_calls`).

    Core proves this for its two challenges through lemmas that are private to
    `security/Proofs/Protocols/SPOTExecution.lean`. One of them, `mapped`, is already stated after any
    number of messages; it is read here by its private name. On adoption Core makes `mapped` public
    and states `invoked` for `check`, as `invoked` below. -/
set_option autoImplicit false

open Lean Elab Term in
/-- A lemma private to Core's `SPOTExecution`, by name. -/
elab "core_private% " id:ident : term => do
  Lean.Meta.mkConstWithFreshMVarLevels
    (mkPrivateNameCore `security.Proofs.Protocols.SPOTExecution (`Rounds.Normalize ++ id.getId))

namespace Constructions.Spot
open Verity Rounds Rounds.Normalize Dataflow
variable {I : Inputs} {p v : Party} {X Y Z : Type} {n : Nat}

private theorem plugged (g : Interaction I p v X Y) (k : Interaction I p v (X ⊕ Y) Z) (x : X → Message) :
    replay (g.plug k) x = (replay g x >>= fun y => replay k (Sum.elim x y)) := by
  unfold replay
  rw [foldM_plug]

private theorem wired (g : Interaction I p v X Y) (f : X → Z) (x : Z → Message) :
    replay (g.rewire f) x = replay g (x ∘ f) := by
  unfold replay
  rw [foldM_rewire]

private theorem computed (f : (Fin n → Message) → Message) (args : Fin n → X)
    (g : Interaction I p v (X ⊕ Unit) Y) (x : X → Message) :
    replay (.apply (.compute f) args g) x = replay g (Sum.elim x (fun _ => f (x ∘ args))) := by
  simp only [replay, foldM]
  rfl

private theorem returned (f : Y → X) (x : X → Message) :
    replay (I := I) (p := p) (v := v) (.ret f) x = pure (x ∘ f) := by
  simp only [replay, foldM]

/-- Core's `invoked`, for `check` after any number of messages. -/
theorem invoked {k : Nat} (select : (Fin k → Message) → Option (List Message))
    (argument : Fin n → Interaction I p v (Fin 1) (Fin 1))
    (x : Fin k → Message) (ts : Transcript I v)
    (yes : (replay (check select n argument) x).run ts = some (fun _ => [true], [])) :
    ∃ ms, select x = some ms ∧ Calls argument ms ts := by
  simp only [check, plugged, StateT.run_bind, Option.bind_eq_bind, Option.bind_eq_some_iff,
    computed, returned, StateT.run_pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at yes
  obtain ⟨⟨ys, tail⟩, run, ok, rfl⟩ := yes
  have all := congrFun ok ()
  change [decide (0 < n) && (List.ofFn ys).all (· == [true])] = [true] at all
  simp only [List.cons.injEq, and_true, Bool.and_eq_true_iff, List.all_eq_true,
    beq_iff_eq, List.mem_ofFn] at all
  obtain ⟨ms, selected, le, t, a, b, steps⟩ := (core_private% mapped) _ _ _ run
  refine ⟨ms, selected, le, t, a, b, ?_⟩
  intro i
  have valid : ys i = [true] := all.2 _ ⟨i, rfl⟩
  specialize steps i
  rw [valid] at steps
  exact steps

/-- The scope after one more message. -/
def snoc {i : Nat} (x : Fin i → Message) (m : Message) : Fin (i + 1) → Message :=
  fun j => if h : j.val < i then x ⟨j.val, h⟩ else m

theorem ofFn_snoc {i : Nat} (x : Fin i → Message) (m : Message) :
    List.ofFn (snoc x m) = List.ofFn x ++ [m] := by
  rw [List.ofFn_succ_last]
  simp [snoc]

open Classical in
private theorem consumed {α : Type} (tag tag' : Option (I v Message × Nat)) (w : Nat) (m : Message) (tail : α)
    (z : Message × α) (h : (do guard (tag' = tag ∧ m.length = w); some (m, tail)) = some z) : z = (m, tail) := by
  simp [guard] at h
  split at h
  · exact (Option.some.inj h).symm
  · contradiction

private theorem snoc_eq {i : Nat} (x : Fin i → Message) (m : Message) :
    ((Sum.elim x fun _ : Unit => m) ∘ fun j : Fin (i + 1) => if h : j.val < i then Sum.inl ⟨j.val, h⟩ else Sum.inr ()) =
      snoc x m := by
  funext j
  simp only [snoc, Function.comp]
  split <;> rfl

/-- One challenge consumes the next message of the transcript. -/
private theorem challenged {i : Nat} (c : I v Message × Nat) (latest : Fin i)
    (rest : Interaction I p v (Fin (i + 1)) Y) (x : Fin i → Message)
    (tag : Option (I v Message × Nat)) (m : Message) (ts : Transcript I v)
    {out : Y → Message} {left : Transcript I v}
    (run : (replay (.step (.challenge c) #v[latest] rest) x).run ((tag, m) :: ts) = some (out, left)) :
    (replay rest (snoc x m)).run ts = some (out, left) := by
  simp only [step, replay, foldM, foldM_rewire, StateT.run_bind,
    Option.bind_eq_bind, Option.bind_eq_some_iff] at run
  obtain ⟨a, read, run⟩ := run
  have := consumed (some c) tag c.2 m ts a read
  subst this
  rw [snoc_eq] at run
  exact run

/-- One reply consumes the next message of the transcript, whatever the prover sent. -/
private theorem replied {i k : Nat} {α : Type} (width : Nat) (witness : I p α)
    (f : α → (Fin k → Message) → Option Message) (args : Vector (Fin i) k)
    (rest : Interaction I p v (Fin (i + 1)) Y) (x : Fin i → Message)
    (tag : Option (I v Message × Nat)) (m : Message) (ts : Transcript I v)
    {out : Y → Message} {left : Transcript I v}
    (run : (replay (.step (.reply width witness f) args rest) x).run ((tag, m) :: ts) = some (out, left)) :
    (replay rest (snoc x m)).run ts = some (out, left) := by
  simp only [step, replay, foldM, foldM_rewire, StateT.run_bind,
    Option.bind_eq_bind, Option.bind_eq_some_iff] at run
  obtain ⟨a, read, run⟩ := run
  have := consumed none tag width m ts a read
  subst this
  rw [snoc_eq] at run
  exact run

/-- The verifier's transcript of the stages on the messages that follow the declaration: a challenge
    with its coin request, a reply with none. -/
def transcript {I : Inputs} {v : Party} {X : Type} :
    List (Stage I v X) → List Message → Option (Transcript I v)
  | [], [] => some []
  | ⟨c, none⟩ :: ss, x :: ms => (transcript ss ms).map ((some c, x) :: ·)
  | ⟨c, some _⟩ :: ss, x :: t :: ms => (transcript ss ms).map fun rest => (some c, x) :: (none, t) :: rest
  | _, _ => none

/-- The stages consume exactly their own messages and add them to the scope in order. -/
theorem staged (witness : I p X) (ss : List (Stage I v X)) (i : Nat) (latest : Fin i) (x : Fin i → Message)
    (ms : List Message) (stage tail : Transcript I v) (made : transcript ss ms = some stage)
    {out : Fin (scope ss i) → Message} {left : Transcript I v}
    (run : (replay (stages witness ss i latest) x).run (stage ++ tail) = some (out, left)) :
    left = tail ∧ List.ofFn out = List.ofFn x ++ ms := by
  induction ss generalizing i latest x ms stage with
  | nil =>
    match ms, made with
    | [], made =>
      cases made
      have done : replay (stages witness ([] : List (Stage I v X)) i latest) x = pure x := returned id x
      rw [done] at run
      cases run
      exact ⟨rfl, (List.append_nil _).symm⟩
  | cons s ss ih =>
    match s, ms, made with
    | ⟨c, none⟩, m :: ms, made =>
      obtain ⟨st, inner, rfl⟩ := Option.map_eq_some_iff.mp made
      rw [stages] at run
      obtain ⟨same, all⟩ := ih (i + 1) (Fin.last i) (snoc x m) ms st inner (challenged c latest _ x _ m _ run)
      exact ⟨same, all.trans (by rw [ofFn_snoc, List.append_assoc]; rfl)⟩
    | ⟨c, some r⟩, m :: t :: ms, made =>
      obtain ⟨st, inner, rfl⟩ := Option.map_eq_some_iff.mp made
      rw [stages] at run
      obtain ⟨same, all⟩ := ih (i + 1 + 1) (Fin.last (i + 1)) (snoc (snoc x m) t) ms st inner
        (replied _ _ _ _ _ _ _ t _ (challenged c latest _ x _ m _ run))
      exact ⟨same, all.trans (by rw [ofFn_snoc, ofFn_snoc, List.append_assoc, List.append_assoc]; rfl)⟩

/-- **The join to the run.** ONE execution, no assumption on the prover: the replies are whatever
    the transcript holds. An accepting replay of SPOT over any stages makes exactly the calls of the
    base argument that the messages select, on the rest of the transcript. With it, `accepted` of
    `sound` is acceptance of the graph's replay and the trials are the tails. -/
theorem stage_calls (witness : I p X) (ss : List (Stage I v X))
    (select : List Message → Option (List Message))
    (argument : Fin n → Interaction I p v (Fin 1) (Fin 1))
    (d : Message) (ms : List Message) (stage tail : Transcript I v)
    (made : transcript ss ms = some stage)
    (yes : (replay (spot witness ss select n argument) (fun _ => d)).run (stage ++ tail) =
      some (fun _ => [true], [])) :
    ∃ qs, select (d :: ms) = some qs ∧ Calls argument qs tail := by
  simp only [spot, plugged, wired, StateT.run_bind, Option.bind_eq_bind, Option.bind_eq_some_iff] at yes
  obtain ⟨⟨out, left⟩, init, run⟩ := yes
  obtain ⟨rfl, all⟩ := staged witness ss 1 0 (fun _ => d) ms stage tail made init
  obtain ⟨qs, selected, calls⟩ := invoked _ _ _ _ run
  refine ⟨qs, ?_, calls⟩
  rw [← selected]
  show select (d :: ms) = select (List.ofFn out)
  rw [all]
  rfl

/-- **Core's `spot_calls` is a value of `stage_calls`**: Core's statement, word for word. -/
theorem spot_calls {A R B : Type}
    {witness : I p X} {first second : I v Message × Nat} {width : Nat}
    {commit : X → A → List B → Option Message}
    {design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → Nat → Option Message}
    {argument : Fin n → Interaction I p v (Fin 1) (Fin 1)} {pack : Option Nat}
    {d x t y : Message} {ts : Transcript I v}
    (yes : (replay (Rounds.spot witness first second width commit design decode₁ decode₂
      encode n argument pack) (fun _ => d)).run
        ((some first,x) :: (none,t) :: (some second,y) :: ts) = some (fun _ => [true],[])) :
    ∃ qs, spotRequests design decode₁ decode₂ encode pack d x t y = some qs ∧ Calls argument qs ts :=
  stage_calls witness (coreStages first second width commit design decode₁)
    (coreSelect design decode₁ decode₂ encode pack) argument d [x, t, y]
    [(some first,x), (none,t), (some second,y)] ts rfl yes

end Constructions.Spot
