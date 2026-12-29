import constructions.Common.Words
import constructions.Spot.Protocol
import security.Proofs.Protocols.SPOTExecution

/-! Replay of a staged SPOT protocol. Core handles the selected statements.
    Here we identify the prefix consumed by the stages. -/
set_option autoImplicit false
namespace Constructions.Spot
open Verity Rounds Rounds.Normalize Dataflow Common
variable {I : Inputs} {p v : Party} {X Y Z : Type} {n : Nat}

open Classical in
private theorem consumed {α : Type} (tag tag' : Option (I v Message × Nat)) (w : Nat) (m : Message) (tail : α)
    (z : Message × α) (h : (do guard (tag' = tag ∧ m.length = w); some (m, tail)) = some z) : z = (m, tail) := by
  simp [guard] at h
  split at h
  · exact (Option.some.inj h).symm
  · contradiction

/-- One challenge consumes the next message of the transcript. -/
private theorem challenged {i : Nat} (c : I v Message × Nat) (latest : Fin i)
    (rest : Interaction I p v (Fin (i + 1)) Y) (x : Fin i → Message)
    (tag : Option (I v Message × Nat)) (m : Message) (ts : Transcript I v)
    {out : Y → Message} {left : Transcript I v}
    (run : (replay (.step (.challenge c) #v[latest] rest) x).run ((tag, m) :: ts) = some (out, left)) :
    ∃ y, List.ofFn y = List.ofFn x ++ [m] ∧ (replay rest y).run ts = some (out, left) := by
  simp only [step, replay, foldActions_action, foldActions_rewire, StateT.run_bind,
    Option.bind_eq_bind, Option.bind_eq_some_iff] at run
  obtain ⟨a, read, run⟩ := run
  have := consumed (some c) tag c.2 m ts a read
  subst this
  exact ⟨snoc x m, ofFn_snoc x m, elim_snoc x id m ▸ run⟩

/-- One reply consumes the next message of the transcript, whatever the prover sent. -/
private theorem replied {i k : Nat} {α : Type} (width : Nat) (witness : I p α)
    (f : α → (Fin k → Message) → Option Message) (args : Vector (Fin i) k)
    (rest : Interaction I p v (Fin (i + 1)) Y) (x : Fin i → Message)
    (tag : Option (I v Message × Nat)) (m : Message) (ts : Transcript I v)
    {out : Y → Message} {left : Transcript I v}
    (run : (replay (.step (.reply width witness f) args rest) x).run ((tag, m) :: ts) = some (out, left)) :
    ∃ y, List.ofFn y = List.ofFn x ++ [m] ∧ (replay rest y).run ts = some (out, left) := by
  simp only [step, replay, foldActions_action, foldActions_rewire, StateT.run_bind,
    Option.bind_eq_bind, Option.bind_eq_some_iff] at run
  obtain ⟨a, read, run⟩ := run
  have := consumed none tag width m ts a read
  subst this
  exact ⟨snoc x m, ofFn_snoc x m, elim_snoc x id m ▸ run⟩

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
      have done : replay (stages witness ([] : List (Stage I v X)) i latest) x = pure x := by
        simp only [stages, replay]
        rfl
      rw [done] at run
      cases run
      exact ⟨rfl, (List.append_nil _).symm⟩
  | cons s ss ih =>
    match s, ms, made with
    | ⟨c, none⟩, m :: ms, made =>
      obtain ⟨st, inner, rfl⟩ := Option.map_eq_some_iff.mp made
      rw [stages] at run
      obtain ⟨y, scope, run⟩ := challenged c latest _ x _ m _ run
      obtain ⟨same, all⟩ := ih (i + 1) (Fin.last i) y ms st inner run
      exact ⟨same, all.trans (by rw [scope, List.append_assoc]; rfl)⟩
    | ⟨c, some r⟩, m :: t :: ms, made =>
      obtain ⟨st, inner, rfl⟩ := Option.map_eq_some_iff.mp made
      rw [stages] at run
      obtain ⟨y, first, run⟩ := challenged c latest _ x _ m _ run
      obtain ⟨z, second, run⟩ := replied _ _ _ _ _ _ _ t _ run
      obtain ⟨same, all⟩ := ih (i + 1 + 1) (Fin.last (i + 1)) z ms st inner run
      exact ⟨same, all.trans (by rw [second, first, List.append_assoc, List.append_assoc]; rfl)⟩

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
  simp only [spot, replay, foldActions_comp, StateT.run_bind, Option.bind_eq_bind,
    Option.bind_eq_some_iff] at yes
  obtain ⟨⟨out, left⟩, init, run⟩ := yes
  obtain ⟨rfl, all⟩ := staged witness ss 1 0 (fun _ => d) ms stage tail made init
  obtain ⟨qs, selected, calls⟩ := checkStatements_calls _ _ _ _ run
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
