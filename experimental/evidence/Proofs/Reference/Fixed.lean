module

public import evidence.Reference.Fixed
public import security.Proofs.Dataflow

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Rounds.Fixed
open Normalize Normalized Verity
variable {I : Inputs} {p v : Party} {R α β X Y : Type} {n : Nat}

variable (send : Round I → Resume R → Resume R) (start : Nat)
private def flush (a : Layout I p v) (k : Resume R) :=
  (a.slots.reverse.zipIdx start).foldr (fun (s,i) acc => send (s.round i) acc) k

private def Same (f : Eval R α) (g : Build I p v α) : Prop :=
  ∀ active a, a.next = start + a.slots.length → ∀ k,
    let (x,b) := g active a
    b.next = start + b.slots.length ∧
      flush send start a (f active a.next k) = flush send start b (k x b.next)

private theorem unit (x : α) :
    Same (p := p) (v := v) send start (pure x) (pure x) :=
  fun _ _ size _ => ⟨size,rfl⟩

variable {send start}
private theorem bind {a : Eval R α} {b : Build I p v α}
    {c : α → Eval R β} {d : α → Build I p v β}
    (left : Same send start a b) (right : ∀ x, Same send start (c x) (d x)) :
    Same send start (a >>= c) (b >>= d) := by
  intro active l size k
  have first := left active l size (fun x i => c x active i k)
  exact ⟨(right _ active _ first.1 k).1, first.2.trans (right _ active _ first.1 k).2⟩

variable (send start)
private theorem local_eq {K : Type} (f : WireFn n K) (args : Fin n → Wire) :
    Same (I := I) (p := p) (v := v) send start (prepare f args) (compute none f args) := by
  intro active a size k
  refine ⟨size,?_⟩
  change flush send start a _ = flush send start a _
  apply congrArg
  funext h
  rfl

private theorem move_eq (op : Protocol.Op I (.publicCoin p v) n) (args : Fin n → Wire) :
    Same send start (move send op args) (perform none op args) := by
  intro active a size k
  cases op with
  | compute f =>
    have eq := local_eq (p := p) (v := v) send start (K := Unit)
      (single f) args active a size
      (fun values => k (values.get ()))
    exact eq
  | reply | challenge =>
    simp [move,perform,flush,List.zipIdx_append,size,Nat.add_assoc]

variable {send start}
private theorem branches (b : Wire) {t e : Unit → Eval R (Fin n → Wire)}
    {t' e' : Unit → Build I p v (Fin n → Wire)}
    (yes : Same send start (t ()) (t' ())) (no : Same send start (e ()) (e' ())) :
    Same send start (branch b t e) (choose b t' e') := by
  intro active a size k
  let valid := fun xs => a.valid xs && (!active xs || (b xs).length == 1)
  let arm := fun bit xs => active xs && b xs == [bit]
  let finish := fun (l r : Fin n → Wire) both => k (fun i xs => if b xs == [true] then l i xs else r i xs) both
  have first := yes (arm true) {a with valid} size (fun x m => e () (arm false) m (finish x))
  have last := no (arm false) _ first.1 (finish (t' () (arm true) {a with valid}).1)
  exact ⟨last.1,first.2.trans last.2⟩

private theorem loop {S X Y : Type} {f : Fin n → (S ⊕ X → Wire) → Eval R (S ⊕ Y → Wire)}
    {g : Fin n → (S ⊕ X → Wire) → Build I p v (S ⊕ Y → Wire)}
    (ih : ∀ i x, Same send start (f i x) (g i x)) (x : Dataflow.Batch S n X → Wire) :
    Same send start (Dataflow.iterateM f x) (Dataflow.iterateM g x) := by
  induction n with
  | zero => exact unit _ _ _
  | succ n step =>
    simp only [Dataflow.iterateM]
    refine bind (ih 0 _) fun first => bind (step (fun i => ih i.succ) _) fun tail => unit _ _ _

variable (send start)
private theorem fold (g : Protocol I X Y (.publicCoin p v)) (x : X → Wire) :
    Same send start (g.foldActions (move send) prepare (fun _ => branch) x)
      (g.foldActions (perform none) (compute none) (fun _ => choose) x) := by
  induction g with
  | ret => exact unit _ _ _
  | letOp instr args body ih =>
    cases instr with
    | action op =>
      simp only [Dataflow.foldActions,Dataflow.foldM,Dataflow.dispatch] at ih ⊢
      exact bind (bind (move_eq send start op (x ∘ args)) fun _ => unit _ _ _) fun _ => ih _
    | compute f => exact bind (local_eq send start f (x ∘ args)) fun _ => ih _
  | cond b t e rest ht he ih => exact bind (branches (x b) (ht x) (he x)) fun _ => ih _
  | loop f args rest h ih => exact bind (loop h (x ∘ args)) fun _ => ih _

/-- Incremental specialization leaves the entire sequence of rounds
    unchanged for every consumer, even when it supplies incomplete prefixes. -/
theorem schedule_eq (g : Protocol I (Fin n) Unit (.publicCoin p v)) (done : Resume R) :
    schedule g send done = (Normalize.schedule g).protocol.foldr send done := by
  let finish := fun (_ : Unit → Wire) (count : Nat) =>
    send (verdict v (List.range count) (Normalize.schedule g).decide) done
  have eq := fold send n g (fun i xs => xs[i.val]?.getD []) (fun _ => true) {next := n} rfl finish
  refine eq.2.trans ?_
  simp only [finish,eq.1,flush,Normalized.protocol,List.foldr_append,List.foldr_map,
    List.foldr_cons,List.foldr_nil,List.length_reverse,Normalize.schedule,prepareSlots,Dataflow.foldActions]

end Rounds.Fixed

namespace Rounds
variable {I : Inputs} {p v : Party} {n : Nat} {m : Type → Type} [Monad m]

/-- Full history and effects agree, for arbitrary parties and aborts. -/
theorem interactFixed_eq (g : Protocol I (Fin n) Unit (.publicCoin p v)) (input : Fin n → Message)
    (reply : Nat → Round I → List Message → m (Option Message)) :
    interactFixed g input reply =
      (Normalize.schedule g).protocol.foldlM (RoundList.step reply) (Array.ofFn (some ∘ input)) := by
  simp only [interactFixed]
  rw [Fixed.schedule_eq]
  generalize (Normalize.schedule g).protocol = rs
  generalize Array.ofFn (some ∘ input) = h
  induction rs generalizing h with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.foldr_cons,List.foldlM_cons]
    exact congrArg (fun k => RoundList.step reply h r >>= k) (funext ih)

/-- Every scheduled message uses exactly the preceding positions. -/
theorem Normalized.valid (a : Normalized I p v n) : a.protocol.valid n := by
  apply List.all_eq_true.mpr
  rintro ⟨r,i⟩ h
  rw [List.mem_zipIdx_iff_getElem?] at h
  have deps : r.dependencies = List.range (n+i) := by
    simp only [Normalized.protocol,List.getElem?_append,List.length_map,List.length_zipIdx] at h
    split at h
    · simp only [List.getElem?_map,List.getElem?_zipIdx,Option.map_eq_some_iff] at h
      obtain ⟨_,⟨s,_,rfl⟩,rfl⟩ := h
      cases s <;> rfl
    · cases hi : i - a.slots.length with
      | zero =>
        simp [hi] at h
        subst r
        have : i = a.slots.length := by omega
        rw [this]
        rfl
      | succ => simp [hi] at h
  simp [deps,List.all_eq_true]

/-- For a closed interaction, this is the ordinary public runtime API. -/
theorem runFixed_eq [MonadExceptOf String m] [LawfulMonad m]
    (g : Protocol I (Fin 0) Unit (.publicCoin p v)) (provide : Provider I m) :
    runFixed g provide Fin.elim0 = (Normalize.schedule g).protocol.run provide := by
  simp [runFixed,interactFixed_eq,RoundList.run,RoundList.interact,Normalized.valid]
end Rounds
