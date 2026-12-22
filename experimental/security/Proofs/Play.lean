import security.Proofs.Interact
import security.Properties.Computation

/-! Core's experiment, `Program.play`: one schedule against a table of
    candidate replies for the prover, with every other party following.
    Each message of the joint history is a function of the earlier ones. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round Message History)
variable {I : Inputs} {p : Party} {input input' : Nat → Rounds.Provider I Id}
  {reply reply' : Nat → Option Message}

/-- The message at round i as a function of the earlier messages. -/
def said (p : Party) (input : Nat → Rounds.Provider I Id) (reply : Nat → Option Message)
    (i : Nat) (r : Round I) (read : Nat → Option Message) : Option Message :=
  (r.dependencies.mapM read).bind fun xs =>
    if r.party == p then reply i else r.respond (input i) xs

private theorem step_said (h : History) (r : Round I) :
    Protocol.step (Program.answer p input reply) h r =
      .ok (h.push (said p input reply h.size r fun j => h[j]?.join)) := by
  unfold Protocol.step Round.dispatch said
  cases r.dependencies.mapM (fun j => h[j]?.join) <;> rfl

private theorem folded {g : Protocol I} {h m : History}
    (ran : g.foldlM (Protocol.step (Program.answer p input reply)) h = .ok m) :
    ∀ i r, g[i]? = some r → m[h.size+i]? =
      some (said p input reply (h.size+i) r fun j => if j < h.size+i then m[j]?.join else none) := by
  induction g generalizing h with
  | nil => exact fun _ _ no => by simp at no
  | cons a g ih =>
    rw [List.foldlM_cons,step_said] at ran
    have old := (Rounds.steps_extend ran).2
    have rest := ih ran
    have kept (j : Nat) (lt : j < h.size) : m[j]? = h[j]? := by
      rw [old j (by simp; omega),Array.getElem?_push_lt lt,Array.getElem?_eq_getElem lt]
    intro i r wire
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at wire
      subst wire
      rw [Nat.add_zero,old h.size (by simp),Array.getElem?_push_size]
      apply congrArg some
      apply congrArg
      funext j
      split
      · rename_i lt; rw [kept j lt]
      · rename_i ge; simp [Array.getElem?_eq_none (Nat.le_of_not_gt ge)]
    | succ i =>
      simp only [List.getElem?_cons_succ] at wire
      have eq := rest i r wire
      simp only [Array.size_push] at eq
      rwa [show h.size + 1 + i = h.size + (i+1) by omega] at eq

/-- The whole joint history, round by round. A round reads only earlier
    messages, whatever its declared dependencies. -/
theorem history {g : Protocol I} {m : History} (ran : Program.play g p input reply = .ok m) :
    m.size = g.length ∧ ∀ i r, g[i]? = some r →
      m[i]? = some (said p input reply i r fun j => if j < i then m[j]?.join else none) := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  exact ⟨by simpa using (Rounds.steps_extend ran).1,fun i r wire => by simpa using folded ran i r wire⟩

/-- Every entry of the joint history is its own round applied to that
    history, whoever played it. Only the prover's entry is the candidate reply. -/
theorem entry {g : Protocol I} {m : History} {i : Nat} {r : Round I}
    (ran : Program.play g p input reply = .ok m) (wire : g[i]? = some r) :
    m[i]? = some (said p input reply i r fun j => m[j]?.join) := by
  rw [(history ran).2 i r wire]
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  rename_i valid
  have early := (Protocol.valid_iff g 0).mp (by simpa using valid) i r wire
  unfold said
  have same : r.dependencies.mapM (fun j => if j < i then m[j]?.join else none) =
      r.dependencies.mapM fun j => m[j]?.join :=
    r.read_eq fun j mem => by simp [show j < i by simpa using early j mem]
  rw [same]

/-- A valid schedule always produces a history. Refusals are entries. -/
theorem played (input : Nat → Rounds.Provider I Id) (reply : Nat → Option Message)
    {g : Protocol I} (ok : g.valid = true) : ∃ m, Program.play g p input reply = .ok m := by
  have total (g : Protocol I) (h : History) :
      ∃ m, g.foldlM (Protocol.step (Program.answer p input reply)) h = .ok m := by
    induction g generalizing h with
    | nil => exact ⟨h,rfl⟩
    | cons a g ih => rw [List.foldlM_cons,step_said]; exact ih _
  unfold Program.play Protocol.interact
  simpa [ok] using total g #[]

/-- A reached prover round holds exactly the reply the table gave it. -/
theorem replied {g : Protocol I} {m : History} {i : Nat} {r : Round I} {msg : Message}
    (ran : Program.play g p input reply = .ok m) (wire : g[i]? = some r)
    (own : r.party = p) (sent : m[i]?.join = some msg) : reply i = some msg := by
  rw [(history ran).2 i r wire] at sent
  change said p input reply i r _ = some msg at sent
  unfold said at sent
  cases args : r.dependencies.mapM (fun j => if j < i then m[j]?.join else none) with
  | none => simp [args] at sent
  | some xs => simpa [args,own] using sent

/-- Two experiments with the same replies and the same answers before round k. -/
def Agree (k : Nat) (input input' : Nat → Rounds.Provider I Id)
    (reply reply' : Nat → Option Message) : Prop :=
  ∀ i, i < k → reply i = reply' i ∧
    ∀ {p : Party} {α : Type} (request : I p α), input i request = input' i request

/-- Causality in Core's runtime. Runs that agree on every reply and every
    answer before round k have the same first k messages. Later replies,
    samples and clocks may differ arbitrarily. -/
theorem before {g : Protocol I} {m w : History} {k : Nat}
    (left : Program.play g p input reply = .ok m)
    (right : Program.play g p input' reply' = .ok w) (same : Agree k input input' reply reply') :
    ∀ i, i < k → m[i]? = w[i]? := by
  obtain ⟨sizeL,roundsL⟩ := history left
  obtain ⟨sizeR,roundsR⟩ := history right
  intro i
  induction i using Nat.strongRecOn with
  | _ i ih =>
    intro lt
    cases wire : g[i]? with
    | none =>
      have out : g.length ≤ i := by simpa using wire
      rw [Array.getElem?_eq_none (by omega),Array.getElem?_eq_none (by omega)]
    | some r =>
      rw [roundsL i r wire,roundsR i r wire]
      apply congrArg some
      have reads : (fun j => if j < i then m[j]?.join else none) =
          fun j => if j < i then w[j]?.join else none := by
        funext j
        split
        · rename_i early; rw [ih j early (Nat.lt_trans early lt)]
        · rfl
      obtain ⟨reply,input⟩ := same i lt
      unfold said
      rw [reads,reply]
      apply congrArg
      funext xs
      split
      · rfl
      · obtain ⟨_,_,request,_,_⟩ := r
        cases request <;> simp only [Round.respond,input]

end Verity.Properties
