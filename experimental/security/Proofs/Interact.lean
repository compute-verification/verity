import security.Properties.Period

/-! Core's runtime against an arbitrary table of prover replies: every
    message of the joint history as a function of the earlier ones. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs} {n : Nat}

/-- The message at round i as a function of the earlier messages. -/
def said (p : Party) (t : RunInputs I n) (i : Nat) (r : Round I)
    (read : Nat → Option Rounds.Message) : Option Rounds.Message :=
  (r.dependencies.mapM read).bind fun xs =>
    if r.party == p then t.reply i else r.respond (t.input i) xs

private theorem folded {p : Party} (t : RunInputs I n) (g : Protocol I) (h m : Rounds.History)
    (ran : g.foldlM (Protocol.step (Program.answer p t.input t.reply)) h = .ok m) :
    m.size = h.size + g.length ∧ (∀ j, j < h.size → m[j]? = h[j]?) ∧
    ∀ i r, g[i]? = some r → m[h.size+i]? =
      some (said p t (h.size+i) r fun j => if j < h.size+i then m[j]?.join else none) := by
  induction g generalizing h with
  | nil =>
    change (Except.ok h : Except String _) = Except.ok m at ran
    cases ran
    exact ⟨rfl,fun _ _ => rfl,fun _ _ no => by simp at no⟩
  | cons a g ih =>
    let y := said p t h.size a fun j => h[j]?.join
    have step : Protocol.step (Program.answer p t.input t.reply) h a = .ok (h.push y) := by
      unfold Protocol.step Round.dispatch y said
      cases a.dependencies.mapM (fun j => h[j]?.join) <;> rfl
    rw [List.foldlM_cons,step] at ran
    obtain ⟨size,old,rest⟩ := ih (h.push y) ran
    have kept (j : Nat) (lt : j < h.size) : m[j]? = h[j]? := by
      rw [old j (by simp; omega),Array.getElem?_push_lt lt,Array.getElem?_eq_getElem lt]
    refine ⟨by simp at size; simp; omega,kept,?_⟩
    intro i r wire
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at wire
      subst wire
      rw [Nat.add_zero,old h.size (by simp),Array.getElem?_push_size]
      apply congrArg some
      unfold y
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
theorem history {p : Party} (t : RunInputs I n) {g : Protocol I} {m : Rounds.History}
    (ran : Program.play g p t.input t.reply = .ok m) :
    m.size = g.length ∧ ∀ i r, g[i]? = some r →
      m[i]? = some (said p t i r fun j => if j < i then m[j]?.join else none) := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  obtain ⟨size,_,rounds⟩ := folded t g #[] m ran
  exact ⟨by simpa using size,fun i r wire => by simpa using rounds i r wire⟩

/-- A reached prover round holds exactly the reply the table gave it. -/
theorem replied {p : Party} (t : RunInputs I n) {g : Protocol I} {m : Rounds.History}
    {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : Program.play g p t.input t.reply = .ok m) (wire : g[i]? = some r)
    (own : r.party = p) (sent : m[i]?.join = some msg) : t.reply i = some msg := by
  have eq := (history t ran).2 i r wire
  rw [eq] at sent
  change said p t i r _ = some msg at sent
  unfold said at sent
  cases args : r.dependencies.mapM (fun j => if j < i then m[j]?.join else none) with
  | none => simp [args] at sent
  | some xs => simpa [args,own] using sent

/-- Two runs with the same replies and the same answers before round k. -/
def Agree (k : Nat) (t u : RunInputs I n) : Prop :=
  ∀ i, i < k → t.reply i = u.reply i ∧
    ∀ {p : Party} {α : Type} (request : I p α), t.input i request = u.input i request

/-- Causality in Core's runtime. Runs that agree on every reply and every
    answer before round k have the same first k messages. Later replies,
    samples and clocks may differ arbitrarily. -/
theorem before {p : Party} {t u : RunInputs I n} {g : Protocol I} {m w : Rounds.History}
    {k : Nat} (left : Program.play g p t.input t.reply = .ok m)
    (right : Program.play g p u.input u.reply = .ok w) (same : Agree k t u) :
    ∀ i, i < k → m[i]? = w[i]? := by
  obtain ⟨sizeL,roundsL⟩ := history t left
  obtain ⟨sizeR,roundsR⟩ := history u right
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

/-- A schedule is valid when every round reads only earlier positions. -/
theorem valid_iff (g : Protocol I) (k : Nat) :
    g.valid k = true ↔ ∀ i r, g[i]? = some r → ∀ j ∈ r.dependencies, j < k + i := by
  simp only [Protocol.valid,List.all_eq_true,decide_eq_true_eq,Prod.forall,
    List.mk_mem_zipIdx_iff_getElem?]
  exact ⟨fun h i r => h r i,fun h r i => h i r⟩

/-- In a run every declared dependency is earlier, so each entry is its
    round applied to the final history. -/
theorem entry {p : Party} {t : RunInputs I n} {g : Protocol I} {m : Rounds.History} {i : Nat}
    {r : Round I} (ran : Program.play g p t.input t.reply = .ok m) (wire : g[i]? = some r) :
    m[i]? = some (said p t i r fun j => m[j]?.join) := by
  have early : ∀ j ∈ r.dependencies, j < 0 + i := by
    unfold Program.play Protocol.interact at ran
    split at ran <;> try contradiction
    rename_i ok
    exact (valid_iff g 0).mp (by simpa using ok) i r wire
  rw [(history t ran).2 i r wire]
  unfold said
  rw [r.read_eq (g := fun j => m[j]?.join) fun j mem => by
    simp [show j < i by simpa using early j mem]]

/-- A valid schedule always produces a history. Refusals are entries. -/
theorem played {p : Party} (input : Nat → Rounds.Provider I Id) (reply : Nat → Option Rounds.Message)
    {g : Protocol I} (ok : g.valid = true) : ∃ m, Program.play g p input reply = .ok m := by
  have total (g : Protocol I) (h : Rounds.History) :
      ∃ m, g.foldlM (Protocol.step (Program.answer p input reply)) h = .ok m := by
    induction g generalizing h with
    | nil => exact ⟨h,rfl⟩
    | cons a g ih =>
      have step : ∃ y, Protocol.step (Program.answer p input reply) h a = .ok (h.push y) := by
        unfold Protocol.step Round.dispatch
        cases a.dependencies.mapM (fun j => h[j]?.join) <;> exact ⟨_,rfl⟩
      obtain ⟨y,eq⟩ := step
      rw [List.foldlM_cons,eq]
      exact ih _
  unfold Program.play Protocol.interact
  simpa [ok] using total g #[]

end Verity.Properties
