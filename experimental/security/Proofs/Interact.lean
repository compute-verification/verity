import security.Properties.Computation

/-! Facts about one run of a schedule against candidate replies. Nothing
    here depends on which protocol the schedule is. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round Message History)
variable {I : Inputs}

private theorem fold {p : Party} {input : Nat → Rounds.Provider I Id}
    {reply : Nat → Option Message} {g : Protocol I} {h m : History}
    (ran : g.foldlM (Protocol.step (Program.answer p input reply)) h = .ok m) :
    m.size = h.size + g.length ∧ (∀ j, j < h.size → m[j]? = h[j]?) ∧
    ∀ i r, g[i]? = some r → (∀ j ∈ r.dependencies, j < h.size + i) →
      m[h.size+i]? = some ((r.dependencies.mapM fun j => m[j]?.join).bind fun xs =>
        if r.party == p then reply (h.size+i) else r.respond (input (h.size+i)) xs) := by
  induction g generalizing h with
  | nil =>
    change (Except.ok h : Except String _) = Except.ok m at ran
    cases ran
    exact ⟨rfl,fun _ _ => rfl,fun i r at_ => by simp at at_⟩
  | cons a g ih =>
    let read := fun j : Nat => h[j]?.join
    let y := (a.dependencies.mapM read).bind fun xs =>
      if a.party == p then reply h.size else a.respond (input h.size) xs
    have step : Protocol.step (Program.answer p input reply) h a = .ok (h.push y) := by
      unfold Protocol.step Round.dispatch y
      cases a.dependencies.mapM read <;> rfl
    rw [List.foldlM_cons,step] at ran
    obtain ⟨size,old,rest⟩ := ih ran
    have kept (j) (lt : j < h.size) : m[j]? = h[j]? := by
      rw [old j (by simp; omega),Array.getElem?_push_lt lt,Array.getElem?_eq_getElem lt]
    refine ⟨by simp at size ⊢; omega,kept,?_⟩
    intro i r atRound early
    cases i with
    | succ i =>
      have h' := rest i r (by simpa using atRound) (fun j hj => by
        have := early j hj
        simp only [Array.size_push]
        omega)
      simpa only [Array.size_push,Nat.add_right_comm h.size 1,Nat.add_assoc,Nat.add_comm 1] using h'
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at atRound
      subst a
      simp only [Nat.add_zero] at early ⊢
      rw [old _ (by simp),Array.getElem?_push_size]
      have same : r.dependencies.mapM (fun j => m[j]?.join) = r.dependencies.mapM read :=
        r.read_eq fun j hj => by simp only [read,kept j (early j hj)]
      rw [same]

/-- A schedule is valid when every round reads only earlier positions. -/
theorem valid_iff (g : Protocol I) (k : Nat) :
    g.valid k = true ↔ ∀ i r, g[i]? = some r → ∀ j ∈ r.dependencies, j < k + i := by
  simp only [Protocol.valid,List.all_eq_true,decide_eq_true_eq,Prod.forall,
    List.mk_mem_zipIdx_iff_getElem?]
  exact ⟨fun h i r => h r i,fun h r i => h i r⟩

/-- Every entry of the joint history is its own round applied to that
    history, whoever played it. Only the prover's entry is the candidate reply. -/
theorem entry {p : Party} {input : Nat → Rounds.Provider I Id} {reply : Nat → Option Message}
    {g : Protocol I} {m : History} {i : Nat} {r : Round I}
    (ran : Program.play g p input reply = .ok m) (atRound : g[i]? = some r) :
    m[i]? = some ((r.dependencies.mapM fun j => m[j]?.join).bind fun xs =>
      if r.party == p then reply i else r.respond (input i) xs) := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  rename_i ok
  have early := (valid_iff g 0).mp (by simpa using ok) i r atRound
  simpa using (fold ran).2.2 i r atRound (by simpa using early)

/-- A valid schedule always produces a history. Refusals are entries. -/
theorem played {p : Party} (input : Nat → Rounds.Provider I Id) (reply : Nat → Option Message)
    {g : Protocol I} (ok : g.valid = true) : ∃ m, Program.play g p input reply = .ok m := by
  have total (g : Protocol I) (h : History) :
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
