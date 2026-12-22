import verity.runtime.Runtime

/-! Laws of Core's one loop, `Protocol.interact`, for any replies. A reply
    of none is an absent message. A reply that throws ends the run with no
    history. -/
set_option autoImplicit false
namespace Rounds
variable {I : Inputs} {check : List Message → Bool}

abbrev Reply (I : Inputs) := Nat → Round I → List Message → Except String (Option Message)

/-- Party v's rounds are answered by the protocol's own functions, with
    some provider for its private inputs. Every other round is arbitrary. -/
def Follows (v : Party) (reply : Reply I) : Prop :=
  ∀ i (r : Round I), r.party = v → ∃ provide : Provider I (Except String), reply i r = r.respond provide

/-- Core's `run` is the experiment in which every party follows. -/
theorem run_follows (v : Party) (provide : Provider I (Except String)) :
    Follows v fun _ (r : Round I) xs => r.respond provide xs := fun _ _ _ => ⟨provide,rfl⟩

/-- A schedule is valid when every round reads only earlier positions. -/
theorem Protocol.valid_iff (g : Protocol I) (k : Nat) :
    g.valid k = true ↔ ∀ i r, g[i]? = some r → ∀ j ∈ r.dependencies, j < k + i := by
  simp only [Protocol.valid,List.all_eq_true,decide_eq_true_eq,Prod.forall,
    List.mk_mem_zipIdx_iff_getElem?]
  exact ⟨fun h i r => h r i,fun h r i => h i r⟩

variable {reply : Reply I}

private theorem step_ok {h m : History} {r : Round I} (ran : Protocol.step reply h r = .ok m) :
    ∃ x, r.dispatch (reply h.size r) (fun i => h[i]?.join) = .ok x ∧ m = h.push x := by
  cases out : r.dispatch (reply h.size r) (fun i => h[i]?.join) with
  | error e => simp only [Protocol.step, out, Bind.bind, Except.bind] at ran; contradiction
  | ok x =>
    have step : Protocol.step reply h r = .ok (h.push x) := by unfold Protocol.step; rw [out]; rfl
    exact ⟨x,rfl,Except.ok.inj (ran.symm.trans step)⟩

/-- The loop appends one entry per round and never rewrites one. -/
theorem steps_extend {g : Protocol I} {h m : History} (ran : g.foldlM (Protocol.step reply) h = .ok m) :
    m.size = h.size + g.length ∧ ∀ i, i < h.size → m[i]? = h[i]? := by
  induction g generalizing h with
  | nil => cases ran; exact ⟨rfl,fun _ _ => rfl⟩
  | cons r g ih =>
    rw [List.foldlM_cons] at ran
    cases first : Protocol.step reply h r with
    | error e => rw [first] at ran; contradiction
    | ok next =>
      rw [first] at ran
      obtain ⟨x,-,rfl⟩ := step_ok first
      obtain ⟨size,keep⟩ := ih ran
      refine ⟨by rw [size, Array.size_push, List.length_cons]; omega,fun i lt => ?_⟩
      rw [keep i (by rw [Array.size_push]; omega), Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]

/-- A completed run has a valid schedule, and its last entry is the last
    round's dispatch on the entries before it. -/
theorem interact_last {g : Protocol I} {r : Round I} {m : History}
    (ran : Protocol.interact (g ++ [r]) reply = .ok m) :
    (∀ a ∈ r.dependencies, a < g.length) ∧
      ∃ x, r.dispatch (reply g.length r) (fun i => m[i]?.join) = .ok x ∧ m[g.length]? = some x := by
  unfold Protocol.interact at ran
  split at ran
  case isFalse => contradiction
  rename_i valid
  have early : ∀ a ∈ r.dependencies, a < g.length := by
    simpa using (Protocol.valid_iff (g ++ [r]) 0).mp (by simpa using valid) g.length r (by simp)
  refine ⟨early,?_⟩
  rw [List.foldlM_append] at ran
  cases before : g.foldlM (Protocol.step reply) #[] with
  | error e => rw [before] at ran; contradiction
  | ok h =>
    rw [before] at ran
    have size : h.size = g.length := by simpa using (steps_extend before).1
    have final : Protocol.step reply h r = .ok m := by
      change [r].foldlM (Protocol.step reply) h = .ok m at ran
      simpa using ran
    obtain ⟨x,sent,rfl⟩ := step_ok final
    have same : r.dependencies.mapM (fun i => (h.push x)[i]?.join) = r.dependencies.mapM fun i => h[i]?.join :=
      r.read_eq fun i mem => by
        have lt : i < h.size := size ▸ early i mem
        rw [Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]
    refine ⟨x,?_,by rw [← size, Array.getElem?_push_size]⟩
    rw [← size, ← sent]
    unfold Round.dispatch
    rw [same]

private theorem mapM_none {α β : Type} {f : α → Option β} {l : List α} {a : α} (mem : a ∈ l) (h : f a = none) :
    l.mapM f = none := by
  induction l with
  | nil => cases mem
  | cons b l ih =>
    rw [List.mapM_cons]
    rcases List.mem_cons.mp mem with rfl | later
    · simp [h]
    · rw [ih later]; cases f b <;> rfl

variable {g : Protocol I} {v : Party} {args : List Nat} {m : History}

/-- The verdict of a protocol that ends in one, for any replies of the
    other parties: absent unless every message it reads arrived, and then
    the check on those messages. -/
theorem verdict_eq (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m) :
    m[g.length]?.join = (args.mapM fun i => m[i]?.join).map fun ms => [check ms] := by
  obtain ⟨-,x,sent,last⟩ := interact_last ran
  obtain ⟨provide,own⟩ := honest g.length (verdict v args check) rfl
  rw [last, Option.join_some]
  rw [own] at sent
  have answer : ∀ xs, (verdict v args check : Round I).respond provide xs = .ok (some [check xs]) := fun _ => rfl
  unfold Round.dispatch at sent
  cases read : args.mapM fun i => m[i]?.join with
  | none =>
    have : (verdict v args check : Round I).dependencies.mapM (fun i => m[i]?.join) = none := read
    rw [this] at sent
    exact (Except.ok.inj sent).symm
  | some xs =>
    have : (verdict v args check : Round I).dependencies.mapM (fun i => m[i]?.join) = some xs := read
    rw [this] at sent
    exact (Except.ok.inj ((answer xs).symm.trans sent)).symm

/-- The verdict is one exactly when every message it reads arrived and
    the check accepts them, whoever computed them. -/
theorem verdict_one_of (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m) :
    m[g.length]?.join = some [true] ↔ ∃ ms, args.mapM (fun i => m[i]?.join) = some ms ∧ check ms = true := by
  rw [verdict_eq honest ran]
  cases args.mapM fun i => m[i]?.join <;> simp

/-- An omitted message that the verdict reads leaves no verdict. It is not
    a verdict of zero. -/
theorem verdict_absent_of (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m)
    {i : Nat} (read : i ∈ args) (omitted : m[i]?.join = none) : m[g.length]?.join = none := by
  rw [verdict_eq honest ran, mapM_none read omitted]
  rfl

/-! ## Valid schedules -/

namespace Protocol

private theorem all_zipIdx {α : Type 1} (l : List α) (k : Nat) (f : α × Nat → Bool) :
    (l.zipIdx k).all f = l.zipIdx.all fun (a,i) => f (a,k+i) := by
  induction l generalizing k f with
  | nil => rfl
  | cons a l ih =>
    rw [List.zipIdx_cons, List.zipIdx_cons, List.all_cons, List.all_cons, ih (k+1), ih (0+1)]
    simp [Nat.add_assoc, Nat.add_comm 1]

/-- A protocol is valid when each part is, the later one after the earlier. -/
theorem valid_append (g h : Protocol I) (n : Nat) :
    (g ++ h).valid n = (g.valid n && h.valid (n + g.length)) := by
  unfold valid
  rw [List.zipIdx_append, List.all_append]
  congr 1
  exact (all_zipIdx h (0 + g.length) _).trans (by simp [Nat.add_assoc])

end Protocol

/-- A closing verdict is valid when it reads only what came before it. -/
theorem valid_verdict (v : Party) (args : List Nat) (check : List Message → Bool) (n : Nat) :
    Protocol.valid ([verdict v args check] : Protocol I) n = args.all (· < n) := by
  simp [Protocol.valid, verdict]

end Rounds
