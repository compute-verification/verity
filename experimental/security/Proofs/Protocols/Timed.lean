import security.Proofs.Conjunction
import verity.protocols.accounting.memory.PoUS

/-! What the verifier's bit says about a pass of timed reads. The memory
    attester publishes the store it checks against, then runs `pous`. The
    prover's replies are arbitrary. A positive verdict holds exactly when
    every probe's check passed on this run's address, reply and measurement. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round Message History)
variable {I : Inputs} {n : Nat}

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

private theorem valid_iff (g : Protocol I) (k : Nat) :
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

section
variable {X Y S : Type} (p a v : Party) (count : Nat) (stored : I a S) (encode : S → Message)
  (witness : I p X) (address : Fin count → I a Message) (measurement : Fin count → I a Y)
  (read : X → Message → Option Message) (timely : Fin count → Y → List Message → Bool)

/-- `pous` below the store its attester publishes. The store is no output. -/
def timedReads : Protocol I :=
  (Rounds.source a stored encode).unmark ++
    Rounds.pous p a v count witness address measurement read timely

private theorem triple {α : Type} {β : Type 1} (f : α → List β) (three : ∀ x, (f x).length = 3)
    (l : List α) (j k : Nat) (lt : k < 3) :
    (l.flatMap f)[3*j+k]? = l[j]?.bind fun x => (f x)[k]? := by
  induction l generalizing j with
  | nil => simp
  | cons x l ih =>
    rw [List.flatMap_cons]
    cases j with
    | zero => simp [List.getElem?_append_left (show k < (f x).length by rw [three]; exact lt)]
    | succ j =>
      rw [List.getElem?_append_right (by rw [three]; omega),three,
        show 3*(j+1)+k-3 = 3*j+k by omega,ih]
      simp

private theorem probes_length {α : Type} {β : Type 1} (f : α → List β) (three : ∀ x, (f x).length = 3)
    (l : List α) : (l.flatMap f).length = 3 * l.length := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [List.flatMap_cons,three,ih]; omega

/-- The five kinds of round, at their positions in the closed schedule. -/
theorem timedReads_rounds :
    let g : Protocol I := timedReads p a v count stored encode witness address measurement read timely
    g[0]? = some ⟨a,[],.ask stored,fun x _ => some (encode x),false⟩ ∧
    (∀ i : Fin count,
      g[3*i.val+1]? = some (Rounds.challenge a [0] (address i)) ∧
      g[3*i.val+2]? = some ⟨p,[3*i.val+1],.ask witness,fun x xs => xs.head?.bind (read x),false⟩ ∧
      g[3*i.val+3]? = some ⟨a,[0,3*i.val+1,3*i.val+2],.ask (measurement i),
        fun y xs => some [timely i y xs],false⟩) ∧
    g[3*count+1]? = some ⟨a,(List.range count).map (fun i => 3*i+3),.none,
      fun _ => Protocol.andBits,false⟩ ∧
    g[3*count+2]? = some (Protocol.allOf v [3*count+1]) ∧ g.length = 3*count+3 := by
  intro g
  let probe := fun i : Fin count =>
    ([Rounds.challenge a [0] (address i),
      ⟨p,[1+3*i.val],.ask witness,fun x xs => xs.head?.bind (read x),false⟩,
      ⟨a,[0,1+3*i.val,1+3*i.val+1],.ask (measurement i),fun y xs => some [timely i y xs],false⟩] :
      List (Round I))
  have shape : g = (Rounds.source a stored encode).unmark ++ ((List.finRange count).flatMap probe ++
      [{Protocol.allOf a ((List.range count).map (fun i => 3*i+3)) with output := false},
       Protocol.allOf v [3*count+1]]) := rfl
  have three (i : Fin count) : (probe i).length = 3 := by simp [probe]
  have size : ((List.finRange count).flatMap probe).length = 3*count := by
    rw [probes_length probe three,List.length_finRange]
  have at_ (i : Fin count) (k : Nat) (lt : k < 3) : g[3*i.val+k+1]? = (probe i)[k]? := by
    rw [shape,show 3*i.val+k+1 = 1+(3*i.val+k) by omega]
    change ([_] ++ _)[_]? = _
    rw [List.getElem?_append_right (by simp),List.length_singleton,Nat.add_sub_cancel_left,
      List.getElem?_append_left (by rw [size]; omega),triple probe three _ _ _ lt]
    simp
  refine ⟨rfl,fun i => ⟨at_ i 0 (by omega),?_,?_⟩,?_,?_,?_⟩
  · rw [at_ i 1 (by omega)]
    simp [probe,Nat.add_comm]
  · rw [at_ i 2 (by omega)]
    simp [probe,Nat.add_comm]
    omega
  · rw [shape,show 3*count+1 = 1+(3*count+0) by omega]
    change ([_] ++ _)[_]? = _
    rw [List.getElem?_append_right (by simp),List.length_singleton,Nat.add_sub_cancel_left,
      List.getElem?_append_right (by rw [size]; omega),size]
    simp [Protocol.allOf]
  · rw [shape,show 3*count+2 = 1+(3*count+1) by omega]
    change ([_] ++ _)[_]? = _
    rw [List.getElem?_append_right (by simp),List.length_singleton,Nat.add_sub_cancel_left,
      List.getElem?_append_right (by rw [size]; omega),size]
    simp
  · rw [shape]
    simp [Protocol.unmark,Rounds.source,size]

theorem timedReads_valid :
    (timedReads p a v count stored encode witness address measurement read timely).valid = true := by
  obtain ⟨first,probe,all,last,size⟩ :=
    timedReads_rounds p a v count stored encode witness address measurement read timely
  rw [valid_iff]
  intro k r here j dep
  by_cases zero : k = 0
  · subst k
    cases Option.some.inj (first.symm.trans here)
    simp at dep
  by_cases inside : k ≤ 3*count
  · let i : Fin count := ⟨(k-1)/3,by omega⟩
    have which : k = 3*i.val+1 ∨ k = 3*i.val+2 ∨ k = 3*i.val+3 := by
      simp only [i]
      omega
    rcases which with e | e | e <;> rw [e] at here ⊢
    · cases Option.some.inj ((probe i).1.symm.trans here)
      simp [Rounds.challenge] at dep
      omega
    · cases Option.some.inj ((probe i).2.1.symm.trans here)
      simp at dep
      omega
    · cases Option.some.inj ((probe i).2.2.symm.trans here)
      simp at dep
      omega
  · by_cases eq : k = 3*count+1
    · subst k
      cases Option.some.inj (all.symm.trans here)
      simp at dep
      omega
    · by_cases eq : k = 3*count+2
      · subst k
        cases Option.some.inj (last.symm.trans here)
        simp [Protocol.allOf] at dep
        omega
      · rw [List.getElem?_eq_none (by omega)] at here
        contradiction

/-- The closed schedule is Core's composition of the store with `pous`. -/
theorem timedReads_connect :
    (Rounds.source a stored encode).connect 1
      (Rounds.pous p a v count witness address measurement read timely) =
    .ok (timedReads p a v count stored encode witness address measurement read timely) := by
  have one : (Rounds.source a stored encode : Protocol I).outputs = [0] := by
    simp [Rounds.source,Protocol.outputs,List.zipIdx]
  have same (r : Round I) : r.reindex ((Rounds.source a stored encode : Protocol I).plug 1) = r := by
    have fixed : r.dependencies.map ((Rounds.source a stored encode : Protocol I).plug 1) =
        r.dependencies := by
      rw [List.map_congr_left (g := id),List.map_id]
      intro i _
      by_cases h : i < 1
      · simp [Protocol.plug,one,h]
        omega
      · simp only [Protocol.plug,h,ite_false,id]
        change 1 + (i - 1) = i
        omega
    cases r
    simpa [Round.reindex] using fixed
  have child : (Rounds.pous p a v count witness address measurement read timely).valid 1 = true := by
    have whole := (valid_iff _ 0).mp
      (timedReads_valid p a v count stored encode witness address measurement read timely)
    rw [valid_iff]
    intro k r here j dep
    have := whole (k+1) r (by simpa [timedReads,Protocol.unmark,Rounds.source] using here) j dep
    omega
  have store : (Rounds.source a stored encode : Protocol I).valid = true := by
    simp [Rounds.source,Protocol.valid,List.zipIdx]
  simp [Protocol.connect,child,store,one,timedReads,same]
  rfl

private theorem respond_ask {q : Party} {ids : List Nat} {A : Type} {req : I q A}
    {f : A → List Message → Option Message} {out : Bool} {provide : Rounds.Provider I Id}
    {xs : List Message} : (⟨q,ids,.ask req,f,out⟩ : Round I).respond provide xs =
      (provide req : Option A).bind fun x => f x xs := rfl

private theorem respond_none {q : Party} {ids : List Nat}
    {f : Unit → List Message → Option Message} {out : Bool} {provide : Rounds.Provider I Id}
    {xs : List Message} : (⟨q,ids,.none,f,out⟩ : Round I).respond provide xs = f () xs := rfl

private theorem mapM_some {α : Type} (rd : Nat → Option α) (ids : List Nat) (xs : List α) :
    ids.mapM rd = some xs ↔ ids.map rd = xs.map some := by
  induction ids generalizing xs with
  | nil => cases xs <;> simp
  | cons j ids ih =>
    rw [List.mapM_cons]
    cases xs with
    | nil => cases rd j <;> cases ids.mapM rd <;> simp
    | cons x xs => cases hj : rd j <;> cases h : ids.mapM rd <;> simp [← ih,h,hj]

private theorem every_true (rd : Nat → Option Message) (ids : List Nat) :
    (ids.mapM rd).bind Protocol.andBits = some [true] ↔
      ids ≠ [] ∧ ∀ j ∈ ids, rd j = some [true] := by
  constructor
  · intro h
    obtain ⟨xs,got,ok⟩ := Option.bind_eq_some_iff.mp h
    rw [mapM_some] at got
    unfold Protocol.andBits at ok
    split at ok <;> try contradiction
    have both := Bool.and_eq_true_iff.mp (List.cons.inj (Option.some.inj ok)).1
    refine ⟨?_,fun j hj => ?_⟩
    · rintro rfl
      cases xs <;> simp at got both
    · have mem : rd j ∈ xs.map some := got ▸ List.mem_map_of_mem hj
      obtain ⟨x,hx,eq⟩ := List.mem_map.mp mem
      rw [← eq,eq_of_beq (List.all_eq_true.mp both.2 x hx)]
  · rintro ⟨ne,all⟩
    have got : ids.mapM rd = some (ids.map fun _ => [true]) := by
      rw [mapM_some,List.map_map]
      exact List.map_congr_left fun j hj => all j hj
    rw [got]
    cases ids with
    | nil => exact (ne rfl).elim
    | cons => simp [Protocol.andBits]

/-- ⟨P,V⟩ = 1 exactly when the attester had a store to publish and, on
    every probe, an address to release, a reply from the prover, a
    measurement of that reply and a passing check of these three against
    the published store. No reads, a refusal or a missing measurement reject. -/
theorem timedReads_verdict (t : RunInputs I n) (attester : a ≠ p) (verifier : v ≠ p)
    {m : History}
    (ran : Program.play (timedReads p a v count stored encode witness address measurement read timely)
      p t.input t.reply = .ok m) :
    m[3*count+2]?.join = some [true] ↔
      0 < count ∧ ∃ s, t.input 0 stored = some s ∧ ∀ i : Fin count, ∃ q r y,
        t.input (3*i.val+1) (address i) = some q ∧ t.reply (3*i.val+2) = some r ∧
        t.input (3*i.val+3) (measurement i) = some y ∧ timely i y [encode s,q,r] = true := by
  obtain ⟨first,probe,all,last,_⟩ :=
    timedReads_rounds p a v count stored encode witness address measurement read timely
  have na : (a == p) = false := by simpa using attester
  have nv : (v == p) = false := by simpa using verifier
  let rd := fun j : Nat => m[j]?.join
  have at_ {i : Nat} {r : Round I} (h : (timedReads p a v count stored encode witness address
      measurement read timely)[i]? = some r) :
      rd i = (r.dependencies.mapM rd).bind fun xs =>
        if r.party == p then t.reply i else r.respond (t.input i) xs := by
    simp only [rd,entry ran h,Option.join_some]
  have e0 : rd 0 = (t.input 0 stored : Option S).bind fun s => some (encode s) := by
    rw [at_ first]
    simp [na,respond_ask]
  have e1 (i : Fin count) : rd (3*i.val+1) =
      (rd 0).bind fun _ => (t.input (3*i.val+1) (address i) : Option Message) := by
    rw [at_ (probe i).1]
    simp only [Rounds.challenge,List.mapM_cons,List.mapM_nil]
    cases rd 0 <;> simp [na,respond_ask]
  have e2 (i : Fin count) : rd (3*i.val+2) = (rd (3*i.val+1)).bind fun _ => t.reply (3*i.val+2) := by
    rw [at_ (probe i).2.1]
    simp only [List.mapM_cons,List.mapM_nil]
    cases rd (3*i.val+1) <;> simp
  have e3 (i : Fin count) : rd (3*i.val+3) =
      (rd 0).bind fun d => (rd (3*i.val+1)).bind fun q => (rd (3*i.val+2)).bind fun r =>
        (t.input (3*i.val+3) (measurement i) : Option Y).bind fun y => some [timely i y [d,q,r]] := by
    rw [at_ (probe i).2.2]
    simp only [List.mapM_cons,List.mapM_nil]
    cases rd 0 <;> cases rd (3*i.val+1) <;> cases rd (3*i.val+2) <;> simp [na,respond_ask]
  have eA : rd (3*count+1) =
      (((List.range count).map (fun i => 3*i+3)).mapM rd).bind Protocol.andBits := by
    rw [at_ all]
    simp [na,respond_none]
  have eV : rd (3*count+2) = ([3*count+1].mapM rd).bind Protocol.andBits := by
    rw [at_ last]
    simp [Protocol.allOf,nv,respond_none]
  have top : rd (3*count+2) = some [true] ↔ rd (3*count+1) = some [true] := by
    rw [eV,every_true]
    simp
  change rd (3*count+2) = some [true] ↔ _
  rw [top,eA,every_true]
  simp only [ne_eq,List.map_eq_nil_iff,List.range_eq_nil,List.mem_map,List.mem_range,
    forall_exists_index,and_imp,forall_apply_eq_imp_iff₂]
  constructor
  · rintro ⟨some_,each⟩
    have one (i : Fin count) : rd (3*i.val+3) = some [true] := each i.val i.isLt
    refine ⟨Nat.pos_of_ne_zero some_,?_⟩
    cases s : (t.input 0 stored : Option S) with
    | none =>
      have h := one ⟨0,Nat.pos_of_ne_zero some_⟩
      rw [e3,e0,s] at h
      contradiction
    | some s0 =>
      refine ⟨s0,rfl,fun i => ?_⟩
      have h := one i
      rw [e3,e2,e1,e0,s] at h
      cases q : (t.input (3*i.val+1) (address i) : Option Message) <;>
        cases r : t.reply (3*i.val+2) <;>
        cases y : (t.input (3*i.val+3) (measurement i) : Option Y) <;> simp [q,r,y] at h
      exact ⟨_,_,_,rfl,rfl,rfl,h⟩
  · rintro ⟨pos,s0,s,each⟩
    refine ⟨Nat.ne_of_gt pos,fun i lt => ?_⟩
    obtain ⟨q,r,y,hq,hr,hy,ok⟩ := each ⟨i,lt⟩
    change rd (3*(⟨i,lt⟩ : Fin count).val+3) = _
    rw [e3,e2,e1,e0,s]
    simp [hq,hr,hy,ok]

/-- ⟨P,V⟩ = 1 on the pass: the verifier's only output is one true bit. -/
def passed (t : RunInputs I n) : Prop :=
  ∃ m, Program.play (timedReads p a v count stored encode witness address measurement read timely)
    p t.input t.reply = .ok m ∧ m[3*count+2]?.join = some [true]

/-- Every run has a history, so the verdict is a property of the run's
    inputs and candidate replies alone. -/
theorem passed_iff (t : RunInputs I n) (attester : a ≠ p) (verifier : v ≠ p) :
    passed p a v count stored encode witness address measurement read timely t ↔
      0 < count ∧ ∃ s, t.input 0 stored = some s ∧ ∀ i : Fin count, ∃ q r y,
        t.input (3*i.val+1) (address i) = some q ∧ t.reply (3*i.val+2) = some r ∧
        t.input (3*i.val+3) (measurement i) = some y ∧ timely i y [encode s,q,r] = true := by
  obtain ⟨m,ran⟩ := played (p := p) t.input t.reply
    (timedReads_valid p a v count stored encode witness address measurement read timely)
  rw [← timedReads_verdict p a v count stored encode witness address measurement read timely
    t attester verifier ran]
  exact ⟨fun ⟨_,again,yes⟩ => by cases ran.symm.trans again; exact yes,fun yes => ⟨m,ran,yes⟩⟩

/-- The verdict reads the attester's store, addresses and measurements and
    the prover's replies to the probes. It reads no declaration, no
    witness and no other input of the run. -/
theorem passed_congr (t u : RunInputs I n) (attester : a ≠ p) (verifier : v ≠ p)
    (store : t.input 0 stored = u.input 0 stored)
    (probes : ∀ i : Fin count,
      t.input (3*i.val+1) (address i) = u.input (3*i.val+1) (address i) ∧
      t.reply (3*i.val+2) = u.reply (3*i.val+2) ∧
      t.input (3*i.val+3) (measurement i) = u.input (3*i.val+3) (measurement i)) :
    passed p a v count stored encode witness address measurement read timely t ↔
      passed p a v count stored encode witness address measurement read timely u := by
  rw [passed_iff p a v count stored encode witness address measurement read timely t attester verifier,
    passed_iff p a v count stored encode witness address measurement read timely u attester verifier,
    store]
  have same (i : Fin count) := probes i
  simp only [same]

end
end Verity.Properties
