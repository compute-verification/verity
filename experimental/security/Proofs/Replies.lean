import security.Proofs.Computation
import security.Proofs.Correspondence

/-! What a realized prover program sent, as facts about its unrolled
    circuit C_P. A reply bit is the value of an output gate at a position
    the earlier frames determine, and a reply is fixed by what reached P
    through its round. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type}

namespace CircuitDescription

/-- The gate behind the k-th output, counting repeated sends. -/
def outputAt (C : CircuitDescription Op) (k : Nat) : Option C.Gate :=
  if h : k < C.outputCount then some (C.output ⟨k,h⟩) else none

end CircuitDescription

namespace Program
open Rounds (Party Inputs)
variable {I : Inputs} {n : Nat}

theorem History.outputAt (h : History Op n) (k : Nat) : h.circuit.outputAt k = h.outputs[k]? := by
  unfold CircuitDescription.outputAt
  change (if lt : k < h.outputs.length then some (h.outputs.get ⟨k,lt⟩) else none) = _
  split
  · rename_i lt; simp [List.getElem?_eq_getElem lt]
  · rename_i ge; simp [List.getElem?_eq_none (Nat.le_of_not_gt ge)]

theorem History.sent_source (h : History Op n) (k : Nat) :
    (h.circuit.outputAt k).map h.value = h.sent[k]? := by
  rw [h.outputAt,← h.sends,List.getElem?_map]

/-- Bit k of a framed reply sits behind two markers per earlier bit. -/
theorem frame_bit (xs : Rounds.Message) (k : Nat) (lt : k < xs.length) :
    (frame (some xs))[2*k+2]? = some xs[k] := by
  have body (ys : List Bool) (j : Nat) (hj : j < ys.length) (tail : List Bool) :
      ((ys.flatMap fun b => [true,b]) ++ tail)[2*j+1]? = some ys[j] := by
    induction ys generalizing j with
    | nil => simp at hj
    | cons y ys ih =>
      cases j with
      | zero => simp
      | succ j =>
        have step : 2*(j+1)+1 = (2*j+1)+2 := by omega
        simpa [step] using ih j (by simpa using hj)
  simpa [frame] using body xs k lt [false]

/-- Frames sent before round i. Only P's own reached rounds contribute. -/
def offset (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) (i : Nat) : Nat :=
  (((turns a p m).take i).flatMap Turn.outgoing).length

theorem sends_append (xs ys : List Event) : sends (xs ++ ys) = sends xs + sends ys := by
  induction xs with
  | nil => simp [sends]
  | cons e xs ih => cases e <;> simp [sends,ih] <;> omega

theorem sends_transmit (k : Nat) : sends (List.replicate k .transmit) = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ,sends,ih]

private theorem sends_deliver (s : Source) (bits : List Bool) :
    sends (bits.map (Event.deliver s)) = 0 := by
  induction bits with
  | nil => rfl
  | cons b bits ih => simpa [sends] using ih

/-- What dependency j delivers to P at round i. P's own replies add nothing. -/
private def delivery (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) (i j : Nat) :
    Option (List Event) := do
  let sender ← a[j]?.map Rounds.Round.party
  let xs ← (m.toList.take i)[j]?.join
  if sender == p then return []
  return (frame (some xs)).map (Event.deliver (.message sender))

/-- The local view of round i in closed form. -/
private theorem turn_eq (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) {i : Nat}
    (lt : i < a.length) :
    (turns a p m)[i]? = some (if a[i].party = p then
      match a[i].dependencies.mapM (delivery a p m i) with
      | some inputs => ⟨inputs.flatten,frame (m[i]?.join)⟩
      | none => ⟨[],[]⟩
    else ⟨[],[]⟩) := by
  simp only [turns,List.getElem?_map,List.getElem?_range lt,Option.map_some,Option.some.injEq,
    Id.run,List.getElem?_eq_getElem lt]
  by_cases mine : a[i].party = p
  · simp only [mine,beq_self_eq_true,↓reduceIte]
    change (match a[i].dependencies.mapM (delivery a p m i) with
      | some inputs => (pure ⟨inputs.flatten,frame (m[i]?.join)⟩ : Id Turn)
      | _ => pure ⟨[],[]⟩) = _
    cases a[i].dependencies.mapM (delivery a p m i) <;> rfl
  · have other : (a[i].party == p) = false := by simpa using mine
    simp only [other,mine,↓reduceIte]
    rfl

private theorem inside.{u} {α : Type u} {l : List α} {i : Nat} {x : α} (h : l[i]? = some x) :
    i < l.length := (List.getElem?_eq_some_iff.mp h).1

private theorem mapM_all {α β : Type} {f : α → Option β} {good : β → Prop}
    (each : ∀ x y, f x = some y → good y) :
    ∀ {l : List α} {ys : List β}, l.mapM f = some ys → ∀ y ∈ ys, good y := by
  intro l
  induction l with
  | nil =>
    intro ys h y mem
    rw [List.mapM_nil] at h
    cases Option.some.inj h
    cases mem
  | cons x l ih =>
    intro ys h
    rw [List.mapM_cons] at h
    cases hx : f x <;> cases hl : l.mapM f <;> simp [hx,hl] at h
    subst ys
    intro y mem
    rcases List.mem_cons.mp mem with rfl | tail
    · exact each x _ hx
    · exact ih hl y tail

private theorem mapM_congr {α β : Type} {f g : α → Option β} {l : List α}
    (same : ∀ x ∈ l, f x = g x) : l.mapM f = l.mapM g := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.mapM_cons,List.mapM_cons,same x (by simp),ih fun y h => same y (List.mem_cons_of_mem _ h)]

/-- A turn is skipped, or it delivers messages only and frames m[i]. -/
theorem turn_shape (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) {i : Nat} {t : Turn}
    (atTurn : (turns a p m)[i]? = some t) :
    t = ⟨[],[]⟩ ∨ (sends t.incoming = 0 ∧ t.outgoing = frame (m[i]?.join)) := by
  have lt : i < a.length := by simpa [turns] using inside atTurn
  rw [turn_eq a p m lt] at atTurn
  cases Option.some.inj atTurn
  split
  · split
    · rename_i inputs args
      refine .inr ⟨?_,rfl⟩
      have quiet : ∀ j y, delivery a p m i j = some y → sends y = 0 := by
        intro j y h
        simp only [delivery,bind,Option.bind_eq_some_iff,Option.map_eq_some_iff] at h
        obtain ⟨sender,_,xs,_,h⟩ := h
        split at h <;> cases Option.some.inj h
        · rfl
        · exact sends_deliver _ _
      have each := mapM_all quiet args
      change sends inputs.flatten = 0
      clear args
      induction inputs with
      | nil => rfl
      | cons y ys ih =>
        rw [List.flatten_cons,sends_append,each y (by simp),Nat.zero_add]
        exact ih fun z hz => each z (List.mem_cons_of_mem _ hz)
    · exact .inl rfl
  · exact .inl rfl

/-- A prover round whose dependencies all arrived frames exactly the
    reply recorded in the joint history, an abort included. -/
theorem turn_outgoing (a : Rounds.Protocol I) (p : Party) (m : Rounds.History)
    {i : Nat} {r : Rounds.Round I} (atRound : a[i]? = some r) (mine : r.party = p)
    (deps : ∀ j ∈ r.dependencies, j < i ∧ ∃ xs, m[j]?.join = some xs) :
    ((turns a p m)[i]?).map Turn.outgoing = some (frame (m[i]?.join)) := by
  have lt := inside atRound
  cases Option.some.inj ((List.getElem?_eq_getElem lt).symm.trans atRound)
  have arrive : ∀ l : List Nat, (∀ j ∈ l, j < i ∧ ∃ xs, m[j]?.join = some xs) →
      ∃ ys, l.mapM (delivery a p m i) = some ys := by
    intro l
    induction l with
    | nil => exact fun _ => ⟨[],rfl⟩
    | cons j l ih =>
      intro all
      obtain ⟨⟨before,xs,got⟩,rest⟩ := List.forall_mem_cons.mp all
      obtain ⟨ys,tail⟩ := ih rest
      have known : j < a.length := Nat.lt_trans before lt
      have read : (m.toList.take i)[j]?.join = some xs := by
        rw [List.getElem?_take_of_lt before,Array.getElem?_toList]
        exact got
      rw [List.mapM_cons,tail]
      by_cases own : a[j].party = p <;>
        simp [delivery,List.getElem?_eq_getElem known,read,own]
  obtain ⟨ys,ok⟩ := arrive _ deps
  rw [turn_eq a p m lt,ite_eq_left mine,ok]
  rfl

/-- Whether a prover round is reached, and what it delivers to P,
    depend only on the messages that round lists. -/
theorem turn_congr (a : Rounds.Protocol I) (p : Party) {m m' : Rounds.History} {i : Nat}
    (deps : ∀ r, a[i]? = some r → r.party = p →
      ∀ j ∈ r.dependencies, m[j]?.join = m'[j]?.join) :
    ((turns a p m)[i]?).map Turn.incoming = ((turns a p m')[i]?).map Turn.incoming ∧
    ((turns a p m)[i]?).map (·.outgoing.isEmpty) =
      ((turns a p m')[i]?).map (·.outgoing.isEmpty) := by
  by_cases lt : i < a.length
  · rw [turn_eq a p m lt,turn_eq a p m' lt]
    by_cases mine : a[i].party = p
    · have same : a[i].dependencies.mapM (delivery a p m i) =
          a[i].dependencies.mapM (delivery a p m' i) := by
        apply mapM_congr
        intro j mem
        have eq := deps _ (List.getElem?_eq_getElem lt) mine j mem
        by_cases before : j < i <;>
          simp only [delivery,List.getElem?_take,before,↓reduceIte,Array.getElem?_toList,eq]
      have full (x : Option Rounds.Message) : (frame x).isEmpty = false := by cases x <;> rfl
      rw [ite_eq_left mine,ite_eq_left mine,same]
      split <;> simp [full]
    · rw [ite_eq_right mine,ite_eq_right mine]
      exact ⟨rfl,rfl⟩
  · have none (m : Rounds.History) : (turns a p m)[i]? = none :=
      List.getElem?_eq_none (by simpa [turns] using Nat.le_of_not_gt lt)
    rw [none m,none m']
    exact ⟨rfl,rfl⟩

variable {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Party} {input : Nat → Rounds.Provider I Id}
    {m : Rounds.History} {cut : Nat} {h : Σ k, History Op k}

/-- The trace recorded for a realized prefix is the history's own values. -/
theorem Realizes.trace (ok : Realizes eval P initial fresh a p input m cut h) :
    h.2.circuit.evaluate eval h.2.inputs = h.2.value := by
  obtain ⟨⟨q,_,rfl⟩,_⟩ := ok.path
  exact q.history.evaluates eval q.valid

/-- Every bit P sent before the cut is the value of one output gate of
    C_P. Its position depends only on the lengths of the earlier frames. -/
theorem Realizes.reply (ok : Realizes eval P initial fresh a p input m cut h)
    {i : Nat} (before : i < cut) {xs : Rounds.Message}
    (turn : ((turns a p m)[i]?).map Turn.outgoing = some (frame (some xs))) :
    Materialized h.2.value (fun b : Fin xs.length => xs[b])
      (fun b => h.2.circuit.outputAt (offset a p m i + 2*b.val + 2)) := by
  intro b
  obtain ⟨t,atTurn,out⟩ := Option.map_eq_some_iff.mp turn
  have inside : i < (turns a p m).length := by
    apply Classical.byContradiction
    intro ge
    rw [List.getElem?_eq_none (Nat.le_of_not_gt ge)] at atTurn
    contradiction
  have split : (turns a p m).take cut =
      (turns a p m).take i ++ t :: ((turns a p m).take cut).drop (i+1) := by
    have here : ((turns a p m).take cut)[i]? = some t := by
      rw [List.getElem?_take_of_lt before]; exact atTurn
    have len : i < ((turns a p m).take cut).length := by
      apply Classical.byContradiction
      intro ge
      rw [List.getElem?_eq_none (Nat.le_of_not_gt ge)] at here
      contradiction
    have piece := List.take_append_drop i ((turns a p m).take cut)
    rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt before),
      List.drop_eq_getElem_cons len] at piece
    rw [Option.some.inj ((List.getElem?_eq_getElem len).symm.trans here)] at piece
    exact piece.symm
  have bit := frame_bit xs b.val b.isLt
  rw [History.sent_source,ok.path.2,split,List.flatMap_append,List.flatMap_cons,out]
  unfold offset
  rw [Nat.add_assoc,List.getElem?_append_right (Nat.le_add_right _ _),Nat.add_sub_cancel_left,
    List.getElem?_append_left (List.getElem?_eq_some_iff.mp bit).1]
  exact bit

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

/-- **One unrolling.** A program without branches that receives and
    sends in the same pattern executes the same gates and sends from the
    same positions, whatever the bits. A branch can break this. -/
theorem Realizes.unrolled {k : Nat} {h h' : History Op k}
    {initial' : Fin n → Initial × Bool} {fresh' : Nat → List Fresh}
    {input' : Nat → Rounds.Provider I Id} {m' : Rounds.History} (straight : P.straight)
    (l : Realizes eval P initial fresh a p input m cut ⟨k,h⟩)
    (r : Realizes eval P initial' fresh' a p input' m' cut ⟨k,h'⟩)
    (shape : (events ((turns a p m).take cut) fresh).map Event.shape =
      (events ((turns a p m').take cut) fresh').map Event.shape) :
    h.gate = h'.gate ∧ h.outputs = h'.outputs := by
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
  refine ⟨funext fun g => (gates g).symm,?_⟩
  rw [outs]
  exact (List.map_id _).symm

/-- Vary the run under one program and one schedule. If the output
    positions and the lengths of the earlier frames stay the same, one
    gate supplies each bit of the reply at round i throughout the family.
    A program that branches before this reply can break either premise. -/
theorem replies_match {W : Type} {E : W → Prop} (nonempty : ∃ w, E w) {k len : Nat}
    {initial : W → Fin n → Initial × Bool} {fresh : W → Nat → List Fresh}
    {input : W → Nat → Rounds.Provider I Id} {m : W → Rounds.History} {h : W → History Op k}
    (ok : ∀ w, E w → Realizes eval P (initial w) (fresh w) a p (input w) (m w) cut ⟨k,h w⟩)
    {i : Nat} (before : i < cut) (bits : W → Bits len)
    (turn : ∀ w, E w → ((turns a p (m w))[i]?).map Turn.outgoing =
      some (frame (some (List.ofFn (bits w)))))
    (aligned : ∀ u w, E u → E w →
      (h u).outputs = (h w).outputs ∧ offset a p (m u) i = offset a p (m w) i) :
    Matches E (fun w => (h w).value) bits (fun _ => True) (fun _ => True) := by
  obtain ⟨w₀,h₀⟩ := nonempty
  refine match_inputs (source := fun b => (h w₀).outputs[offset a p (m w₀) i + 2*b.val + 2]?)
    (fun _ _ _ => trivial) ⟨w₀,h₀⟩ fun w hw b => ?_
  have bit : ((h w).circuit.outputAt (offset a p (m w) i + 2*b.val + 2)).map (h w).value =
      some (List.ofFn (bits w))[b.val] := (ok w hw).reply before (turn w hw) ⟨b.val,by simp⟩
  rw [History.outputAt,← (aligned w₀ w h₀ hw).1,← (aligned w₀ w h₀ hw).2] at bit
  simpa using bit


private def piece (fresh : Nat → List Fresh) (t : Turn) (k : Nat) : List Event :=
  if t.outgoing.isEmpty then []
  else t.incoming ++ (fresh k).map Fresh.event ++ List.replicate t.outgoing.length .transmit

private theorem events_piece (A : List Turn) (fresh : Nat → List Fresh) :
    events A fresh = A.zipIdx.flatMap fun x => piece fresh x.1 x.2 := rfl

private theorem events_append (A B : List Turn) (fresh : Nat → List Fresh) :
    events (A ++ B) fresh = events A fresh ++
      (B.zipIdx A.length).flatMap fun x => piece fresh x.1 x.2 := by
  simp only [events_piece,List.zipIdx_append,List.flatMap_append,Nat.zero_add]

private theorem events_congr (A : List Turn) {fresh fresh' : Nat → List Fresh}
    (same : ∀ k, k < A.length → fresh k = fresh' k) : events A fresh = events A fresh' := by
  have go : ∀ L : List (Turn × Nat), (∀ x ∈ L, fresh x.2 = fresh' x.2) →
      (L.flatMap fun x => piece fresh x.1 x.2) = L.flatMap fun x => piece fresh' x.1 x.2 := by
    intro L
    induction L with
    | nil => intro _; rfl
    | cons x L ih =>
      intro all
      rw [List.flatMap_cons,List.flatMap_cons,ih fun y h => all y (List.mem_cons_of_mem _ h)]
      simp only [piece,all x (by simp)]
  apply go
  intro x mem
  obtain ⟨r,i⟩ := x
  have := List.mem_zipIdx mem
  exact same i (by omega)

private theorem fresh_quiet (bits : List Fresh) : sends (bits.map Fresh.event) = 0 := by
  induction bits with
  | nil => rfl
  | cons e es ih => cases e <;> simpa [Fresh.event,sends] using ih

private theorem sends_events (A : List Turn) (fresh : Nat → List Fresh)
    (quiet : ∀ t ∈ A, t.outgoing = [] ∨ sends t.incoming = 0) :
    sends (events A fresh) = (A.flatMap Turn.outgoing).length := by
  have go : ∀ (A : List Turn) (s : Nat), (∀ t ∈ A, t.outgoing = [] ∨ sends t.incoming = 0) →
      sends ((A.zipIdx s).flatMap fun x => piece fresh x.1 x.2) =
        (A.flatMap Turn.outgoing).length := by
    intro A
    induction A with
    | nil => intro _ _; rfl
    | cons t A ih =>
      intro s quiet
      rw [List.zipIdx_cons,List.flatMap_cons,List.flatMap_cons,sends_append,List.length_append,
        ih (s+1) fun u h => quiet u (List.mem_cons_of_mem _ h)]
      congr 1
      simp only [piece]
      rcases quiet t (by simp) with empty | silent
      · simp [empty,sends]
      · split
        · rename_i empty; simp [List.isEmpty_iff.mp empty,sends]
        · rw [sends_append,sends_append,silent,fresh_quiet,sends_transmit]; omega
  exact go A 0 quiet

/-- **Causality for replies.** One program and the same initial inputs.
    If both runs reached the same prover rounds through round i and
    delivered the same messages and fresh bits to P at each of them, P
    sent the same frames through round i. Later deliveries, including a
    challenge released after round i, cannot change them. -/
theorem Realizes.fixed {fresh' : Nat → List Fresh} {input' : Nat → Rounds.Provider I Id}
    {m' : Rounds.History} {cut' : Nat} {h' : Σ k, History Op k}
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh' a p input' m' cut' h')
    {i : Nat} (before : i < cut) (before' : i < cut')
    (same : ∀ k, k ≤ i → fresh k = fresh' k ∧
      ((turns a p m)[k]?).map Turn.incoming = ((turns a p m')[k]?).map Turn.incoming ∧
      ((turns a p m)[k]?).map (·.outgoing.isEmpty) =
        ((turns a p m')[k]?).map (·.outgoing.isEmpty)) :
    (turns a p m).take (i+1) = (turns a p m').take (i+1) := by
  have quiet (m : Rounds.History) (c : Nat) :
      ∀ t ∈ (turns a p m).take c, t.outgoing = [] ∨ sends t.incoming = 0 := by
    intro t mem
    obtain ⟨k,atTurn⟩ := List.mem_iff_getElem?.mp (List.mem_of_mem_take mem)
    rcases turn_shape a p m atTurn with rfl | ok
    · exact .inl rfl
    · exact .inr ok.1
  have step (j : Nat) (le : j ≤ i) (ih : (turns a p m).take j = (turns a p m').take j) :
      (turns a p m).take (j+1) = (turns a p m').take (j+1) := by
    obtain ⟨sameFresh,sameIn,sameEmpty⟩ := same j le
    rw [List.take_add_one,List.take_add_one,ih]
    congr 1
    cases atL : (turns a p m)[j]? with
    | none =>
      cases atR : (turns a p m')[j]? with
      | none => rfl
      | some _ => simp [atL,atR] at sameIn
    | some t =>
      cases atR : (turns a p m')[j]? with
      | none => simp [atL,atR] at sameIn
      | some t' =>
        simp only [atL,atR,Option.map_some,Option.some.injEq] at sameIn sameEmpty
        suffices out : t.outgoing = t'.outgoing by
          cases t; cases t'; simp_all
        rcases turn_shape a p m atL with rfl | ⟨_,shape⟩
        · exact (List.isEmpty_iff.mp (by simpa using sameEmpty.symm)).symm
        rcases turn_shape a p m' atR with rfl | ⟨_,shape'⟩
        · exact List.isEmpty_iff.mp (by simpa using sameEmpty)
        -- Both frames follow one common event prefix. The shorter is a prefix of the longer.
        have lenL : ((turns a p m).take j).length = j := by
          rw [List.length_take]
          exact Nat.min_eq_left (Nat.le_of_lt (List.getElem?_eq_some_iff.mp atL).1)
        have splitL : (turns a p m).take cut = (turns a p m).take j ++ t ::
            ((turns a p m).take cut).drop (j+1) := by
          have here : ((turns a p m).take cut)[j]? = some t := by
            rw [List.getElem?_take_of_lt (Nat.lt_of_le_of_lt le before)]; exact atL
          have len := (List.getElem?_eq_some_iff.mp here).1
          have cutPiece := List.take_append_drop j ((turns a p m).take cut)
          rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt (Nat.lt_of_le_of_lt le before)),
            List.drop_eq_getElem_cons len,
            Option.some.inj ((List.getElem?_eq_getElem len).symm.trans here)] at cutPiece
          exact cutPiece.symm
        have splitR : (turns a p m').take cut' = (turns a p m).take j ++ t' ::
            ((turns a p m').take cut').drop (j+1) := by
          have here : ((turns a p m').take cut')[j]? = some t' := by
            rw [List.getElem?_take_of_lt (Nat.lt_of_le_of_lt le before')]; exact atR
          have len := (List.getElem?_eq_some_iff.mp here).1
          have cutPiece := List.take_append_drop j ((turns a p m').take cut')
          rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt (Nat.lt_of_le_of_lt le before')),
            List.drop_eq_getElem_cons len,
            Option.some.inj ((List.getElem?_eq_getElem len).symm.trans here),← ih] at cutPiece
          exact cutPiece.symm
        let k := min t.outgoing.length t'.outgoing.length
        let common := events ((turns a p m).take j) fresh ++ t.incoming ++
          (fresh j).map Fresh.event
        let past := common ++ List.replicate k .transmit
        have full (fresh : Nat → List Fresh) (u : Turn) (rest : List Turn)
            (some : u.outgoing.isEmpty = false) :
            events ((turns a p m).take j ++ u :: rest) fresh =
              events ((turns a p m).take j) fresh ++ u.incoming ++ (fresh j).map Fresh.event ++
                List.replicate u.outgoing.length .transmit ++
                (rest.zipIdx (j+1)).flatMap fun x => piece fresh x.1 x.2 := by
          rw [events_append,lenL]
          simp only [List.zipIdx_cons,List.flatMap_cons,piece,some,Bool.false_eq_true,↓reduceIte,
            List.append_assoc]
        have nonemptyL : t.outgoing.isEmpty = false := by
          rw [shape]; cases m[j]?.join <;> rfl
        have nonemptyR : t'.outgoing.isEmpty = false := by
          rw [shape']; cases m'[j]?.join <;> rfl
        have cutAt (len : Nat) (le : k ≤ len) : List.replicate len Event.transmit =
            List.replicate k .transmit ++ List.replicate (len - k) .transmit := by
          rw [List.replicate_append_replicate]
          congr 1
          omega
        have left : past <+: events ((turns a p m).take cut) fresh := by
          rw [splitL,full fresh t _ nonemptyL,cutAt _ (Nat.min_le_left _ _)]
          exact ⟨List.replicate (t.outgoing.length - k) .transmit ++
            ((((turns a p m).take cut).drop (j+1)).zipIdx (j+1)).flatMap
              (fun x => piece fresh x.1 x.2),by simp only [past,common,List.append_assoc]⟩
        have right : past <+: events ((turns a p m').take cut') fresh' := by
          rw [splitR,full fresh' t' _ nonemptyR,cutAt _ (Nat.min_le_right _ _),
            ← events_congr _ (fresh := fresh) (fun c hc => (same c (by rw [lenL] at hc; omega)).1),
            ← sameIn,← sameFresh]
          exact ⟨List.replicate (t'.outgoing.length - k) .transmit ++
            ((((turns a p m').take cut').drop (j+1)).zipIdx (j+1)).flatMap
              (fun x => piece fresh' x.1 x.2),by simp only [past,common,List.append_assoc]⟩
        have equal := l.before r past left right
        have count : sends past = (((turns a p m).take j).flatMap Turn.outgoing).length + k := by
          have silent : sends t.incoming = 0 := by
            rcases turn_shape a p m atL with rfl | ok
            · rfl
            · exact ok.1
          simp only [past,common,sends_append,sends_transmit,silent,fresh_quiet,
            sends_events _ fresh (quiet m j)]
          omega
        rw [count,splitL,splitR,List.flatMap_append,List.flatMap_append,List.flatMap_cons,
          List.flatMap_cons,List.take_append,List.take_append] at equal
        simp only [Nat.le_add_right,List.take_of_length_le,Nat.add_sub_cancel_left,
          List.append_cancel_left_eq,List.take_append] at equal
        have short : t.outgoing.take k = t'.outgoing.take k := by
          have a := congrArg (List.take k) equal
          simpa [List.take_take,List.take_append,Nat.min_le_left,Nat.min_le_right,k] using a
        have size : t.outgoing.length = (frame (m[j]?.join)).length := by rw [shape]
        have size' : t'.outgoing.length = (frame (m'[j]?.join)).length := by rw [shape']
        rw [shape,shape'] at short ⊢
        have prefixed (x y : Option Rounds.Message) (order : (frame x).length ≤ (frame y).length)
            (short : (frame x).take (frame x).length = (frame y).take (frame x).length) :
            frame x = frame y := by
          rw [List.take_length] at short
          have glue : frame x ++ (frame y).drop (frame x).length = frame y ++ [] := by
            rw [List.append_nil]
            conv => lhs; arg 1; rw [short]
            exact List.take_append_drop _ _
          rw [(frame_unique glue).1]
        by_cases order : (frame (m[j]?.join)).length ≤ (frame (m'[j]?.join)).length
        · have e : k = (frame (m[j]?.join)).length := by
            simp only [k,size,size']; exact Nat.min_eq_left order
          exact prefixed _ _ order (e ▸ short)
        · have order' := Nat.le_of_lt (Nat.lt_of_not_ge order)
          have e : k = (frame (m'[j]?.join)).length := by
            simp only [k,size,size']; exact Nat.min_eq_right order'
          exact (prefixed _ _ order' (e ▸ short.symm)).symm
  have all : ∀ j, j ≤ i+1 → (turns a p m).take j = (turns a p m').take j := by
    intro j
    induction j with
    | zero => intro _; rfl
    | succ j ih => intro le; exact step j (by omega) (ih (by omega))
  exact all (i+1) (Nat.le_refl _)

end Program
end Verity
