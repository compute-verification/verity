module

public import security.Properties.Computation
public import security.Proofs.Unroll
public import security.Definitions.Correspondence

@[expose] public section

namespace Verity.Program

/-- The global indices of turns let proofs cut a log at any decision.
    Erasing all other parties' events preserves the prover's entire replay
    at that prefix, including the check on the bits it sent. -/
theorem replay_view {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (z : Input n) (coins : Coins) (p : Rounds.Party)
    (h : Rounds.Log) (complete : Bool) :
    let check := fun rs : List Turn =>
      replay eval P z coins rs (if complete then none else some rs.length)
    check (turns p h) = check ((Rounds.Execution.view p h).map Turn.encode) := by
  have localize (i : Nat) :
      let rs := (Rounds.Execution.view p h).map Turn.encode
      turnEvents z.external coins i (turns p h) = turnEvents z.external coins i rs ∧
      (turns p h).flatMap Turn.outgoing = rs.flatMap Turn.outgoing := by
    induction h generalizing i with
    | nil => exact ⟨rfl,rfl⟩
    | cons e h ih =>
      cases ev : e.atParty p with
      | none =>
        simp only [turns,turn,Rounds.Execution.view,List.filterMap_cons,ev,List.map_cons,
          List.flatMap_cons,turnEvents]
        exact ih i
      | some a =>
        obtain ⟨same,out⟩ := ih i
        have more := (ih (i+1)).1
        simp only [turns,turn,Rounds.Execution.view,List.filterMap_cons,ev,List.map_cons,
          List.flatMap_cons,turnEvents] at same more out ⊢
        rw [same,more,out]
        exact ⟨rfl,rfl⟩
  obtain ⟨same,out⟩ := localize 0
  cases complete <;> simp [replay,events,same,out,-List.length_map]

theorem frame_length (xs : Rounds.Message) : (frame (some xs)).length = 2*xs.length+2 := by
  induction xs with
  | nil => rfl
  | cons b xs ih => simp [frame] at *; omega

/-- Even knowing only the concatenation, the first reply and the
    remaining bits are unique. This includes empty replies and aborts. -/
theorem frame_unique {a b : Option Rounds.Message} {s t : List Bool}
    (h : frame a ++ s = frame b ++ t) : a = b ∧ s = t := by
  cases a with
  | none => cases b <;> simp [frame] at * <;> assumption
  | some xs =>
    cases b with
    | none => simp [frame] at h
    | some ys =>
      induction xs generalizing ys with
      | nil => cases ys <;> simp [frame] at * <;> assumption
      | cons x xs ih =>
        cases ys with
        | nil => simp [frame] at h
        | cons y ys =>
          simp only [frame,List.flatMap_cons,List.cons_append,List.nil_append,
            List.cons.injEq,true_and] at h
          have rest := ih (ys := ys) (by simpa [frame] using h.2)
          exact ⟨by rw [h.1,Option.some.inj rest.1], rest.2⟩

/-- An earlier decision is unchanged by any later messages or aborts. -/
theorem replay_before {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (z : Input n) (coins : Coins)
    (rs later : List Turn) (cut : Nat) (bound : cut ≤ rs.length) :
    replay eval P z coins (rs ++ later) (some cut) =
      replay eval P z coins rs (some cut) := by
  have big : cut ≤ (rs ++ later).length := by simp; omega
  simp only [replay,Option.getD,big,bound,ite_true,List.take_append_of_le_length bound]

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {z : Input n} {coins : Coins}
    {rs : List Turn} {cut : Nat}
    {h : Σ k, History Op k}

theorem Realizes.path (ok : Realizes eval P z coins rs cut h) :
    (∃ q : State Op, run (start eval P z.initial) (events (rs.take cut) z.external coins) = some q ∧
      (⟨_,q.history⟩ : Σ k, History Op k) = h) ∧
    h.2.sent = (rs.take cut).flatMap Turn.outgoing := by
  have played := ok
  unfold Realizes at played
  dsimp only [replay,Option.getD,Option.isNone] at played
  split at played <;> try contradiction
  simp only [Option.filter] at played
  split at played
  · split at played
    · rename_i actual good
      cases Option.some.inj played
      exact ⟨execute_path P z.initial _ actual,eq_of_beq good⟩
    · contradiction
  · contradiction

theorem Realizes.outputs (ok : Realizes eval P z coins rs cut h) :
    List.ofFn (h.2.assigned.trace eval ∘ h.2.assigned.circuit.output) =
      (rs.take cut).flatMap Turn.outgoing := by
  obtain ⟨⟨q,ran,rfl⟩,same⟩ := ok.path
  exact (q.history.execution eval ((start_safe P z.initial).run ran).1.valid).trans same

/-- A data bit in a framed reply selects an output of the actual circuit.
    The offset counts all earlier transmissions, including aborts. -/
def replySource (C : CircuitDescription Op) (offset : Nat) {width : Nat} (i : Fin width) :=
  (List.ofFn C.output)[offset + (2*i.val+2)]?

private theorem data_bit (xs rest : List Bool) (i : Nat) (lt : i < xs.length) :
    (xs.flatMap (fun b => [true,b]) ++ rest)[2*i+1]? = xs[i]? := by
  induction xs generalizing i with
  | nil => contradiction
  | cons x xs ih =>
    cases i with
    | zero => rfl
    | succ i =>
      rw [show 2*(i+1)+1 = 2*i+1+2 by omega]
      exact ih i (Nat.lt_of_succ_lt_succ lt)

private theorem split_turn {α : Type} {xs : List α} {j : Nat} {x : α}
    (atIndex : xs[j]? = some x) (lt : j < cut) :
    xs.take cut = xs.take j ++ x :: (xs.take cut).drop (j+1) := by
  have split := List.take_append_drop (j+1) (xs.take cut)
  rw [List.take_add_one,List.getElem?_take,ite_eq_left lt,atIndex,List.take_take,
    Nat.min_eq_left (Nat.le_of_lt lt)] at split
  simpa only [List.append_assoc,Option.toList_some,List.singleton_append] using split.symm

/-- The source is given by the send position, independently of the bit.
    It may be an input, a repeated output, or different on another run. -/
theorem Realizes.materialized (ok : Realizes eval P z coins rs cut h)
    {j width : Nat} {x : Bits width} (lt : j < cut)
    (sent : ((rs)[j]?).map Turn.outgoing = some (frame (some (List.ofFn x)))) :
    Materialized (h.2.assigned.trace eval) x
      (replySource h.2.assigned.circuit ((rs.take j).flatMap Turn.outgoing).length) := by
  obtain ⟨r,atIndex,out⟩ := Option.map_eq_some_iff.mp sent
  have stream := ok.outputs
  rw [split_turn atIndex lt,List.flatMap_append,List.flatMap_cons,out] at stream
  intro i
  unfold replySource
  rw [← List.getElem?_map,List.map_ofFn,stream,List.getElem?_append_right (by omega),
    Nat.add_sub_cancel_left,frame,List.append_assoc]
  rw [List.cons_append,List.getElem?_cons_succ,data_bit _ _ _ (by simp),
    List.getElem?_ofFn,dite_eq_left i.isLt]

/-- The prover sees an increasing prefix as the interaction proceeds. -/
theorem events_prefix {rs ts : List Turn} (sub : rs <+: ts)
    (external : Nat → List Bool) (coins : Coins) :
    events rs external coins <+: events ts external coins := by
  obtain ⟨rest,rfl⟩ := sub
  have aux (i : Nat) : turnEvents external coins i rs <+: turnEvents external coins i (rs ++ rest) := by
    induction rs generalizing i with
    | nil => exact List.nil_prefix
    | cons r rs ih =>
      simp only [List.cons_append,turnEvents]
      split
      · obtain ⟨tail,eq⟩ := ih i
        exact ⟨tail,by rw [← eq,List.append_assoc]⟩
      · obtain ⟨tail,eq⟩ := ih (i+1)
        exact ⟨tail,by simp only [← eq,List.append_assoc]⟩
  obtain ⟨tail,eq⟩ := aux 0
  exact ⟨tail,by rw [events,events,← eq,List.append_assoc]⟩

/-- Replaying two decisions of the same protocol can only extend the
    earlier circuit. Its gates, values and sends survive unchanged. -/
theorem Realizes.grows {stop : Nat} {later : Σ k, History Op k}
    (l : Realizes eval P z coins rs cut h)
    (r : Realizes eval P z coins rs stop later) (order : cut ≤ stop) :
    h.2.Extends later.2 := by
  obtain ⟨⟨_,first,rfl⟩,_⟩ := l.path
  obtain ⟨⟨_,last,rfl⟩,_⟩ := r.path
  have earlier := List.take_prefix cut (rs.take stop)
  rw [List.take_take,Nat.min_eq_left order] at earlier
  obtain ⟨_,eq⟩ := events_prefix earlier z.external coins
  rw [← eq,resume,first] at last
  exact (((start_safe P z.initial).run first).1.run last).2.1

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : List Turn} {cut' : Nat} {later : Σ k, History Op k}
    {z' : Input n} {coins' : Coins}
    (l : Realizes eval P z coins rs cut h)
    (r : Realizes eval P z' coins' other cut' later)
    (initial : z.initial = z'.initial) (past : List Event)
    (left : past <+: events (rs.take cut) z.external coins)
    (right : past <+: events (other.take cut') z'.external coins') :
    ((rs.take cut).flatMap Turn.outgoing).take (sends past) =
    ((other.take cut').flatMap Turn.outgoing).take (sends past) := by
  obtain ⟨u,hu⟩ := left
  obtain ⟨v,hv⟩ := right
  obtain ⟨⟨_,a1,rfl⟩,b1⟩ := l.path
  obtain ⟨⟨_,a2,rfl⟩,b2⟩ := r.path
  rw [← hu] at a1
  rw [← hv,← initial] at a2
  obtain ⟨mid,h,_,_⟩ := causal_prefix (start_safe P z.initial) a1 a2
  dsimp only at b1 b2
  rw [← b1,← b2,Program.before h a1,Program.before h a2]

end Verity.Program

namespace Verity.Program

private theorem sent_at_least (rs : List Turn) (external : Nat → List Bool) (coins : Coins) :
    (rs.flatMap Turn.outgoing).length ≤ sends (events rs external coins) := by
  have add (xs ys) : sends (xs ++ ys) = sends xs + sends ys := by
    induction xs with
    | nil => simp [sends]
    | cons x xs ih => cases x <;> simp [sends,ih,Nat.add_right_comm]
  have many (k) : sends (List.replicate k .transmit) = k := by
    induction k <;> simp_all [List.replicate_succ,sends]
  have bound (i : Nat) : (rs.flatMap Turn.outgoing).length ≤ sends (turnEvents external coins i rs) := by
    induction rs generalizing i with
    | nil => exact Nat.le_refl _
    | cons r rs ih =>
      simp only [List.flatMap_cons,List.length_append,turnEvents,add]
      split
      · rename_i empty
        rw [List.isEmpty_iff.mp empty,List.length_nil,Nat.zero_add]
        exact Nat.le_trans (ih i) (Nat.le_add_left _ _)
      · simp only [add,many]
        have := ih (i+1)
        omega
  rw [events,add]
  exact Nat.le_trans (bound 0) (Nat.le_add_left _ _)

private theorem take_sent {rs : List Turn} (external : Nat → List Bool) (coins : Coins)
    {k stop : Nat} (le : k ≤ stop) :
    events (rs.take k) external coins <+: events (rs.take stop) external coins ∧
    ((rs.take k).flatMap Turn.outgoing) <+: ((rs.take stop).flatMap Turn.outgoing) := by
  have sub := List.take_prefix k (rs.take stop)
  rw [List.take_take,Nat.min_eq_left le] at sub
  refine ⟨events_prefix sub external coins,?_⟩
  obtain ⟨rest,eq⟩ := sub
  rw [← eq,List.flatMap_append]
  exact List.prefix_append _ _

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool} {P : Program Op n}
    {z z' : Input n} {coins coins' : Coins}
    {rs other : List Turn} {cut cut' : Nat} {h later : Σ k, History Op k}

/-- Compare successful fixed-width replies after the same local events.
    The event list includes the lengths of earlier replies, never their
    contents. No equality of subsequent inputs or circuits is required. -/
theorem Realizes.fixed (l : Realizes eval P z coins rs cut h)
    (r : Realizes eval P z' coins' other cut' later)
    (initial : z.initial = z'.initial)
    {j : Nat} {a b : Rounds.Message} (lt : j < cut) (lt' : j < cut')
    (left : ((rs)[j]?).map Turn.outgoing = some (frame (some a)))
    (right : ((other)[j]?).map Turn.outgoing = some (frame (some b)))
    (offset : ((rs.take j).flatMap Turn.outgoing).length =
      ((other.take j).flatMap Turn.outgoing).length)
    (width : a.length = b.length)
    (same : events (rs.take (j+1)) z.external coins =
      events (other.take (j+1)) z'.external coins') : a = b := by
  obtain ⟨_,li,lo⟩ := Option.map_eq_some_iff.mp left
  obtain ⟨_,ri,ro⟩ := Option.map_eq_some_iff.mp right
  obtain ⟨a₁,b₁⟩ := take_sent (rs := rs) z.external coins (k := j+1) lt
  obtain ⟨a₂,b₂⟩ := take_sent (rs := other) z'.external coins' (k := j+1) lt'
  have eq := l.before r initial _ a₁ (same.symm ▸ a₂)
  have le := sent_at_least (rs.take (j+1)) z.external coins
  rw [List.take_add_one,li] at b₁
  rw [List.take_add_one,ri] at b₂
  simp only [Option.toList_some,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
    List.append_nil,lo,ro] at b₁ b₂
  conv at le => lhs; rw [List.take_add_one,li]
  simp only [Option.toList_some,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
    List.append_nil,lo] at le
  have e := List.prefix_iff_eq_take.mp b₁
  have f := List.prefix_iff_eq_take.mp b₂
  have shorter := congrArg (List.take
    (((rs.take j).flatMap Turn.outgoing) ++ frame (some a)).length) eq
  rw [List.take_take,Nat.min_eq_left le,List.take_take,Nat.min_eq_left le,← e] at shorter
  have widths : (((rs.take j).flatMap Turn.outgoing) ++ frame (some a)).length =
      (((other.take j).flatMap Turn.outgoing) ++ frame (some b)).length := by
    simp only [List.length_append,offset,frame_length,width]
  rw [widths,← f] at shorter
  have g := List.append_inj_right shorter offset
  exact Option.some.inj (frame_unique (s := []) (t := []) (by rw [g])).1

end Verity.Program
