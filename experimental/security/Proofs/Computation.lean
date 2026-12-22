import security.Properties.Computation
import security.Proofs.Unroll
import security.Definitions.Correspondence

namespace Verity.Program
open Rounds (Party Inputs)
variable {I : Inputs}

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
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (a : Rounds.Protocol I) (p : Party) (cut : Nat) (m later : Rounds.History)
    (bound : cut ≤ m.size) :
    replay eval P initial fresh a p (m ++ later) (some cut) =
      replay eval P initial fresh a p m (some cut) := by
  have same : (turns a p (m ++ later)).take cut = (turns a p m).take cut := by
    simp only [turns, ← List.map_take]
    apply List.map_congr_left
    intro i hi
    have lt : i < m.size := by simp at hi; omega
    have eq : delivery a p (m ++ later) i = delivery a p m i := by
      funext j
      simp only [delivery,Array.toList_append,List.take_append_of_le_length
        (show i ≤ m.toList.length by simp;omega)]
    simp only [eq,Array.getElem?_append_left lt]
  have big : cut ≤ (m ++ later).size := by simp; omega
  simp only [replay,Option.getD,big,bound,decide_true,same]

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Party} {input : Nat → Rounds.Provider I Id}
    {m : Rounds.History} {cut : Nat}
    {h : Σ k, History Op k}

theorem Realizes.path (ok : Realizes eval P initial fresh a p input m cut h) :
    (∃ q : State eval, run (start eval P initial) (events ((turns a p m).take cut) fresh) = some q ∧
      (⟨_,q.history⟩ : Σ k, History Op k) = h) ∧
    h.2.sent = ((turns a p m).take cut).flatMap Turn.outgoing := by
  have played := ok.1
  dsimp only [replay,Option.getD,Option.isNone] at played
  split at played <;> try contradiction
  simp only [Option.filter] at played
  split at played
  · split at played
    · rename_i actual good
      cases Option.some.inj played
      exact ⟨execute_path eval P initial _ actual,eq_of_beq good⟩
    · contradiction
  · contradiction

theorem Realizes.outputs (ok : Realizes eval P initial fresh a p input m cut h) :
    List.ofFn (h.2.circuit.evaluate eval h.2.inputs ∘ h.2.circuit.output) =
      ((turns a p m).take cut).flatMap Turn.outgoing := by
  obtain ⟨⟨q,_,rfl⟩,same⟩ := ok.path
  exact (execution q).trans same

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
theorem Realizes.materialized (ok : Realizes eval P initial fresh a p input m cut h)
    {j width : Nat} {x : Bits width} (lt : j < cut)
    (sent : ((turns a p m)[j]?).map Turn.outgoing = some (frame (some (List.ofFn x)))) :
    Materialized (h.2.circuit.evaluate eval h.2.inputs) x
      (replySource h.2.circuit (((turns a p m).take j).flatMap Turn.outgoing).length) := by
  obtain ⟨r,atIndex,out⟩ := Option.map_eq_some_iff.mp sent
  have stream := ok.outputs
  rw [split_turn atIndex lt,List.flatMap_append,List.flatMap_cons,out] at stream
  intro i
  unfold replySource
  rw [← List.getElem?_map,List.map_ofFn,stream,List.getElem?_append_right (by omega),
    Nat.add_sub_cancel_left,frame,List.append_assoc]
  rw [List.cons_append,List.getElem?_cons_succ,data_bit _ _ _ (by simp),
    List.getElem?_ofFn,dite_eq_left i.isLt]

/-- Replaying two decisions of the same protocol can only extend the
    earlier circuit. Its gates, values and sends survive unchanged. -/
theorem Realizes.grows {stop : Nat} {later : Σ k, History Op k}
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh a p input m stop later) (order : cut ≤ stop) :
    h.2.Extends later.2 := by
  obtain ⟨⟨_,first,rfl⟩,_⟩ := l.path
  obtain ⟨⟨_,last,rfl⟩,_⟩ := r.path
  have earlier := List.take_prefix cut ((turns a p m).take stop)
  rw [List.take_take,Nat.min_eq_left order] at earlier
  obtain ⟨rest,hrest⟩ := earlier
  rw [← hrest, events, List.zipIdx_append, List.flatMap_append, resume] at last
  unfold events at first
  rw [first] at last
  exact preserves last

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : Rounds.History} {cut' : Nat} {later : Σ k, History Op k}
    {input' : Nat → Rounds.Provider I Id} {fresh' : Nat → List Fresh}
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh' a p input' other cut' later)
    (past : List Event)
    (left : past <+: events ((turns a p m).take cut) fresh)
    (right : past <+: events ((turns a p other).take cut') fresh') :
    (((turns a p m).take cut).flatMap Turn.outgoing).take (sends past) =
    (((turns a p other).take cut').flatMap Turn.outgoing).take (sends past) := by
  obtain ⟨u,hu⟩ := left
  obtain ⟨v,hv⟩ := right
  obtain ⟨⟨_,a1,rfl⟩,b1⟩ := l.path
  obtain ⟨⟨_,a2,rfl⟩,b2⟩ := r.path
  rw [← hu] at a1
  rw [← hv] at a2
  obtain ⟨mid,h,_,_⟩ := causal_prefix a1 a2
  dsimp only at b1 b2
  rw [← b1,← b2,Program.before h a1,Program.before h a2]

end Verity.Program

namespace Verity.Program

private theorem sent_at_least (rs : List Turn) (fresh : Nat → List Fresh) :
    (rs.flatMap Turn.outgoing).length ≤ sends (events rs fresh) := by
  have add (xs ys) : sends (xs ++ ys) = sends xs + sends ys := by
    induction xs with
    | nil => simp [sends]
    | cons x xs ih => cases x <;> simp [sends,ih,Nat.add_right_comm]
  have many (k) : sends (List.replicate k .transmit) = k := by
    induction k <;> simp_all [List.replicate_succ,sends]
  rw [← List.zipIdx_map_fst 0 rs,List.flatMap_map,List.zipIdx_map_fst,events]
  generalize rs.zipIdx = xs
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x xs ih =>
    simp only [List.flatMap_cons,List.length_append,add]
    split
    · rename_i empty
      rw [List.isEmpty_iff.mp empty]
      exact Nat.add_le_add (Nat.le_refl _) ih
    · rw [add,add,many]
      exact Nat.add_le_add (Nat.le_add_left _ _) ih

private theorem take_sent {rs : List Turn} (fresh : Nat → List Fresh) {k stop : Nat}
    (le : k ≤ stop) :
    events (rs.take k) fresh <+: events (rs.take stop) fresh ∧
    ((rs.take k).flatMap Turn.outgoing) <+: ((rs.take stop).flatMap Turn.outgoing) := by
  have sub := List.take_prefix k (rs.take stop)
  rw [List.take_take,Nat.min_eq_left le] at sub
  obtain ⟨rest,eq⟩ := sub
  rw [← eq,events,events,List.zipIdx_append,List.flatMap_append,List.flatMap_append]
  exact ⟨⟨_,rfl⟩,⟨_,rfl⟩⟩

variable {I : Rounds.Inputs} {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool} {P : Program Op n}
    {initial : Fin n → Initial × Bool} {fresh fresh' : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Rounds.Party} {input input' : Nat → Rounds.Provider I Id}
    {m other : Rounds.History} {cut cut' : Nat} {h later : Σ k, History Op k}

/-- Compare successful fixed-width replies after the same local events.
    The event list includes the lengths of earlier replies, never their
    contents. No equality of subsequent inputs or circuits is required. -/
theorem Realizes.fixed (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh' a p input' other cut' later)
    {j : Nat} {x y : Rounds.Message} (lt : j < cut) (lt' : j < cut')
    (left : ((turns a p m)[j]?).map Turn.outgoing = some (frame (some x)))
    (right : ((turns a p other)[j]?).map Turn.outgoing = some (frame (some y)))
    (offset : (((turns a p m).take j).flatMap Turn.outgoing).length =
      (((turns a p other).take j).flatMap Turn.outgoing).length)
    (width : x.length = y.length)
    (same : events ((turns a p m).take (j+1)) fresh =
      events ((turns a p other).take (j+1)) fresh') : x = y := by
  obtain ⟨_,li,lo⟩ := Option.map_eq_some_iff.mp left
  obtain ⟨_,ri,ro⟩ := Option.map_eq_some_iff.mp right
  obtain ⟨a₁,b₁⟩ := take_sent (rs := turns a p m) fresh (k := j+1) lt
  obtain ⟨a₂,b₂⟩ := take_sent (rs := turns a p other) fresh' (k := j+1) lt'
  have eq := l.before r _ a₁ (same.symm ▸ a₂)
  have le := sent_at_least ((turns a p m).take (j+1)) fresh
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
    ((((turns a p m).take j).flatMap Turn.outgoing) ++ frame (some x)).length) eq
  rw [List.take_take,Nat.min_eq_left le,List.take_take,Nat.min_eq_left le,← e] at shorter
  have widths : ((((turns a p m).take j).flatMap Turn.outgoing) ++ frame (some x)).length =
      ((((turns a p other).take j).flatMap Turn.outgoing) ++ frame (some y)).length := by
    simp only [List.length_append,offset,frame_length,width]
  rw [widths,← f] at shorter
  have g := List.append_inj_right shorter offset
  exact Option.some.inj (frame_unique (s := []) (t := []) (by rw [g])).1

end Verity.Program
