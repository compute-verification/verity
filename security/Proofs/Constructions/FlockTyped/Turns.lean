module

public import constructions.FlockTyped.Phase

/-! Challenge prefixes and reply indices for an arbitrary Core prover. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-- The moves' draws. -/
def drawCount (ts : List Move) : Nat := ts.countP Move.isDraw

/-- The moves' messages. -/
def sendCount (ts : List Move) : Nat := ts.countP fun t => !t.isDraw

theorem drawCount_append (a b : List Move) : drawCount (a ++ b) = drawCount a + drawCount b := List.countP_append ..

theorem sendCount_append (a b : List Move) : sendCount (a ++ b) = sendCount a + sendCount b := List.countP_append ..

theorem sendCount_send (ts : List Move) : sendCount (.send :: ts) = sendCount ts + 1 := by
  simp [sendCount, Move.isDraw]

theorem sendCount_draw (b : Nat) (ts : List Move) : sendCount (.draw b :: ts) = sendCount ts := by
  simp [sendCount, Move.isDraw]

theorem drawCount_send (ts : List Move) : drawCount (.send :: ts) = drawCount ts := by
  simp [drawCount, Move.isDraw]

theorem drawCount_draw (b : Nat) (ts : List Move) : drawCount (.draw b :: ts) = drawCount ts + 1 := by
  simp [drawCount, List.countP_cons, Move.isDraw]

/-- n rounds of a sumcheck: each the prover's message, then the verifier's coins. -/
def rounds (n bits : Nat) : List Move := (List.replicate n [Move.send, .draw bits]).flatten

theorem rounds_succ (n bits : Nat) : rounds (n + 1) bits = .send :: .draw bits :: rounds n bits := rfl

theorem sendCount_rounds (n bits : Nat) : sendCount (rounds n bits) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ, sendCount_send, sendCount_draw, ih]

theorem drawCount_rounds (n bits : Nat) : drawCount (rounds n bits) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [rounds_succ, drawCount_send, drawCount_draw, ih]

theorem drawsBeforeSend_append_ge : ∀ (a b : List Move) (j : Nat),
    drawsBeforeSend (a ++ b) (sendCount a + j) = drawCount a + drawsBeforeSend b j
  | [], _, _ => by simp [sendCount, drawCount]
  | .send :: a, b, j => by
    rw [sendCount_send, drawCount_send, show sendCount a + 1 + j = (sendCount a + j) + 1 by omega]
    exact drawsBeforeSend_append_ge a b j
  | .draw _ :: a, b, j => by
    rw [sendCount_draw, drawCount_draw]
    simp only [List.cons_append, drawsBeforeSend, drawsBeforeSend_append_ge a b j]
    omega

/-- A single callback on the reply index and prior challenges has exactly
the expressive power of a prover on all earlier challenge prefixes. -/
theorem recordTurns_turns (ts : List Move) (σ : Strategy) :
    ∃ f : Nat → List Message → Option Message, ∀ ds,
      recordTurns ts σ ds = recordTurns ts (Strategy.turns f) ds := by
  refine ⟨fun i seen =>
    σ (((List.range i).map fun k => seen.take (drawsBeforeSend ts k)) ++ [seen]),?_⟩
  intro ds
  apply List.ext_getElem (by simp [recordTurns])
  intro i h h'
  simp only [recordTurns,List.getElem_mapIdx]
  have lt : i < ts.length := by simp [recordTurns] at h; omega
  cases m : ts[i] <;> simp [Strategy.turns]

/-- Every position through the cut depends only on the challenges
through that cut. No assumption on the prover or challenge widths. -/
theorem recordTurns_prefix (ts : List Move) (σ : Strategy) (d d' : List Message) (n : Nat)
    (same : d.take (drawsIn ts n) = d'.take (drawsIn ts n)) :
    (recordTurns ts σ d).take n = (recordTurns ts σ d').take n := by
  apply List.ext_getElem (by simp [recordTurns])
  intro i h h'
  have hi : i < n ∧ i < ts.length := by simp [recordTurns] at h; omega
  have mono : drawsIn ts (i+1) ≤ drawsIn ts n :=
    (List.take_prefix_take_left hi.1).countP_le
  rw [drawsIn, List.take_succ_eq_append_getElem hi.2, List.countP_append] at mono
  simp only [recordTurns,List.getElem_take,List.getElem_mapIdx]
  cases m : ts[i] with
  | draw w =>
    have lt : drawsIn ts i < drawsIn ts n := by simpa [m, Move.isDraw,drawsIn,Nat.lt_iff_add_one_le] using mono
    rw [← List.getElem?_take_of_lt lt, same, List.getElem?_take_of_lt lt]
  | send =>
    have le : drawsIn ts i ≤ drawsIn ts n := by simpa [m, Move.isDraw,drawsIn] using mono
    have eq := congrArg (List.take (drawsIn ts i)) same
    rw [List.take_take,List.take_take,Nat.min_eq_left le] at eq
    rw [eq]

namespace Phase
variable {R C : Type}

theorem flatten_ofFn_single {X : Type _} {n : Nat} (f : Fin n → X) :
    (List.ofFn fun i => [f i]).flatten = List.ofFn f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.ofFn_succ, List.flatten_cons, ih, List.singleton_append]

theorem onto_eq (p : Phase R C) : ∀ ts, p.onto ts = p.turns ++ ts := by
  induction p with
  | send | draw => exact fun _ => rfl
  | append p q hp hq => intro ts; simp only [turns, onto]; rw [hp, hp (q.onto []), hq, List.append_assoc]; rfl
  | each | list => exact fun _ => by simp [turns, onto]
  | via _ _ _ _ _ _ _ h => exact h

theorem turns_append {R' C' : Type} (p : Phase R C) (q : Phase R' C') : (append p q).turns = p.turns ++ q.turns :=
  p.onto_eq _

end Phase

/-! ## The prover's messages among the moves -/

/-- **A prover's move carries its message after those before it**: where move u is the prover's, its message is the
    prover's message after the first u moves' among the split. -/
theorem split_sendsIn : ∀ (ts : List Move) (ms : List Message) (u : Nat), ms.length = ts.length →
    ts[u]? = some .send → (split ts ms).1[sendsIn ts u]? = ms[u]?
  | [], _, _, _, h => by simp at h
  | _ :: _, [], _, len, _ => by simp at len
  | .send :: _, _ :: _, 0, _, _ => by simp [split, sendsIn]
  | .draw _ :: _, _ :: _, 0, _, h => by simp at h
  | .send :: ts, _ :: ms, u + 1, len, h => by
    have ih := split_sendsIn ts ms u (by simpa using len) (by simpa using h)
    simpa [split, sendsIn, Move.isDraw] using ih
  | .draw _ :: ts, _ :: ms, u + 1, len, h => by
    have ih := split_sendsIn ts ms u (by simpa using len) (by simpa using h)
    simpa [split, sendsIn, Move.isDraw] using ih

theorem length_split : ∀ (ts : List Move) (ms : List Message), ms.length = ts.length →
    (split ts ms).1.length = sendsIn ts ts.length
  | [], _, _ => by simp [split, sendsIn]
  | _ :: _, [], len => by simp at len
  | .send :: ts, m :: ms, len => by
    have := length_split ts ms (by simpa using len)
    simp [split, sendsIn, Move.isDraw] at this ⊢; omega
  | .draw _ :: ts, m :: ms, len => by
    have := length_split ts ms (by simpa using len)
    simp [split, sendsIn, Move.isDraw] at this ⊢; omega

theorem length_recordTurns (ts : List Move) (σ : Strategy) (d : List Message) :
    (recordTurns ts σ d).length = ts.length := List.length_mapIdx

/-- The moves' messages: each send the next of ms, each draw the next of ds. -/
def weave : List Move → List Message → List Message → List Message
  | .send :: ts, m :: ms, ds => m :: weave ts ms ds
  | .draw _ :: ts, ms, d :: ds => d :: weave ts ms ds
  | _, _, _ => []

theorem weave_append : ∀ (a b : List Move) (ms ds : List Message), sendCount a ≤ ms.length → drawCount a ≤ ds.length →
    weave (a ++ b) ms ds = weave a ms ds ++ weave b (ms.drop (sendCount a)) (ds.drop (drawCount a))
  | [], _, _, _, _, _ => by simp [weave, sendCount, drawCount]
  | .send :: a, b, m :: ms, ds, hm, hd => by
    rw [sendCount_send] at hm ⊢
    rw [drawCount_send] at hd ⊢
    simp only [List.cons_append, weave, List.drop_succ_cons]
    rw [weave_append a b ms ds (by simp at hm; omega) hd]
  | .send :: a, _, [], _, hm, _ => by rw [sendCount_send] at hm; simp at hm
  | .draw _ :: a, b, ms, d :: ds, hm, hd => by
    rw [sendCount_draw] at hm ⊢
    rw [drawCount_draw] at hd ⊢
    simp only [List.cons_append, weave, List.drop_succ_cons]
    rw [weave_append a b ms ds hm (by simp at hd; omega)]
  | .draw _ :: a, _, _, [], _, hd => by rw [drawCount_draw] at hd; simp at hd

/-- What a prefix of the woven messages splits into. -/
theorem split_weave_prefix : ∀ (a b : List Move) (ms ds : List Message), sendCount a ≤ ms.length →
    drawCount a ≤ ds.length → split (a ++ b) (weave a ms ds) = (ms.take (sendCount a), ds.take (drawCount a))
  | [], b, _, _, _, _ => by cases b <;> simp [weave, split, sendCount, drawCount]
  | .send :: a, b, m :: ms, ds, hm, hd => by
    rw [sendCount_send] at hm ⊢; rw [drawCount_send] at hd ⊢
    simp only [List.cons_append, weave, split, split_weave_prefix a b ms ds (by simpa using hm) hd,
      List.take_succ_cons]
  | .send :: a, _, [], _, hm, _ => by rw [sendCount_send] at hm; simp at hm
  | .draw _ :: a, b, ms, d :: ds, hm, hd => by
    rw [sendCount_draw] at hm ⊢; rw [drawCount_draw] at hd ⊢
    simp only [List.cons_append, weave, split, split_weave_prefix a b ms ds hm (by simpa using hd),
      List.take_succ_cons]
  | .draw _ :: a, _, _, [], _, hd => by rw [drawCount_draw] at hd; simp at hd

theorem split_weave (ts : List Move) (ms ds : List Message) (hm : ms.length = sendCount ts)
    (hd : ds.length = drawCount ts) : split ts (weave ts ms ds) = (ms, ds) := by
  simpa only [List.append_nil, ← hm, ← hd, List.take_length] using split_weave_prefix ts [] ms ds (Nat.le_of_eq hm.symm) (Nat.le_of_eq hd.symm)

private theorem weave_map (ts : List Move) (ms ds : List Message) (slot : Nat → Move → Option Message)
    (hm : sendCount ts ≤ ms.length) (hd : drawCount ts ≤ ds.length)
    (send : ∀ a b, ts = a ++ .send :: b → slot a.length .send = ms[sendCount a]?)
    (draw : ∀ a b w, ts = a ++ .draw w :: b → slot a.length (.draw w) = ds[drawCount a]?) :
    ts.mapIdx slot = (weave ts ms ds).map some := by
  induction ts generalizing ms ds slot with
  | nil => rfl
  | cons t ts ih =>
    rw [List.mapIdx_cons]
    cases t with
    | send =>
      rw [sendCount_send] at hm
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        rw [weave, List.map_cons, List.cons.injEq]
        refine ⟨send [] ts rfl, ih ms ds _ (Nat.le_of_succ_le_succ hm) hd ?_ ?_⟩
        · intro a b h
          simpa only [List.length_cons,sendCount_send,List.getElem?_cons_succ] using
            send (.send :: a) b (by rw [h]; rfl)
        · intro a b w h
          exact draw (.send :: a) b w (by rw [h]; rfl)
    | draw w =>
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        rw [weave, List.map_cons, List.cons.injEq]
        refine ⟨draw [] ts w rfl, ih ms ds _ hm (Nat.le_of_succ_le_succ hd) ?_ ?_⟩
        · intro a b h
          exact send (.draw w :: a) b (by rw [h]; rfl)
        · intro a b v h
          simpa only [List.length_cons,drawCount_draw,List.getElem?_cons_succ] using
            draw (.draw w :: a) b v (by rw [h]; rfl)

/-- Each provided reply agrees with the prover on the challenges issued before it. -/
theorem recordTurns_weave (f : Nat → List Message → Option Message) (ts : List Move) (ms ds : List Message)
    (hm : sendCount ts ≤ ms.length) (hd : drawCount ts ≤ ds.length)
    (answer : ∀ a b, ts = a ++ .send :: b → f (sendCount a) (ds.take (drawCount a)) = ms[sendCount a]?)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) :
    recordTurns ts (Strategy.turns f) ds = (weave ts ms ds).map some := by
  refine weave_map ts ms ds _ hm hd ?_ ?_
  · intro a b h
    rw [← answer a b h,h]
    simp [Strategy.turns, sendsIn, drawsIn, sendCount, drawCount]
  · intro a b w h
    obtain ⟨x,hx,rfl⟩ := Option.map_eq_some_iff.mp (sized a b w h)
    rw [h]
    unfold drawCount at hx
    simp [drawsIn,drawCount,hx,Option.filter]

/-- The moves at their k-th message: those before it, and those after. -/
theorem exists_send : ∀ (ts : List Move) (k : Nat), k < sendCount ts →
    ∃ a b, ts = a ++ .send :: b ∧ sendCount a = k
  | [], _, h => by simp [sendCount] at h
  | .send :: ts, 0, _ => ⟨[], ts, rfl, rfl⟩
  | .send :: ts, k + 1, h => by
    rw [sendCount_send] at h
    obtain ⟨a, b, e, n⟩ := exists_send ts k (by omega)
    exact ⟨.send :: a, b, by rw [e]; rfl, by rw [sendCount_send, n]⟩
  | .draw bits :: ts, k, h => by
    rw [sendCount_draw] at h
    obtain ⟨a, b, e, n⟩ := exists_send ts k h
    exact ⟨.draw bits :: a, b, by rw [e]; rfl, by rw [sendCount_draw, n]⟩

theorem recordTurns_send (f : Nat → List Message → Option Message) (ds : List Message)
    (a b : List Move) :
    (recordTurns (a ++ .send :: b) (Strategy.turns f) ds)[a.length]? =
      some (f (sendCount a) (ds.take (drawCount a))) := by
  simp [recordTurns, Strategy.turns, sendsIn, drawsIn, sendCount, drawCount]

/-- A refusal alone rules out a complete record, regardless of how
many preceding frames were delivered. -/
theorem recordTurns_stop (f : Nat → List Message → Option Message) (ds : List Message) (a b : List Move)
    (refuse : f (sendCount a) (ds.take (drawCount a)) = none) :
    (recordTurns (a ++ .send :: b) (Strategy.turns f) ds).mapM id = none := by
  have miss := recordTurns_send f ds a b
  rw [refuse] at miss
  cases h : (recordTurns (a ++ .send :: b) (Strategy.turns f) ds).mapM id with
  | none => rfl
  | some xs =>
    rw [eq_map_some h, List.getElem?_map] at miss
    cases h' : xs[a.length]? <;> simp [h'] at miss

/-- Exactly the causal reply families on the support can be supplied by
one prover across that support. Replies may be missing. Choosing a
representative completion is an existence proof with no time bound. -/
theorem causal_iff {C : Type} (ts : List Move) (support : C → Prop) (ds ms : C → List Message)
    (bound : ∀ c, support c → (ms c).length ≤ sendCount ts) :
    Causal ts support ds ms ↔
      ∃ σ : Strategy, ∀ c, support c → ∀ a b, ts = a ++ .send :: b →
        (recordTurns ts σ (ds c))[a.length]? = some (ms c)[sendCount a]? := by
  classical
  have count (a b : List Move) (e : ts = a ++ .send :: b) :
      drawsBeforeSend ts (sendCount a) = drawCount a := by
    rw [e]
    simpa [drawsBeforeSend] using drawsBeforeSend_append_ge a (.send :: b) 0
  constructor
  · intro causal
    let compatible (k : Nat) (xs : List Message) (c : C) :=
      support c ∧ (ds c).take (drawsBeforeSend ts k) = xs
    let reply (k : Nat) (xs : List Message) :=
      if h : ∃ c, compatible k xs c then (ms h.choose)[k]? else none
    refine ⟨Strategy.turns reply,fun c hc a b e => ?_⟩
    have h : ∃ y, compatible (sendCount a) ((ds c).take (drawCount a)) y :=
      ⟨c,hc,by rw [count a b e]⟩
    rw [e,recordTurns_send]
    unfold reply
    rw [dite_eq_left h]
    exact congrArg some (causal h.choose c _ h.choose_spec.1 hc (by rw [h.choose_spec.2,count a b e]))
  · rintro ⟨σ,run⟩ c c' k hc hc' eq
    by_cases lt : k < sendCount ts
    · obtain ⟨a,b,e,rfl⟩ := exists_send ts k lt
      obtain ⟨f,h⟩ := recordTurns_turns ts σ
      have read (x : C) (hx : support x) := run x hx a b e
      rw [count a b e] at eq
      apply Option.some.inj
      rw [← read c hc,← read c' hc',h,h,e,recordTurns_send,recordTurns_send,eq]
    · rw [List.getElem?_eq_none (Nat.le_trans (bound c hc) (Nat.le_of_not_lt lt)),
        List.getElem?_eq_none (Nat.le_trans (bound c' hc') (Nat.le_of_not_lt lt))]

end Constructions.FlockTyped
