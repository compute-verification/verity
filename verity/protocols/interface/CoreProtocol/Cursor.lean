module

public import CoreProtocol.Subparties

/-!
Where a subparty's walk of a spec's order stands (`Cursor`), so that the process that hosts the subparty reads, at a
move, only the entries of the order it has not passed, in the run itself and in each run inside it stands in. It
passes a round it is no party to, a round whose message it holds and takes, and a run inside that has ended for it,
each of which its walk passes under every device; a message that comes later into a run it passed takes it back to the
order's start. The walk from it is the subparty's walk of the whole log (`Cursor.Tracks.walk`).
-/

@[expose] public section

namespace Core

namespace Log

theorem message_append {log : Log} {place : Nat} {e : Entry} (es : Log) (h : log.message place = some e) :
    (log ++ es).message place = some e := by
  unfold message at *
  rw [Array.find?_append, h]
  rfl

theorem without_append {log : Log} {place : Nat} {e : Entry} (es : Log) (h : log.message place = some e) :
    (log ++ es).without place = log.without place ++ es := by
  unfold without
  unfold message at h
  cases hi : log.findFinIdx? (fun e => e.run.isEmpty && e.place == place) with
  | none =>
    exfalso
    rw [Array.findFinIdx?_eq_none_iff] at hi
    have hm := Array.mem_of_find?_eq_some h
    have hp := Array.find?_some h
    simp at hi hp
    exact hi e hm hp.1 hp.2
  | some i =>
    rw [Array.findFinIdx?_append, hi]
    simp only [Option.map_some, Option.some_or, Fin.val_castLE]
    exact Array.eraseIdx_append_of_lt_size i.isLt es _

/-- No entry of `es` is in the run at `place`. -/
def apart (es : Log) (place : Nat) : Prop := ∀ e ∈ es, e.run.head? ≠ some place

theorem inside_append {log es : Log} {place : Nat} (h : apart es place) : (log ++ es).inside place = log.inside place := by
  unfold inside
  rw [Array.filterMap_append Array.size_append]
  refine (congrArg (_ ++ ·) ?_).trans Array.append_empty
  rw [Array.filterMap_eq_empty_iff]
  intro e he
  have := h e he
  split
  · rename_i first rest hr
    simp only [hr, List.head?_cons, ne_eq, Option.some.injEq] at this
    simp [this]
  · rfl

theorem inside_append_all (a b : Log) (place : Nat) : (a ++ b).inside place = a.inside place ++ b.inside place := by
  unfold inside
  rw [Array.filterMap_append Array.size_append]

theorem outside_append_all (a b : Log) (place : Nat) :
    (a ++ b).outside place = a.outside place ++ b.outside place := by
  unfold outside
  rw [Array.filter_append Array.size_append]

/-- An entry of the run at `place` is an entry of the log in that run. -/
theorem mem_inside {es : Log} {place : Nat} {e' : Entry} (h : e' ∈ es.inside place) :
    ∃ e ∈ es, e.run = place :: e'.run ∧ { e with run := e'.run } = e' := by
  unfold inside at h
  rw [Array.mem_filterMap] at h
  obtain ⟨e, he, hf⟩ := h
  refine ⟨e, he, ?_⟩
  split at hf
  · rename_i first rest hr
    split at hf
    · rename_i hp
      simp only [Option.some.injEq] at hf
      subst hf
      simp only [beq_iff_eq] at hp
      subst hp
      exact ⟨by simp [hr], rfl⟩
    · cases hf
  · cases hf

theorem outside_append {log es : Log} {place : Nat} (h : apart es place) :
    (log ++ es).outside place = log.outside place ++ es := by
  unfold outside
  rw [Array.filter_append Array.size_append]
  congr 1
  rw [Array.filter_eq_self]
  intro e he
  simpa using h e he

theorem inside_apart {es : Log} {place : Nat} (h : apart es place) : es.inside place = #[] := by
  have := inside_append (log := #[]) h
  rw [Array.empty_append] at this
  rw [this]
  simp [inside]

theorem outside_apart {es : Log} {place : Nat} (h : apart es place) : es.outside place = es := by
  have := outside_append (log := #[]) h
  rw [Array.empty_append] at this
  rw [this]
  simp [outside]

end Log

/-- **At a round whose message the log holds, the step reads no device.** -/
theorem Message.step_held {W : Type} (m : Message W) (p : Party) (d d' : Capabilities) (id : String) (parties : List Party)
    (given : p.Reads W) (log : Log) (held : Held) {e : Entry} (h : log.message held.size = some e) :
    m.step p d id parties given log held = m.step p d' id parties given log held := by
  unfold Message.step
  simp only [h]

/-- The step at a round whose message the log holds is the step on any longer log, the rest of the log after it. -/
theorem Message.step_append {W : Type} (m : Message W) (p : Party) (d : Capabilities) (id : String) (parties : List Party)
    (given : p.Reads W) (log es : Log) (held : Held) {e : Entry} (h : log.message held.size = some e) :
    m.step p d id parties given (log ++ es) held =
      match m.step p d id parties given log held with
      | .on read rest held => .on read (rest ++ es) held
      | .move move => .move move := by
  unfold Message.step
  simp only [Log.message_append es h, h, Log.without_append es h]
  repeat' split
  all_goals first | rfl | simp_all

/-- The move of a subparty's walk in the run at `held.size` of an order: its walk of the run's order where it reads
the run, and else the run's end. -/
def Order.innerMove {W W' : Type} (p : Party) (device : Capabilities) (parts : Subparties) (k : Nat) (inner : String)
    (input : W → Held → W') (inside : List Party) (order : Order W') (given : p.Reads W) (log : Log) (held : Held)
    (path : Path) (mode : Side) : Move :=
  match (if inside.contains p then parts.side k (path ++ [held.size]) mode else none) with
  | some mode =>
    order.subparty p device parts k inner inside (Party.Reads.map (input · held) p given) (log.inside held.size) #[]
      (path ++ [held.size]) mode none
  | none => .done none

theorem Order.subparty_run {W W' : Type} (p : Party) (device : Capabilities) (parts : Subparties) (k : Nat)
    (inner : String) (input : W → Held → W') (inside : List Party) (order : Order W') (next : Order W) (id : String)
    (parties : List Party) (given : p.Reads W) (log : Log) (held : Held) (path : Path) (mode : Side)
    (waits : Option Waits) :
    (Order.run inner input inside order next).subparty p device parts k id parties given log held path mode waits =
      match Order.innerMove p device parts k inner input inside order given log held path mode with
      | .done bit => next.subparty p device parts k id parties given (log.outside held.size) (held.push bit) path mode waits
      | .wait wake senders =>
        next.subparty p device parts k id parties given (log.outside held.size) (held.push none) path mode
          (some (Waits.and wake senders waits))
      | move => move.under held.size := by
  rw [Order.subparty]
  rfl

/-- **Where subparty `k`'s walk of an order stands**: at an entry of the order of a run (`order`), or inside the run
at an entry of the order, where its walk of that run stands (`run`). -/
inductive Cursor (p : Party) : Type 1 where
  /-- At `order`, the order it has yet to reach, of a run of the spec `id` among `parties`: what the party is given
  there, what the subparty holds of the run that the order has yet to reach (`log`) and of the entries before (`held`),
  and the places of the runs inside it that it has passed (`passed`). -/
  | order {W : Type} (order : Order W) (id : String) (parties : List Party) (given : p.Reads W) (log : Log)
      (held : Held) (path : Path) (mode : Side) (passed : List Nat)
  /-- Inside the run at `held.size`, where its walk of that run stands (`inner`): `next` is the order after the run, and
  `log` what the subparty holds of the run that the order has yet to reach but the run's own entries. -/
  | run {W : Type} (inner : Cursor p) (next : Order W) (id : String) (parties : List Party) (given : p.Reads W)
      (log : Log) (held : Held) (path : Path) (mode : Side) (passed : List Nat)

namespace Cursor

variable {p : Party} (parts : Subparties) (k : Nat)

/-- Where it stands in the outermost run: the place of the entry, the run's path and its spec's id. -/
def outermost : Cursor p → Nat × Path × String
  | .order _ id _ _ _ held path _ _ | .run _ _ id _ _ _ held path _ _ => (held.size, path, id)

/-- The move from where it stands. -/
def walk : Cursor p → Capabilities → Move
  | .order o id parties given log held path mode _, device =>
    o.subparty p device parts k id parties given log held path mode none
  | .run inner next id parties given log held path mode _, device =>
    match walk inner device with
    | .done bit => next.subparty p device parts k id parties given log (held.push bit) path mode none
    | .wait wake senders =>
      next.subparty p device parts k id parties given log (held.push none) path mode
        (some (Waits.and wake senders none))
    | move => move.under held.size

/-- The run's bit, where it stands at the run's last round and its walk ends the run there (`ended_walk`). -/
def ended : Cursor p → Option (Option Stamped)
  | .order (.last _) _ _ _ log held _ mode _ =>
    match mode with
    | .own =>
      if p != .verifier then if (log.find? (·.sender != p)).isSome then none else some none
      else (log.find? fun e => e.run.isEmpty && e.place == held.size && e.sender == p && e.receivers.isEmpty).map
        fun bit => some ⟨bit.bytes, bit.time⟩
    | .above => some none
    | .below =>
      if p != .verifier then some none
      else (log.find? fun e => e.run.isEmpty && e.place == held.size && e.sender == p).map
        fun bit => some ⟨bit.bytes, bit.time⟩
  | .order (.round _ _) _ _ _ _ _ _ _ _ | .order (.run _ _ _ _ _) _ _ _ _ _ _ _ _ | .run _ _ _ _ _ _ _ _ _ _ => none

/-- The order's entry it stands at, passed, where its walk passes the entry under every device: a round it is no
party to, a round whose message it holds and takes, a run inside, which it goes into where it reads the run and else
passes; and inside a run, the entry it stands at there, or the run's end where it ends the run (`ended`). -/
def pass : Cursor p → Option (Cursor p)
  | .order (.round m next) id parties given log held path mode passed =>
    if !m.holds p then some (.order (next none) id parties given log (held.push none) path mode passed)
    else match log.message held.size with
      | none => none
      | some e =>
        if mode == .own then
          match m.step p {} id parties given log held with
          | .on read log held => some (.order (next read) id parties given log held path mode passed)
          | .move _ => none
        else
          some (.order (next (if m.read parties then some e.bytes else none)) id parties given
            (log.without held.size) (held.push (some ⟨e.bytes, e.time⟩)) path mode passed)
  | .order (.run inner input inside o next) id parties given log held path mode passed =>
    match (if inside.contains p then parts.side k (path ++ [held.size]) mode else none) with
    | some side =>
      some (.run (.order o inner inside (Party.Reads.map (input · held) p given) (log.inside held.size) #[]
          (path ++ [held.size]) side [])
        next id parties given (log.outside held.size) held path mode passed)
    | none =>
      some (.order next id parties given (log.outside held.size) (held.push none) path mode (held.size :: passed))
  | .order (.last _) _ _ _ _ _ _ _ _ => none
  | .run inner next id parties given log held path mode passed =>
    match pass inner with
    | some inner => some (.run inner next id parties given log held path mode passed)
    | none =>
      match ended inner with
      | some bit => some (.order next id parties given log (held.push bit) path mode (held.size :: passed))
      | none => none

/-- Every entry it can pass, at most `fuel` of them. -/
def advance (c : Cursor p) : Nat → Cursor p
  | 0 => c
  | fuel + 1 =>
    match c.pass parts k with
    | some c => advance c fuel
    | none => c

/-- The cursor with the messages `es` held after its log, each where it stands in the run it is of. -/
def append : Cursor p → Log → Cursor p
  | .order o id parties given log held path mode passed, es =>
    .order o id parties given (log ++ es) held path mode passed
  | .run inner next id parties given log held path mode passed, es =>
    .run (append inner (Log.inside es held.size)) next id parties given (log ++ Log.outside es held.size) held path mode
      passed

/-- A message is in a run it has passed. -/
def stale : Cursor p → Entry → Bool
  | .order _ _ _ _ _ _ _ _ passed, e => e.run.head?.any passed.contains
  | .run inner _ _ _ _ _ held _ _ passed, e =>
    e.run.head?.any passed.contains ||
      match e.run with
      | place :: rest => place == held.size && stale inner { e with run := rest }
      | [] => false

/-- **The cursor tracks the walk of `start` over `log`**: with any messages held after, none in a run it has passed,
its move is that walk's under every device. -/
def Tracks (start : Log → Cursor p) (log : Log) (c : Cursor p) : Prop :=
  ∀ es : Log, (∀ e ∈ es, c.stale e = false) → ∀ device, (c.append es).walk parts k device =
    (start (log ++ es)).walk parts k device

theorem ended_walk {c : Cursor p} {bit : Option Stamped} (h : c.ended = some bit) (device : Capabilities) :
    c.walk parts k device = .done bit := by
  cases c with
  | order o id parties given log held path mode passed =>
    cases o with
    | last check =>
      simp only [walk, Order.subparty]
      cases mode with
      | own =>
        simp only [ended] at h
        unfold lastMove
        by_cases hp : (p != .verifier) = true
        · simp only [hp, ite_true] at h ⊢
          cases hf : log.find? (·.sender != p) <;> simp_all
        · simp only [hp, Bool.false_eq_true, ite_false] at h ⊢
          cases hf : log.find? (fun e => e.run.isEmpty && e.place == held.size && e.sender == p &&
            e.receivers.isEmpty) <;> rw [hf] at h <;> simp_all
      | above => simp_all [ended]
      | below =>
        simp only [ended] at h
        by_cases hp : (p != .verifier) = true
        · simp_all
        · simp only [hp, Bool.false_eq_true, ite_false] at h ⊢
          cases hf : log.find? (fun e => e.run.isEmpty && e.place == held.size && e.sender == p) <;> rw [hf] at h <;>
            simp_all
    | round => simp [ended] at h
    | run => simp [ended] at h
  | run => simp [ended] at h

theorem append_empty (c : Cursor p) : c.append #[] = c := by
  induction c with
  | order => simp [append]
  | @run W inner next id parties given log held path mode passed ih =>
    have hi : Log.inside #[] held.size = #[] := by simp [Log.inside]
    have ho : Log.outside #[] held.size = #[] := by simp [Log.outside]
    simp only [append, hi, ho, ih, Array.append_empty]

theorem append_append (c : Cursor p) (a b : Log) : (c.append a).append b = c.append (a ++ b) := by
  induction c generalizing a b with
  | order => simp [append, Array.append_assoc]
  | @run W inner next id parties given log held path mode passed ih =>
    simp only [append, ih, Log.inside_append_all, Log.outside_append_all, Array.append_assoc]

theorem stale_append (c : Cursor p) (es : Log) (e : Entry) : (c.append es).stale e = c.stale e := by
  induction c generalizing es e with
  | order => rfl
  | @run W inner next id parties given log held path mode passed ih =>
    simp only [append, stale, ih]

/-- What it holds after, in the run it stands inside, is in no run that cursor has passed. -/
theorem stale_inside {W : Type} {inner : Cursor p} {next : Order W} {id : String} {parties : List Party}
    {given : p.Reads W} {log : Log} {held : Held} {path : Path} {mode : Side} {passed : List Nat} {es : Log}
    (hs : ∀ e ∈ es, (Cursor.run inner next id parties given log held path mode passed).stale e = false) :
    ∀ e ∈ es.inside held.size, inner.stale e = false := by
  intro e' he'
  obtain ⟨e, he, hr, heq⟩ := Log.mem_inside he'
  have := hs e he
  simp only [stale, hr, List.head?_cons, Option.any_some, beq_self_eq_true, Bool.true_and,
    Bool.or_eq_false_iff] at this
  rw [← heq]
  exact this.2

/-- A cursor passes no run but those it passed before. -/
theorem pass_stale {c c' : Cursor p} (h : c.pass parts k = some c') {e : Entry} (he : c'.stale e = false) :
    c.stale e = false := by
  induction c generalizing c' e with
  | @order W o id parties given log held path mode passed =>
    cases o with
    | round m next =>
      simp only [pass] at h
      split at h
      · cases h; exact he
      · split at h
        · cases h
        · split at h
          · split at h
            · cases h; exact he
            · cases h
          · cases h; exact he
    | run inner input inside o next =>
      simp only [pass] at h
      split at h
      · cases h
        simp only [stale, Bool.or_eq_false_iff] at he
        exact he.1
      · cases h
        simp only [stale] at he ⊢
        cases hh : e.run.head? with
        | none => rfl
        | some q =>
          rw [hh] at he
          simp only [Option.any_some, List.contains_cons, Bool.or_eq_false_iff] at he
          simp only [Option.any_some]
          exact he.2
    | last check => simp [pass] at h
  | @run W inner next id parties given log held path mode passed ih =>
    simp only [pass] at h
    split at h
    · rename_i inner' hp
      cases h
      simp only [stale, Bool.or_eq_false_iff] at he ⊢
      refine ⟨he.1, ?_⟩
      have h2 := he.2
      cases hr : e.run with
      | nil => rfl
      | cons q rest =>
        rw [hr] at h2
        cases hq : (q == held.size)
        · simp only [hq, Bool.false_and]
        · simp only [hq, Bool.true_and] at h2 ⊢
          exact ih hp h2
    · split at h
      · cases h
        simp only [stale, Bool.or_eq_false_iff] at he ⊢
        cases hr : e.run with
        | nil => simp
        | cons q rest =>
          rw [hr] at he
          simp only [List.head?_cons, Option.any_some, List.contains_cons, Bool.or_eq_false_iff] at he
          simp only [he.1, Bool.false_and]
          simpa using he.2
      · cases h

/-- **A pass changes no move**, with any messages held after, none in a run the pass passed. -/
theorem pass_walk {c c' : Cursor p} (h : c.pass parts k = some c') (es : Log) (hs : ∀ e ∈ es, c'.stale e = false)
    (device : Capabilities) : (c'.append es).walk parts k device = (c.append es).walk parts k device := by
  induction c generalizing c' es device with
  | @order W o id parties given log held path mode passed =>
    cases o with
    | round m next =>
      simp only [pass] at h
      simp only [walk, append]
      conv => rhs; unfold Order.subparty
      split at h
      · rename_i hp
        cases h
        simp only [hp, ite_true]
        rfl
      · rename_i hp
        simp only [hp, Bool.false_eq_true, ite_false]
        split at h
        · cases h
        · rename_i e hm
          split at h
          · rename_i ho
            simp only [ho, ite_true]
            rw [Message.step_append m p device id parties given log es held hm,
              Message.step_held m p device {} id parties given log held hm]
            split at h
            · cases h; rfl
            · cases h
          · rename_i ho
            simp only [ho, Bool.false_eq_true, ite_false, Log.message_append es hm, Log.without_append es hm]
            cases h
            rfl
    | run inner input inside o next =>
      simp only [pass] at h
      simp only [append]
      split at h
      · rename_i side hside
        cases h
        simp only [walk, append]
        rw [Order.subparty_run]
        unfold Order.innerMove
        rw [hside]
        simp only [Log.inside_append_all, Log.outside_append_all]
      · rename_i hside
        cases h
        have apart : Log.apart es held.size := by
          intro e he hq
          have := hs e he
          simp [stale, hq] at this
        simp only [walk]
        rw [Order.subparty_run]
        unfold Order.innerMove
        rw [hside, Log.outside_append apart]
        rfl
    | last check => simp [pass] at h
  | @run W inner next id parties given log held path mode passed ih =>
    simp only [pass] at h
    split at h
    · rename_i inner' hp
      cases h
      simp only [append, walk]
      rw [ih hp (es.inside held.size) (stale_inside hs) device]
    · split at h
      · rename_i bit hb
        cases h
        have apart : Log.apart es held.size := by
          intro e he hq
          have := hs e he
          simp [stale, hq] at this
        simp only [append, walk]
        rw [Log.inside_apart apart, append_empty, ended_walk parts k hb device, Log.outside_apart apart]
      · cases h

theorem Tracks.walk {start : Log → Cursor p} {log : Log} {c : Cursor p} (h : Tracks parts k start log c)
    (device : Capabilities) : c.walk parts k device = (start log).walk parts k device := by
  have := h #[] (by simp) device
  rwa [append_empty, Array.append_empty] at this

/-- `start log` tracks its walk, where `start` holds what it is given after its log. -/
theorem Tracks.start {start : Log → Cursor p} (log : Log) (hs : ∀ log es, (start log).append es = start (log ++ es)) :
    Tracks parts k start log (start log) := by
  intro es _ device
  rw [hs]

theorem Tracks.pass {start : Log → Cursor p} {log : Log} {c c' : Cursor p} (h : Tracks parts k start log c)
    (hp : c.pass parts k = some c') : Tracks parts k start log c' := by
  intro es hs device
  rw [pass_walk parts k hp es hs device]
  exact h es (fun e he => pass_stale parts k hp (hs e he)) device

theorem Tracks.advance {start : Log → Cursor p} {log : Log} {c : Cursor p} (h : Tracks parts k start log c)
    (fuel : Nat) : Tracks parts k start log (c.advance parts k fuel) := by
  induction fuel generalizing c with
  | zero => exact h
  | succ fuel ih =>
    simp only [Cursor.advance]
    split
    · rename_i c' hp
      exact ih (h.pass parts k hp)
    · exact h

/-- Holding a message after the log, in no run it has passed. -/
theorem Tracks.hold {start : Log → Cursor p} {log : Log} {c : Cursor p} (h : Tracks parts k start log c) (e : Entry)
    (he : c.stale e = false) : Tracks parts k start (log.push e) (c.append #[e]) := by
  intro es hs device
  have := h (#[e] ++ es) (by
    intro x hx
    rcases Array.mem_append.mp hx with hx | hx
    · simp at hx; subst hx; exact he
    · rw [← stale_append c #[e] x]; exact hs x hx) device
  rw [append_append, this, Array.push_eq_append, Array.append_assoc]

/-- Where subparty `k` of party `p` stands in a run of `S` before it passes anything, holding `log`. -/
def start (S : Spec) (pp : S.Params) (x : S.Statement) (given : p.Reads S.Input) (k : Nat) (log : Log) : Cursor p :=
  .order (S.order pp x) S.id S.parties given log #[] [] (if k == 0 then .own else .above) []

theorem start_tracks (S : Spec) (pp : S.Params) (x : S.Statement) (given : p.Reads S.Input) (log : Log) :
    Tracks parts k (start S pp x given k) log (start S pp x given k log) :=
  Tracks.start parts k log fun _ _ => rfl

/-- **The cursor's move is the subparty's**: a cursor that tracks the walk of `S`'s order over `log` from its start
moves as subparty `k`'s algorithm on the whole of `log` (`Core.subparty`, which is `build`'s where the party has no
other subparty, `subparty_build`), under every device. -/
theorem Tracks.subparty {S : Spec} {pp : S.Params} {x : S.Statement} {given : p.Reads S.Input} {log : Log}
    {c : Cursor p} (h : Tracks parts k (Cursor.start S pp x given k) log c) (device : Capabilities) :
    c.walk parts k device = Core.subparty S pp p x given parts k log device :=
  h.walk parts k device

end Cursor

end Core
