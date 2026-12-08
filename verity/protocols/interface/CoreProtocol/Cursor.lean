module

public import CoreProtocol.Subparties

/-!
Where a subparty's walk of a spec's order stands (`Cursor`), so that the process that hosts the subparty reads, at a
move, only the entries of the order it has not passed. It passes a round it is no party to, a round whose message it
holds and takes, and a run inside that has ended for it, each of which its walk passes under every device; a message
that comes later into a run it passed takes it back to the order's start. The walk from it is the subparty's walk
of the whole log (`Cursor.Tracks.walk`).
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

theorem outside_append {log es : Log} {place : Nat} (h : apart es place) :
    (log ++ es).outside place = log.outside place ++ es := by
  unfold outside
  rw [Array.filter_append Array.size_append]
  congr 1
  rw [Array.filter_eq_self]
  intro e he
  simpa using h e he

end Log

/-- **At a round whose message the log holds, the step reads no device.** -/
theorem Message.step_held {W : Type} (m : Message W) (p : Party) (d d' : Device) (id : String) (parties : List Party)
    (given : p.Reads W) (log : Log) (held : Held) {e : Entry} (h : log.message held.size = some e) :
    m.step p d id parties given log held = m.step p d' id parties given log held := by
  unfold Message.step
  simp only [h]

/-- The step at a round whose message the log holds is the step on any longer log, the rest of the log after it. -/
theorem Message.step_append {W : Type} (m : Message W) (p : Party) (d : Device) (id : String) (parties : List Party)
    (given : p.Reads W) (log es : Log) (held : Held) {e : Entry} (h : log.message held.size = some e) :
    m.step p d id parties given (log ++ es) held =
      match m.step p d id parties given log held with
      | .on read rest held => .on read (rest ++ es) held
      | .move move => .move move := by
  unfold Message.step
  simp only [Log.message_append es h, h, Log.without_append es h]
  repeat' split
  all_goals first | rfl | simp_all

/-- A step's move is never the run's end. -/
theorem Message.step_not_done {W : Type} (m : Message W) (p : Party) (d : Device) (id : String) (parties : List Party)
    (given : p.Reads W) (log : Log) (held : Held) (bit : Option Stamped) :
    m.step p d id parties given log held ≠ .move (.done bit) := by
  unfold Message.step
  cases log.message held.size <;> simp only [ne_eq] <;> (repeat' split) <;> simp

theorem Message.step_on {W : Type} (m : Message W) (p : Party) (d d' : Device) (id : String) (parties : List Party)
    (given : p.Reads W) (log : Log) (held : Held) {read : Option ByteArray} {rest : Log} {held' : Held}
    (h : m.step p d id parties given log held = .on read rest held') :
    m.step p d' id parties given log held = .on read rest held' := by
  cases hm : log.message held.size with
  | some e => rw [← Message.step_held m p d d' id parties given log held hm]; exact h
  | none =>
    exfalso
    revert h
    unfold Message.step
    simp only [hm]
    (repeat' split) <;> simp

theorem Move.under_done {place : Nat} {move : Move} {bit : Option Stamped} (h : move.under place = .done bit) :
    move = .done bit := by
  cases move <;> simp_all [Move.under]

/-- The move of a subparty's walk in the run at `held.size` of an order: its walk of the run's order where it reads
the run, and else the run's end. -/
def Order.innerMove {W W' : Type} (p : Party) (device : Device) (parts : Subparties) (k : Nat) (inner : String)
    (input : W → Held → W') (inside : List Party) (order : Order W') (given : p.Reads W) (log : Log) (held : Held)
    (path : Path) (mode : Side) : Move :=
  match (if inside.contains p then parts.side k (path ++ [held.size]) mode else none) with
  | some mode =>
    order.subparty p device parts k inner inside (Party.Reads.map (input · held) p given) (log.inside held.size) #[]
      (path ++ [held.size]) mode none
  | none => .done none

theorem Order.subparty_run {W W' : Type} (p : Party) (device : Device) (parts : Subparties) (k : Nat)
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

/-- While the walk waits in a run before, it never ends the run. -/
theorem Order.subparty_waits_not_done {W : Type} (p : Party) (device : Device) (parts : Subparties) (k : Nat)
    (order : Order W) : ∀ (id : String) (parties : List Party) (given : p.Reads W) (log : Log) (held : Held)
      (path : Path) (mode : Side) (w : Waits) (bit : Option Stamped),
      order.subparty p device parts k id parties given log held path mode (some w) ≠ .done bit := by
  induction order with
  | round m next ih =>
    intro id parties given log held path mode w bit
    unfold Order.subparty
    split
    · exact ih _ _ _ _ _ _ _ _ _ _
    · simp
  | run inner input inside order next _ ihNext =>
    intro id parties given log held path mode w bit
    rw [Order.subparty_run]
    cases Order.innerMove p device parts k inner input inside order given log held path mode <;>
      first | exact ihNext _ _ _ _ _ _ _ _ _ | (intro h; cases h)
  | last check =>
    intro id parties given log held path mode w bit
    unfold Order.subparty
    simp

theorem lastMove_done (p : Party) (d d' : Device) (id : String) (check : View Unit → Flock.V Unit) (log : Log)
    (held : Held) (bit : Option Stamped) (h : lastMove p d id check log held = .done bit) :
    lastMove p d' id check log held = .done bit := by
  unfold lastMove at h ⊢
  by_cases hp : (p != .verifier) = true
  · simp only [hp, ite_true] at h ⊢
    exact h
  · simp only [hp, Bool.false_eq_true, ite_false] at h ⊢
    cases hf : log.find? (fun e => e.run.isEmpty && e.place == held.size && e.sender == p && e.receivers.isEmpty) with
    | some b => rw [hf] at h; exact h
    | none => rw [hf] at h; simp at h

/-- **Where a walk ends a run, it ends it under every device**: the run's end reads no device. -/
theorem Order.subparty_done {W : Type} (p : Party) (d d' : Device) (parts : Subparties) (k : Nat)
    (order : Order W) : ∀ (id : String) (parties : List Party) (given : p.Reads W) (log : Log) (held : Held)
      (path : Path) (mode : Side) (bit : Option Stamped),
      order.subparty p d parts k id parties given log held path mode none = .done bit →
      order.subparty p d' parts k id parties given log held path mode none = .done bit := by
  induction order with
  | round m next ih =>
    intro id parties given log held path mode bit h
    unfold Order.subparty at h ⊢
    by_cases hp : m.holds p
    · simp only [hp, Bool.not_true, Bool.false_eq_true, ite_false] at h ⊢
      by_cases ho : mode = .own
      · simp only [ho, beq_self_eq_true, ite_true] at h ⊢
        cases hs : m.step p d id parties given log held with
        | move move =>
          rw [hs] at h
          subst h
          exact absurd hs (Message.step_not_done m p d id parties given log held bit)
        | on read rest held' =>
          rw [hs] at h
          rw [Message.step_on m p d d' id parties given log held hs]
          exact ih _ _ _ _ _ _ _ _ _ h
      · have : (mode == .own) = false := by simpa using ho
        simp only [this, Bool.false_eq_true, ite_false] at h ⊢
        cases hm : log.message held.size with
        | none => rw [hm] at h; simp at h
        | some e => simp only [hm] at h ⊢; exact ih _ _ _ _ _ _ _ _ _ h
    · simp only [hp, Bool.not_false, ite_true] at h ⊢
      exact ih _ _ _ _ _ _ _ _ _ h
  | run inner input inside order next ihOrder ihNext =>
    intro id parties given log held path mode bit h
    rw [Order.subparty_run] at h ⊢
    have same : ∀ b, Order.innerMove p d parts k inner input inside order given log held path mode = .done b →
        Order.innerMove p d' parts k inner input inside order given log held path mode = .done b := by
      intro b hb
      unfold Order.innerMove at hb ⊢
      split at hb
      · exact ihOrder _ _ _ _ _ _ _ _ hb
      · exact hb
    cases hr : Order.innerMove p d parts k inner input inside order given log held path mode
    case done b =>
      rw [hr] at h
      rw [same b hr]
      exact ihNext _ _ _ _ _ _ _ _ h
    case wait wake senders =>
      rw [hr] at h
      exact absurd h (Order.subparty_waits_not_done p d parts k next _ _ _ _ _ _ _ _ _)
    all_goals (rw [hr] at h; cases h)
  | last check =>
    intro id parties given log held path mode bit h
    unfold Order.subparty at h ⊢
    simp only at h ⊢
    split at h
    · exact lastMove_done p d d' id check log held bit h
    · exact h
    · exact h

/-- **Where subparty `k`'s walk of an order stands**: the order it has yet to reach, of a run of the spec `id` among
`parties`, what the party is given there, what the subparty holds of the run that the order has yet to reach (`log`)
and of the entries before (`held`), and the places of the runs inside it that it has passed (`passed`). -/
structure Cursor (p : Party) : Type 1 where
  W : Type
  order : Order W
  id : String
  parties : List Party
  given : p.Reads W
  log : Log
  held : Held
  path : Path
  mode : Side
  passed : List Nat := []

namespace Cursor

variable {p : Party} (parts : Subparties) (k : Nat)

/-- The move from where it stands. -/
def walk (c : Cursor p) (device : Device) : Move :=
  c.order.subparty p device parts k c.id c.parties c.given c.log c.held c.path c.mode none

/-- The order's entry it stands at, passed, where its walk passes the entry under every device: a round it is no
party to, a round whose message it holds and takes, or a run inside that has ended for it. -/
def pass (c : Cursor p) : Option (Cursor p) :=
  match c with
  | ⟨W, .round m next, id, parties, given, log, held, path, mode, passed⟩ =>
    if !m.holds p then some ⟨W, next none, id, parties, given, log, held.push none, path, mode, passed⟩
    else match log.message held.size with
      | none => none
      | some e =>
        if mode == .own then
          match m.step p {} id parties given log held with
          | .on read log held => some ⟨W, next read, id, parties, given, log, held, path, mode, passed⟩
          | .move _ => none
        else
          some ⟨W, next (if m.read parties then some e.bytes else none), id, parties, given,
            log.without held.size, held.push (some ⟨e.bytes, e.time⟩), path, mode, passed⟩
  | ⟨W, .run inner input inside order next, id, parties, given, log, held, path, mode, passed⟩ =>
    match Order.innerMove p {} parts k inner input inside order given log held path mode with
    | .done bit =>
      some ⟨W, next, id, parties, given, log.outside held.size, held.push bit, path, mode, held.size :: passed⟩
    | _ => none
  | ⟨_, .last _, _, _, _, _, _, _, _, _⟩ => none

/-- Every entry it can pass, at most `fuel` of them. -/
def advance (c : Cursor p) : Nat → Cursor p
  | 0 => c
  | fuel + 1 =>
    match c.pass parts k with
    | some c => advance c fuel
    | none => c

/-- The cursor with the messages `es` held after its log. -/
def append (c : Cursor p) (es : Log) : Cursor p := { c with log := c.log ++ es }

/-- A message is in a run it has passed. -/
def stale (c : Cursor p) (e : Entry) : Bool := e.run.head?.any c.passed.contains

/-- **The cursor tracks the walk of `start` over `log`**: with any messages held after, none in a run it has passed,
its move is that walk's under every device. -/
def Tracks (start : Log → Cursor p) (log : Log) (c : Cursor p) : Prop :=
  ∀ es : Log, (∀ e ∈ es, c.stale e = false) → ∀ device, (c.append es).walk parts k device =
    (start (log ++ es)).walk parts k device

/-- A cursor passes no run but those it passed before. -/
theorem pass_passed {c c' : Cursor p} (h : c.pass parts k = some c') :
    ∀ q, q ∈ c.passed → q ∈ c'.passed := by
  intro q hq
  match c, h with
  | ⟨W, .round m next, id, parties, given, log, held, path, mode, passed⟩, h =>
    simp only [pass] at h
    split at h
    · cases h; exact hq
    · split at h
      · cases h
      · split at h
        · split at h
          · cases h; exact hq
          · cases h
        · cases h; exact hq
  | ⟨W, .run inner input inside order next, id, parties, given, log, held, path, mode, passed⟩, h =>
    simp only [pass] at h
    split at h
    · cases h; exact List.mem_cons_of_mem _ hq
    · cases h

/-- **A pass changes no move**, with any messages held after, none in a run the pass passed. -/
theorem pass_walk {c c' : Cursor p} (h : c.pass parts k = some c') (es : Log) (hs : ∀ e ∈ es, c'.stale e = false)
    (device : Device) : (c'.append es).walk parts k device = (c.append es).walk parts k device := by
  match c, h with
  | ⟨W, .round m next, id, parties, given, log, held, path, mode, passed⟩, h =>
    simp only [pass] at h
    simp only [walk, append]
    conv => rhs; unfold Order.subparty
    split at h
    · rename_i hp
      cases h
      simp only [hp, ite_true]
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
  | ⟨W, .run inner input inside order next, id, parties, given, log, held, path, mode, passed⟩, h =>
    simp only [pass] at h
    simp only [walk, append]
    have apart : Log.apart es held.size := by
      intro e he hq
      have := hs e he
      cases h' : Order.innerMove p {} parts k inner input inside order given log held path mode <;> rw [h'] at h <;>
        cases h
      simp [stale, hq] at this
    rw [Order.subparty_run]
    have hin : ∀ d, Order.innerMove p d parts k inner input inside order given (log ++ es) held path mode =
        Order.innerMove p d parts k inner input inside order given log held path mode := by
      intro d
      unfold Order.innerMove
      rw [Log.inside_append apart]
    rw [hin, Log.outside_append apart]
    split at h
    · rename_i bit hb
      cases h
      have : Order.innerMove p device parts k inner input inside order given log held path mode = .done bit := by
        unfold Order.innerMove at hb ⊢
        split at hb
        · exact Order.subparty_done p {} device parts k _ _ _ _ _ _ _ _ _ hb
        · exact hb
      rw [this]
    · cases h

theorem Tracks.walk {start : Log → Cursor p} {log : Log} {c : Cursor p} (h : Tracks parts k start log c)
    (device : Device) : c.walk parts k device = (start log).walk parts k device := by
  have := h #[] (by simp) device
  simpa [append] using this

/-- `start log` tracks its walk, where `start` holds what it is given after its log. -/
theorem Tracks.start {start : Log → Cursor p} (log : Log) (hs : ∀ log es, (start log).append es = start (log ++ es)) :
    Tracks parts k start log (start log) := by
  intro es _ device
  rw [hs]

theorem Tracks.pass {start : Log → Cursor p} {log : Log} {c c' : Cursor p} (h : Tracks parts k start log c)
    (hp : c.pass parts k = some c') : Tracks parts k start log c' := by
  intro es hs device
  rw [pass_walk parts k hp es hs device]
  apply h es _ device
  intro e he
  have := hs e he
  simp only [stale, Option.any_eq_false_iff_get] at this ⊢
  intro hsome
  have h1 := this hsome
  rw [Bool.eq_false_iff] at h1 ⊢
  intro hc
  apply h1
  simpa using pass_passed parts k hp _ (by simpa using hc)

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
    · exact hs x hx) device
  simp only [append, Array.append_assoc] at this ⊢
  rw [this, Array.push_eq_append, Array.append_assoc]

/-- Where subparty `k` of party `p` stands in a run of `S` before it passes anything, holding `log`. -/
def start (S : Spec) (pp : S.Params) (x : S.Statement) (given : p.Reads S.Input) (k : Nat) (log : Log) : Cursor p :=
  { W := S.Input, order := S.order pp x, id := S.id, parties := S.parties, given, log, held := #[], path := [],
    mode := if k == 0 then .own else .above }

theorem start_tracks (S : Spec) (pp : S.Params) (x : S.Statement) (given : p.Reads S.Input) (log : Log) :
    Tracks parts k (start S pp x given k) log (start S pp x given k log) :=
  Tracks.start parts k log fun _ _ => rfl

/-- **The cursor's move is the subparty's**: a cursor that tracks the walk of `S`'s order over `log` from its start
moves as subparty `k`'s algorithm on the whole of `log` (`Core.subparty`, which is `build`'s where the party has no
other subparty, `subparty_build`), under every device. -/
theorem Tracks.subparty {S : Spec} {pp : S.Params} {x : S.Statement} {given : p.Reads S.Input} {log : Log}
    {c : Cursor p} (h : Tracks parts k (Cursor.start S pp x given k) log c) (device : Device) :
    c.walk parts k device = Core.subparty S pp p x given parts k log device :=
  h.walk parts k device

end Cursor

end Core
