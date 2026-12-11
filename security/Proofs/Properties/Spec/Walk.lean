module

public import Proofs.Properties.Spec.Log

/-!
# The verifier's walk, one round at a time

The verifier's step at a round and its walk over an order, one equation each (`step_on`, `walk_round`, `walk_run`,
`walk_last`), and what a walk's move says of the log: a bit it ends with is the verifier's entry to no one
(`walk_done_some`), and its place is no earlier than the held (`walk_top`); a push of the entry the verdict records
for a move leaves the walk ending with the bit (`walk_bit`) or at a later place (`walk_push`).
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop

theorem step_on {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {r : Option ByteArray} {L' : Log} {h' : Held}
    (hs : m.step p d id parties g M h = .on r L' h') :
    ∃ e, M.message h.size = some e ∧ L' = M.without h.size ∧ h' = h.push (some ⟨e.bytes, e.time⟩) ∧
      r = (if m.read parties then some e.bytes else none) := by
  unfold Message.step at hs
  cases hmsg : M.message h.size with
  | none =>
    simp only [hmsg] at hs
    cases hs
  | some e =>
    simp only [hmsg] at hs
    refine ⟨e, rfl, ?_⟩
    repeat' (split at hs)
    all_goals (first | (cases hs; done) | (cases hs; simp_all))

theorem step_none {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M M' : Log} {h : Held} (hM : M.message h.size = none) (hM' : M'.message h.size = none) :
    m.step p d id parties g M h = m.step p d id parties g M' h := by
  unfold Message.step
  simp only [hM, hM']

theorem step_some {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M M' : Log} {h : Held} {e : Entry} (hM : M.message h.size = some e)
    (hM' : M'.message h.size = some e) :
    (∀ mv, m.step p d id parties g M h = .move mv ↔ m.step p d id parties g M' h = .move mv) := by
  intro mv
  unfold Message.step
  simp only [hM, hM']
  repeat' split
  all_goals simp

/-- A step that moves at a round whose message the log lacks: its move is a wait, a flip, an abort or a send of the
round's message. -/
theorem step_move_none {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {mv : Move} (hM : M.message h.size = none)
    (hs : m.step p d id parties g M h = .move mv) :
    (∃ wake senders, mv = .wait wake senders) ∨ (∃ n, mv = .flip n) ∨ (∃ reason, mv = .abort [] h.size reason) ∨
      (m.sender = p ∧ ∃ bytes, mv = .send [] h.size m.receivers bytes id m.program m.kept) := by
  unfold Message.step at hs
  simp only [hM] at hs
  repeat' (split at hs)
  all_goals (cases hs)
  all_goals (first | exact .inl ⟨_, _, rfl⟩ | exact .inr (.inl ⟨_, rfl⟩) | exact .inr (.inr (.inl ⟨_, rfl⟩)) |
    exact .inr (.inr (.inr ⟨by assumption, _, rfl⟩)))

theorem step_move_some {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {mv : Move} {e : Entry} (hM : M.message h.size = some e)
    (hs : m.step p d id parties g M h = .move mv) : ∃ reason, mv = .abort [] h.size reason := by
  unfold Message.step at hs
  simp only [hM] at hs
  repeat' (split at hs)
  all_goals (cases hs)
  all_goals exact ⟨_, rfl⟩

end Properties.Spec.Loop

namespace Properties.Spec.Loop

theorem walk_round (d : Capabilities) {W : Type} (m : Message W) (next : Option ByteArray → Order W) (id : String)
    (parties : List Party) (M : Log) (h : Held) (w : Option Waits) :
    (Order.round m next).walk .verifier d id parties () M h w =
      if !m.holds .verifier then (next none).walk .verifier d id parties () M (h.push none) w
      else match w with
        | some (wake, senders) => .wait wake senders
        | none =>
          match m.step .verifier d id parties () M h with
          | .move move => move
          | .on read log held => (next read).walk .verifier d id parties () log held none := by
  rcases w with _ | ⟨wake, senders⟩
  · exact Order.walk.eq_2 (W := W) .verifier d id parties () M h none m next (by simp)
  · exact Order.walk.eq_1 (W := W) .verifier d id parties () M h m next wake senders

/-- What an inner run's walk gives the walk of the run that holds it, on the inner run's log. -/
abbrev innerOf (d : Capabilities) {W' : Type} (rid : String) (rparties : List Party) (inner : Order W') (L : Log) : Move :=
  if rparties.contains .verifier then inner.walk .verifier d rid rparties () L #[] none else .done none

theorem walk_run (d : Capabilities) {W W' : Type} (rid : String) (input : W → Held → W') (rparties : List Party)
    (inner : Order W') (next : Order W) (id : String) (parties : List Party) (M : Log) (h : Held)
    (w : Option Waits) :
    (Order.run rid input rparties inner next).walk .verifier d id parties () M h w =
      match innerOf d rid rparties inner (M.inside h.size) with
      | .done bit => next.walk .verifier d id parties () (M.outside h.size) (h.push bit) w
      | .wait wake senders => next.walk .verifier d id parties () (M.outside h.size) (h.push none)
          (some (Waits.and wake senders w))
      | move => move.under h.size :=
  Order.walk.eq_3 (W := W) .verifier d id parties () M h w W' rid input rparties inner next

theorem walk_last (d : Capabilities) {W : Type} (check : View Unit → Flock.V Unit) (id : String) (parties : List Party)
    (M : Log) (h : Held) (w : Option Waits) :
    (Order.last check : Order W).walk .verifier d id parties () M h w =
      match w with
      | some (wake, senders) => .wait wake senders
      | none => lastMove .verifier d id check M h := by
  rcases w with _ | ⟨wake, senders⟩
  · exact Order.walk.eq_5 (W := W) .verifier d id parties () M h none check (by simp)
  · exact Order.walk.eq_4 (W := W) .verifier d id parties () M h check wake senders

/-- The verifier's entry to no one in the run itself: where `lastMove` finds a run's bit. -/
def Own (e : Entry) : Prop := e.run = [] ∧ e.sender = .verifier ∧ e.receivers = []

theorem under_done {mv : Move} {k : Nat} {b : Option Stamped} (h : mv.under k = .done b) : mv = .done b := by
  cases mv <;> simp_all [Move.under]

theorem under_output_nil {mv : Move} {k q : Nat} {res : Flock.V Unit} : mv.under k ≠ .output [] q res := by
  cases mv <;> simp [Move.under]

theorem position_under {mv : Move} {k t : Nat} (h : (mv.under k).position.head? = some t) : t = k := by
  cases mv <;> simp_all [Move.under, Move.position]

theorem lastMove_verifier (d : Capabilities) (id : String) (check : View Unit → Flock.V Unit) (M : Log) (h : Held) :
    lastMove .verifier d id check M h =
      match M.find? (fun e => e.run.isEmpty && e.place == h.size && e.sender == .verifier && e.receivers.isEmpty) with
      | some bit => .done (some ⟨bit.bytes, bit.time⟩)
      | none =>
        .output [] h.size <|
          match M.find? (·.sender != .verifier) with
          | some stray => throw (orderRefusal stray.place)
          | none => check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } := rfl

/-- A walk that ends with a bit found it: the verifier's entry to no one, at a place no earlier than the held. -/
theorem walk_done_some (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (b : Stamped),
    O.walk .verifier d id parties () M h w = .done (some b) → ∃ e ∈ M, Own e ∧ h.size ≤ e.place := by
  induction O with
  | round m next ih =>
    intro id parties M h w b hw
    rw [walk_round] at hw
    split at hw
    · obtain ⟨e, he, ho, hp⟩ := ih none id parties M _ w b hw
      exact ⟨e, he, ho, by simp at hp; omega⟩
    · rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hmsg : M.message h.size with
          | none => rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
        · rename_i r L' h' hs
          obtain ⟨e, _, rfl, rfl, rfl⟩ := step_on hs
          obtain ⟨e', he', ho, hp⟩ := ih _ id parties _ _ none b hw
          exact ⟨e', Log.mem_without he', ho, by simp at hp; omega⟩
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w b hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · obtain ⟨e, he, ho, hp⟩ := ihNext id parties _ _ w b hw
      exact ⟨e, Log.mem_outside he, ho, by simp at hp; omega⟩
    · obtain ⟨e, he, ho, hp⟩ := ihNext id parties _ _ _ b hw
      exact ⟨e, Log.mem_outside he, ho, by simp at hp; omega⟩
    · rename_i hd _
      exact absurd (under_done hw) (hd _)
  | last check =>
    intro id parties M h w b hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · rename_i bit hf
        cases hw
        have h1 := Array.mem_of_find?_eq_some hf
        have h2 := Array.find?_some hf
        simp only [Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at h2
        exact ⟨bit, h1, ⟨h2.1.1.1, h2.1.2, h2.2⟩, by omega⟩
      · cases hw
    · cases hw

/-- A move's run, or its place where it is of the run itself, is no earlier than the held. -/
theorem walk_top (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (t : Nat),
    (O.walk .verifier d id parties () M h w).position.head? = some t → h.size ≤ t := by
  induction O with
  | round m next ih =>
    intro id parties M h w t hw
    rw [walk_round] at hw
    split at hw
    · have := ih none id parties M _ w t hw
      simp at this; omega
    · rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          cases hmsg : M.message h.size with
          | none =>
            rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> subst h1 <;>
              simp_all [Move.position]
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; subst h1; simp_all [Move.position]
        · rename_i r L' h' hs
          obtain ⟨e, _, rfl, rfl, rfl⟩ := step_on hs
          have := ih _ id parties _ _ none t hw
          simp at this; omega
      · simp [Move.position] at hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w t hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · have := ihNext id parties _ _ w t hw
      simp at this; omega
    · have := ihNext id parties _ _ _ t hw
      simp at this; omega
    · have := position_under hw
      omega
  | last check =>
    intro id parties M h w t hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · simp [Move.position] at hw
      · simp [Move.position] at hw; omega
    · simp [Move.position] at hw

end Properties.Spec.Loop

namespace Properties.Spec.Loop

theorem step_congr_some {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M M' : Log} {h : Held} {e : Entry} (hM : M.message h.size = some e)
    (hM' : M'.message h.size = some e) :
    m.step p d id parties g M' h =
      match m.step p d id parties g M h with
      | .move mv => .move mv
      | .on r _ h' => .on r (M'.without h.size) h' := by
  unfold Message.step
  simp only [hM, hM']
  repeat' split
  all_goals simp_all

theorem step_own {W : Type} {m : Message W} {p : Party} {d : Capabilities} {id : String} {parties : List Party}
    {g : p.Reads W} {M : Log} {h : Held} {e : Entry} (hs : m.sender = p) (hM : M.message h.size = some e)
    (he : e.sender = p) :
    m.step p d id parties g M h =
      .on (if m.read parties then some e.bytes else none) (M.without h.size) (h.push (some ⟨e.bytes, e.time⟩)) := by
  unfold Message.step
  simp [hM, hs, he]

/-- Where the walk gives the run's last bit, it finds that bit once the log holds it. -/
theorem walk_bit (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (q : Nat) (res : Flock.V Unit)
    (e : Entry), e.run = [] → e.place = q → e.sender = .verifier → e.receivers = [] →
    O.walk .verifier d id parties () M h w = .output [] q res →
    O.walk .verifier d id parties () (M.push e) h w = .done (some ⟨e.bytes, e.time⟩) := by
  induction O with
  | round m next ih =>
    intro id parties M h w q res e hr hp hs hrc hw
    rw [walk_round] at hw ⊢
    by_cases hh : (!m.holds .verifier) = true
    · rw [ite_eq_left hh] at hw ⊢
      exact ih none id parties M _ w q res e hr hp hs hrc hw
    · rw [ite_eq_right hh] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        cases hmsg : M.message h.size with
        | none =>
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            subst hw
            rcases step_move_none hmsg hst with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | on r L' h' =>
            obtain ⟨_, h1, _⟩ := step_on hst
            rw [hmsg] at h1; cases h1
        | some ent =>
          rw [step_congr_some (m := m) (p := .verifier) (g := ()) hmsg ((Log.message_push_of (L := M) (p := h.size) e (by simp [hmsg])).trans hmsg)]
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            subst hw
            obtain ⟨_, h1⟩ := step_move_some hmsg hst
            cases h1
          | on r L' h' =>
            rw [hst] at hw
            simp only at hw ⊢
            obtain ⟨_, _, rfl, _⟩ := step_on hst
            rw [Log.without_push_of (L := M) (p := h.size) e (by simp [hmsg])]
            exact ih r id parties _ _ none q res e hr hp hs hrc hw
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w q res e hr hp hs hrc hw
    rw [walk_run] at hw ⊢
    rw [Log.inside_push_ne e (by simp [hr]), Log.outside_push_ne e (by simp [hr])]
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw ⊢
    cases x with
    | done bit => exact ihNext id parties _ _ w q res e hr hp hs hrc hw
    | wait wake senders => exact ihNext id parties _ _ _ q res e hr hp hs hrc hw
    | _ => simp [Move.under] at hw
  | last check =>
    intro id parties M h w q res e hr hp hs hrc hw
    rw [walk_last] at hw ⊢
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw ⊢
      rw [lastMove_verifier] at hw ⊢
      split at hw
      · cases hw
      · rename_i hf
        cases hw
        rw [Array.find?_push, hf]
        simp [hr, hp, hs, hrc]
    · cases hw

end Properties.Spec.Loop

namespace Properties.Spec.Loop

/-- A move that the verdict records as the entry `e`: a message to send, or the bit of a run inside. -/
def Pushed (mv : Move) (e : Entry) : Prop :=
  (∃ rs bytes s pg kp, mv = .send e.run e.place rs bytes s pg kp) ∨
    (e.run ≠ [] ∧ ∃ res, mv = .output e.run e.place res)

/-- The place of the run itself that holds an entry: its run's first place, or its own. -/
def Entry.top (e : Entry) : Nat := e.run.headD e.place

theorem Pushed.position {mv : Move} {e : Entry} (h : Pushed mv e) : mv.position.head? = some (Entry.top e) := by
  rcases h with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, rfl⟩ <;> cases hr : e.run <;> simp [Move.position, Entry.top, hr]

/-- Past every own entry of the log, the walk finds no bit and moves no earlier. -/
theorem walk_after (d : Capabilities) {W : Type} (O : Order W) (id : String) (parties : List Party) (M : Log) (h : Held)
    (w : Option Waits) (T : Nat) (hM : ∀ e ∈ M, Own e → e.place < T) (hT : T < h.size) :
    (∀ b, O.walk .verifier d id parties () M h w ≠ .done (some b)) ∧
    (∀ t, (O.walk .verifier d id parties () M h w).position.head? = some t → T < t) := by
  refine ⟨fun b hb => ?_, fun t ht => ?_⟩
  · obtain ⟨e, he, ho, hp⟩ := walk_done_some d O id parties M h w b hb
    have := hM e he ho
    omega
  · have := walk_top d O id parties M h w t ht
    omega

theorem walk_push (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (e : Entry),
    e.sender = .verifier → Pushed (O.walk .verifier d id parties () M h w) e →
    (∀ e' ∈ M, Own e' → e'.place < (Entry.top e)) →
    (∀ b, O.walk .verifier d id parties () (M.push e) h w ≠ .done (some b)) ∧
    (∀ t, (O.walk .verifier d id parties () (M.push e) h w).position.head? = some t →
      (Entry.top e) ≤ t ∧ (e.run = [] → (Entry.top e) < t)) := by
  induction O with
  | round m next ih =>
    intro id parties M h w e hs hw hM
    rw [walk_round] at hw ⊢
    by_cases hh : (!m.holds .verifier) = true
    · rw [ite_eq_left hh] at hw ⊢
      exact ih none id parties M _ w e hs hw hM
    · rw [ite_eq_right hh] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw ⊢
        cases hmsg : M.message h.size with
        | none =>
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            rcases step_move_none hmsg hst with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨hsender, _, h1⟩ <;> subst h1 <;>
              rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> (try (cases hw; done))
            obtain ⟨hrun, hplace, -⟩ := Move.send.inj hw
            have hat : Log.At h.size e = true := by simp [Log.At, ← hrun, ← hplace]
            rw [step_own (m := m) (p := .verifier) (g := ()) hsender (Log.message_push_none e hmsg hat) hs,
              Log.without_push_none e hmsg hat]
            simp only
            have hT : (Entry.top e) < (h.push (some ⟨e.bytes, e.time⟩)).size := by
              simp [Entry.top, ← hrun, ← hplace]
            obtain ⟨h1, h2⟩ := walk_after d _ id parties M _ none (Entry.top e) hM hT
            exact ⟨h1, fun t ht => ⟨Nat.le_of_lt (h2 t ht), fun _ => h2 t ht⟩⟩
          | on r L' h' =>
            obtain ⟨_, h1, _⟩ := step_on hst
            rw [hmsg] at h1; cases h1
        | some ent =>
          rw [step_congr_some (m := m) (p := .verifier) (g := ()) hmsg
            ((Log.message_push_of (L := M) (p := h.size) e (by simp [hmsg])).trans hmsg)]
          cases hst : m.step .verifier d id parties () M h with
          | move mv =>
            rw [hst] at hw
            simp only at hw
            obtain ⟨_, h1⟩ := step_move_some hmsg hst
            subst h1
            rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> cases hw
          | on r L' h' =>
            rw [hst] at hw
            simp only at hw ⊢
            obtain ⟨_, _, rfl, _⟩ := step_on hst
            rw [Log.without_push_of (L := M) (p := h.size) e (by simp [hmsg])]
            exact ih r id parties _ _ none e hs hw (fun e' he' => hM e' (Log.mem_without he'))
      · rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w e hs hw hM
    rw [walk_run] at hw ⊢
    have hout : ∀ e' ∈ M.outside h.size, Own e' → e'.place < (Entry.top e) := fun e' he' => hM e' (Log.mem_outside he')
    have key : ∀ r, e.run = h.size :: r →
        (∀ b, (match innerOf d rid rparties inner (Log.inside (M.push e) h.size) with
          | .done bit => next.walk .verifier d id parties () (Log.outside (M.push e) h.size) (h.push bit) w
          | .wait wake senders => next.walk .verifier d id parties () (Log.outside (M.push e) h.size) (h.push none)
              (some (Waits.and wake senders w))
          | move => move.under h.size) ≠ .done (some b)) ∧
        (∀ t, (match innerOf d rid rparties inner (Log.inside (M.push e) h.size) with
          | .done bit => next.walk .verifier d id parties () (Log.outside (M.push e) h.size) (h.push bit) w
          | .wait wake senders => next.walk .verifier d id parties () (Log.outside (M.push e) h.size) (h.push none)
              (some (Waits.and wake senders w))
          | move => move.under h.size).position.head? = some t → (Entry.top e) ≤ t ∧ (e.run = [] → (Entry.top e) < t)) := by
      intro r hrun
      have htop : (Entry.top e) = h.size := by simp [Entry.top, hrun]
      rw [Log.inside_push_self e hrun, Log.outside_push_self e (by simp [hrun])]
      generalize innerOf d rid rparties inner _ = x'
      have hT : (Entry.top e) < h.size + 1 := by omega
      cases x' with
      | done bit =>
        obtain ⟨h1, h2⟩ := walk_after d next id parties _ (h.push bit) w (Entry.top e) hout (by simpa using hT)
        exact ⟨h1, fun t ht => ⟨Nat.le_of_lt (h2 t ht), fun h0 => by simp [hrun] at h0⟩⟩
      | wait wake senders =>
        obtain ⟨h1, h2⟩ := walk_after d next id parties _ (h.push none) _ (Entry.top e) hout (by simpa using hT)
        exact ⟨h1, fun t ht => ⟨Nat.le_of_lt (h2 t ht), fun h0 => by simp [hrun] at h0⟩⟩
      | _ =>
        refine ⟨fun b hb => by simp [Move.under] at hb, fun t ht => ?_⟩
        have := position_under ht
        exact ⟨by omega, fun h0 => by simp [hrun] at h0⟩
    generalize hx : innerOf d rid rparties inner (M.inside h.size) = x at hw
    cases x with
    | done bit =>
      simp only at hw
      have hle := walk_top d next id parties _ _ w (Entry.top e) hw.position
      have hne : e.run.head? ≠ some h.size := by
        cases hr : e.run <;> simp_all [Entry.top] <;> omega
      rw [Log.inside_push_ne e hne, Log.outside_push_ne e hne, hx]
      exact ihNext id parties _ _ w e hs hw hout
    | wait wake senders =>
      simp only at hw
      have hle := walk_top d next id parties _ _ _ (Entry.top e) hw.position
      have hne : e.run.head? ≠ some h.size := by
        cases hr : e.run <;> simp_all [Entry.top] <;> omega
      rw [Log.inside_push_ne e hne, Log.outside_push_ne e hne, hx]
      exact ihNext id parties _ _ _ e hs hw hout
    | send r p rs bytes s pg kp =>
      simp only [Move.under] at hw
      rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> (try (cases hw; done))
      exact key r (Move.send.inj hw).1.symm
    | output r p res =>
      simp only [Move.under] at hw
      rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> (try (cases hw; done))
      exact key r (Move.output.inj hw).1.symm
    | abort r p reason =>
      simp only [Move.under] at hw
      rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> cases hw
    | flip n =>
      simp only [Move.under] at hw
      rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> cases hw
  | last check =>
    intro id parties M h w e hs hw hM
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw <;> rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨hne, _, hw⟩ <;> (try (cases hw; done))
      exact absurd (Move.output.inj hw).1.symm hne
    · rcases hw with ⟨_, _, _, _, _, hw⟩ | ⟨_, _, hw⟩ <;> cases hw

end Properties.Spec.Loop
