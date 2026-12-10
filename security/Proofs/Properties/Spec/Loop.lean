module

public import Proofs.Properties.Spec.Walk

/-!
# The verdict's loop over an imported run

The verdict's loop (`Core.Spec.verdictAt.go`) over a spec whose walk is, on each log the loop reaches, that of an
imported run of `S` at place `k` (`Tracks`): its accept is the loop's accept of `S` on the part of the log inside the
run (`simulate_accepts`). For the walk over the runs of a list and then a last round that reads their bits, each run
tracks (`runs_track`), and the last check's reading holds of the held entries before (`runs_held`).
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop

/-- The bit the verdict records for a run's result. -/
abbrev bitOf (res : Flock.V Unit) : ByteArray := if res.isOk then ACCEPT else REJECT

/-- The entry `verdictAt` records for the move `mv` at the reading `now`, where it records one and goes on. -/
def Recorded (now : Nat) (mv : Move) (e : Entry) : Prop :=
  (∃ j r p res, mv = .output (j :: r) p res ∧ e = ⟨j :: r, p, .verifier, [], bitOf res, now⟩) ∨
    (∃ r p bytes s kp, mv = .send r p [] bytes s none kp ∧ e = ⟨r, p, .verifier, [], bytes, now⟩)

theorem Recorded.pushed {now : Nat} {mv : Move} {e : Entry} (h : Recorded now mv e) : Pushed mv e := by
  rcases h with ⟨j, r, p, res, rfl, rfl⟩ | ⟨r, p, bytes, s, kp, rfl, rfl⟩
  · exact .inr ⟨by simp, res, rfl⟩
  · exact .inl ⟨_, _, _, _, _, rfl⟩

theorem Recorded.sender {now : Nat} {mv : Move} {e : Entry} (h : Recorded now mv e) : e.sender = .verifier := by
  rcases h with ⟨j, r, p, res, rfl, rfl⟩ | ⟨r, p, bytes, s, kp, rfl, rfl⟩ <;> rfl

/-- A recorded move of a run inside, as the run's own: a move it records, or its last bit. -/
theorem Recorded.under {now k : Nat} {mv : Move} {e : Entry} (h : Recorded now (mv.under k) e) :
    ∃ r, e.run = k :: r ∧ (Recorded now mv { e with run := r } ∨
      ∃ p res, mv = .output [] p res ∧ { e with run := r } = ⟨[], p, .verifier, [], bitOf res, now⟩) := by
  rcases h with ⟨j, r, p, res, hmv, rfl⟩ | ⟨r, p, bytes, s, kp, hmv, rfl⟩
  · cases mv <;> simp [Move.under] at hmv
    obtain ⟨⟨rfl, rfl⟩, rfl, rfl⟩ := hmv
    rename_i r' _ _
    refine ⟨r', rfl, ?_⟩
    cases r' with
    | nil => exact .inr ⟨_, _, rfl, rfl⟩
    | cons a r'' => exact .inl (.inl ⟨a, r'', _, _, rfl, rfl⟩)
  · cases mv <;> simp [Move.under] at hmv
    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := hmv
    exact ⟨_, rfl, .inl (.inr ⟨_, _, _, _, _, rfl, rfl⟩)⟩

section Go

variable (S : Spec) (pp : S.Params) (x : S.Statement) (now : Nat) (kept : String → Option ByteArray)

theorem go_succ (f : Nat) (L : Log) :
    Spec.verdictAt.go S pp x now kept (f + 1) L =
      match build S pp .verifier x () L { now, kept } with
      | .output [] _ result => result
      | .output run place result =>
        Spec.verdictAt.go S pp x now kept f
          (L.push ⟨run, place, .verifier, [], if result.isOk then ACCEPT else REJECT, now⟩)
      | .send run place [] bytes _ none _ =>
        Spec.verdictAt.go S pp x now kept f (L.push ⟨run, place, .verifier, [], bytes, now⟩)
      | .abort _ _ reason => throw reason
      | _ => throw STOPPED := rfl

theorem go_ok {f : Nat} {L : Log} (h : Spec.verdictAt.go S pp x now kept (f + 1) L = .ok ()) :
    (∃ q, build S pp .verifier x () L { now, kept } = .output [] q (.ok ())) ∨
      ∃ e, Recorded now (build S pp .verifier x () L { now, kept }) e ∧
        Spec.verdictAt.go S pp x now kept f (L.push e) = .ok () := by
  rw [go_succ] at h
  generalize build S pp .verifier x () L { now, kept } = mv at h ⊢
  cases mv with
  | output r p res =>
    cases r with
    | nil => simp only at h; exact .inl ⟨p, by rw [h]⟩
    | cons j r => exact .inr ⟨_, .inl ⟨j, r, p, res, rfl, rfl⟩, h⟩
  | send r p rs bytes s pg kp =>
    cases rs with
    | nil =>
      cases pg with
      | none => exact .inr ⟨_, .inr ⟨r, p, bytes, s, kp, rfl, rfl⟩, h⟩
      | some _ => cases h
    | cons _ _ => cases h
  | _ => cases h

theorem go_rec {f : Nat} {L : Log} {e : Entry} (h : Recorded now (build S pp .verifier x () L { now, kept }) e) :
    Spec.verdictAt.go S pp x now kept (f + 1) L = Spec.verdictAt.go S pp x now kept f (L.push e) := by
  rw [go_succ]
  rcases h with ⟨j, r, p, res, h, rfl⟩ | ⟨r, p, bytes, s, kp, h, rfl⟩ <;> rw [h]

theorem go_out {f : Nat} {L : Log} {q : Nat} {res : Flock.V Unit}
    (h : build S pp .verifier x () L { now, kept } = .output [] q res) :
    Spec.verdictAt.go S pp x now kept (f + 1) L = res := by
  rw [go_succ, h]

theorem go_done {f : Nat} {L : Log} {b : Option Stamped} (h : build S pp .verifier x () L { now, kept } = .done b) :
    Spec.verdictAt.go S pp x now kept f L ≠ .ok () := by
  cases f with
  | zero => simp [Spec.verdictAt.go, throw, throwThe, MonadExceptOf.throw]
  | succ f => rw [go_succ, h]; simp [throw, throwThe, MonadExceptOf.throw]

theorem go_mono : ∀ {f : Nat} {L : Log}, Spec.verdictAt.go S pp x now kept f L = .ok () →
    Spec.verdictAt.go S pp x now kept (f + 1) L = .ok ()
  | 0, L, h => by simp [Spec.verdictAt.go, throw, throwThe, MonadExceptOf.throw] at h
  | f + 1, L, h => by
    rcases go_ok S pp x now kept h with ⟨q, hq⟩ | ⟨e, he, hgo⟩
    · rw [go_out S pp x now kept hq]
    · rw [go_rec S pp x now kept he]
      exact go_mono hgo

end Go

end Properties.Spec.Loop

namespace Properties.Spec.Loop

/-- Every own entry of `M` is before the first place of the walk's next move. -/
def Good (S : Spec) (pp : S.Params) (x : S.Statement) (d : Capabilities) (M : Log) : Prop :=
  ∀ t, (build S pp .verifier x () M d).position.head? = some t → ∀ e ∈ M, Own e → e.place < t

theorem bitOf_accept {res : Flock.V Unit} (h : bitOf res = ACCEPT) : res = .ok () := by
  cases res with
  | ok u => rfl
  | error _ => simp [bitOf, Except.isOk, Except.toBool, REJECT, ACCEPT] at h

section Simulate

variable (T : Spec) (ppT : T.Params) (xT : T.Statement) (S : Spec) (pp : S.Params) (x : S.Statement) (k : Nat)
  (now : Nat) (kept : String → Option ByteArray)

/-- What the outer walk on `L` says of the run of `S` at place `k`: where the outer run is accepted, it read that
run's bit as accept, and a move inside that run is the run's own. -/
def Tracks (L : Log) : Prop :=
  (∀ q, build T ppT .verifier xT () L { now, kept } = .output [] q (.ok ()) →
    ∃ t, build S pp .verifier x () (L.inside k) { now, kept } = .done (some ⟨ACCEPT, t⟩)) ∧
  ((build T ppT .verifier xT () L { now, kept }).position.head? = some k →
    build T ppT .verifier xT () L { now, kept } = (build S pp .verifier x () (L.inside k) { now, kept }).under k)

theorem simulate (Q : Log → Prop) (hQ : ∀ L, Q L → Tracks T ppT xT S pp x k now kept L)
    (hQp : ∀ L e, Q L → Recorded now (build T ppT .verifier xT () L { now, kept }) e → Q (L.push e)) :
    ∀ f L, Q L → Good S pp x { now, kept } (L.inside k) →
      Spec.verdictAt.go T ppT xT now kept f L = .ok () →
      Spec.verdictAt.go S pp x now kept f (L.inside k) = .ok () ∨
        ∃ t, build S pp .verifier x () (L.inside k) { now, kept } = .done (some ⟨ACCEPT, t⟩) := by
  intro f
  induction f with
  | zero => intro L _ _ h; simp [Spec.verdictAt.go, throw, throwThe, MonadExceptOf.throw] at h
  | succ f ih =>
    intro L hL hG h
    rcases go_ok T ppT xT now kept h with ⟨q, hq⟩ | ⟨e, hrec, hgo⟩
    · exact .inr ((hQ L hL).1 q hq)
    have hQ' := hQp L e hL hrec
    by_cases hk : e.run.head? = some k
    · have hpos : (build T ppT .verifier xT () L { now, kept }).position.head? = some k := by
        rw [hrec.pushed.position]
        cases hr : e.run <;> simp_all [Entry.top]
      have hW := (hQ L hL).2 hpos
      rw [hW] at hrec
      obtain ⟨r, hrun, hcase⟩ := hrec.under
      have hin : Log.inside (L.push e) k = (L.inside k).push { e with run := r } := Log.inside_push_self e hrun
      rcases hcase with hrec' | ⟨p, res, hout, he'⟩
      · have hpush := walk_push { now, kept } (S.order pp x) S.id S.parties (L.inside k) #[] none
          { e with run := r } hrec'.sender hrec'.pushed (hG _ hrec'.pushed.position)
        have hG' : Good S pp x { now, kept } ((L.inside k).push { e with run := r }) := by
          intro t ht e'' he'' ho
          obtain ⟨h1, h2⟩ := hpush.2 t ht
          rcases Array.mem_push.mp he'' with he'' | rfl
          · have := hG _ hrec'.pushed.position e'' he'' ho
            omega
          · have hr : r = [] := ho.1
            subst hr
            simpa [Entry.top] using h2 rfl
        rw [← hin] at hG'
        rcases ih (L.push e) hQ' hG' hgo with hok | ⟨t, hdone⟩
        · left
          rw [go_rec S pp x now kept hrec', ← hin]
          exact hok
        · rw [hin] at hdone
          exact absurd hdone (hpush.1 _)
      · have hbit := walk_bit { now, kept } (S.order pp x) S.id S.parties (L.inside k) #[] none p res
          { e with run := r } (by rw [he']) (by rw [he']) (by rw [he']) (by rw [he']) hout
        have hG' : Good S pp x { now, kept } (Log.inside (L.push e) k) := by
          intro t ht
          rw [hin] at ht
          change (build S pp .verifier x () _ { now, kept }).position.head? = some t at ht
          simp [build, hbit, Move.position] at ht
        rcases ih (L.push e) hQ' hG' hgo with hok | ⟨t, hdone⟩
        · rw [hin] at hok
          exact absurd hok (go_done S pp x now kept hbit)
        · rw [hin] at hdone
          change (S.order pp x).walk .verifier { now, kept } S.id S.parties () _ #[] none = _ at hdone
          rw [hbit] at hdone
          have h1 : e.bytes = ACCEPT := congrArg Stamped.bytes (Option.some.inj (Move.done.inj hdone))
          have h2 : e.bytes = bitOf res := congrArg Entry.bytes he'
          have hb : bitOf res = ACCEPT := h2.symm.trans h1
          left
          rw [go_out S pp x now kept hout, bitOf_accept hb]
    · have hin : Log.inside (L.push e) k = L.inside k := Log.inside_push_ne e hk
      rw [← hin] at hG
      rcases ih (L.push e) hQ' hG hgo with hok | hdone
      · rw [hin] at hok
        exact .inl (go_mono S pp x now kept hok)
      · rw [hin] at hdone
        exact .inr hdone

/-- **The simulation**: where the outer loop accepts a record with no own entry inside the run at `k`, the inner
loop accepts that run's part. -/
theorem simulate_accepts (Q : Log → Prop) (hQ : ∀ L, Q L → Tracks T ppT xT S pp x k now kept L)
    (hQp : ∀ L e, Q L → Recorded now (build T ppT .verifier xT () L { now, kept }) e → Q (L.push e))
    (f : Nat) (L : Log) (hL : Q L) (hown : ∀ e ∈ L.inside k, ¬ Own e)
    (h : Spec.verdictAt.go T ppT xT now kept f L = .ok ()) :
    Spec.verdictAt.go S pp x now kept f (L.inside k) = .ok () := by
  have hG : Good S pp x { now, kept } (L.inside k) := fun _ _ e he ho => absurd ho (hown e he)
  rcases simulate T ppT xT S pp x k now kept Q hQ hQp f L hL hG h with hok | ⟨t, hdone⟩
  · exact hok
  · obtain ⟨e, he, ho, _⟩ := walk_done_some _ _ _ _ _ _ _ _ hdone
    exact absurd ho (hown e he)

end Simulate

end Properties.Spec.Loop

namespace Properties.Spec.Loop

namespace Specs

open Core.Specs

theorem All.intro {P : (S : Spec) → S.Params → S.Statement → Nat → Prop} :
    ∀ (specs : List Spec) (pps : Params specs) (xs : Statements specs) (start : Nat),
    (∀ S pp x i, start ≤ i → P S pp x i) → All P specs pps xs start
  | [], _, _, _, _ => trivial
  | _ :: rest, (_, pps), (_, xs), start, h =>
    ⟨h _ _ _ _ (Nat.le_refl _), All.intro rest pps xs (start + 1) fun S pp x i hi => h S pp x i (by omega)⟩

theorem All.imp {P Q : (S : Spec) → S.Params → S.Statement → Nat → Prop} :
    ∀ (specs : List Spec) (pps : Params specs) (xs : Statements specs) (start : Nat),
    (∀ S pp x i, start ≤ i → P S pp x i → Q S pp x i) → All P specs pps xs start → All Q specs pps xs start
  | [], _, _, _, _, _ => trivial
  | _ :: rest, (_, pps), (_, xs), start, h, ⟨h1, h2⟩ =>
    ⟨h _ _ _ _ (Nat.le_refl _) h1,
      All.imp rest pps xs (start + 1) (fun S pp x i hi => h S pp x i (by omega)) h2⟩

theorem All.forall {α : Sort _} {P : α → (S : Spec) → S.Params → S.Statement → Nat → Prop} :
    ∀ (specs : List Spec) (pps : Params specs) (xs : Statements specs) (start : Nat),
    (∀ a, All (P a) specs pps xs start) → All (fun S pp x i => ∀ a, P a S pp x i) specs pps xs start
  | [], _, _, _, _ => trivial
  | _ :: rest, (_, pps), (_, xs), start, h =>
    ⟨fun a => (h a).1, All.forall rest pps xs (start + 1) fun a => (h a).2⟩

end Specs

theorem bytes_eq_of_beq {a b : ByteArray} (h : (a == b) = true) : a = b := by
  have : (a.data == b.data) = true := h
  exact ByteArray.ext (by simpa using this)

theorem accepts_push (h : Held) (b : Option Stamped) :
    Held.accepts (h.push b) = (h.accepts && (b.map (·.bytes) == some ACCEPT)) := by
  simp [Held.accepts]

theorem extract_push_size (h : Held) (b : Option Stamped) (h0 : Nat) (hle : h0 ≤ h.size) :
    (h.push b).extract h0 (h.push b).size = (h.extract h0 h.size).push b := by
  rw [Array.extract_push]
  simp [hle]

section Runs

variable (d : Capabilities) (id : String) (parties : List Party) (check : View Unit → Flock.V Unit) (h0 : Nat)

/-- Where the walk over the runs of a list accepts, it read no wait, and every bit from `h0` on is accept. -/
theorem runs_accept (hc : ∀ view, check view = .ok () → Held.accepts (view.held.extract h0 view.held.size) = true) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statements specs) {W : Type}
      (input : W → Specs.Input specs) (L : Log) (h : Held) (w : Option Waits) (q : Nat), h0 ≤ h.size →
    (Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w = .output [] q (.ok ()) →
    w = none ∧ Held.accepts (h.extract h0 h.size) = true
  | [], _, _, _, _, L, h, w, q, _, hw => by
    simp only [Specs.runs] at hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · cases hw
      · obtain ⟨-, -, hres⟩ := Move.output.inj hw
        refine ⟨rfl, ?_⟩
        split at hres
        · cases hres
        · exact hc _ hres
    · cases hw
  | S :: rest, (pp, pps), (x, xs), W, input, L, h, w, q, hle, hw => by
    simp only [Specs.runs, Spec.run] at hw
    rw [walk_run] at hw
    generalize innerOf d S.id S.parties (S.order pp x) (L.inside h.size) = x0 at hw
    cases x0 with
    | done bit =>
      obtain ⟨hw', ha⟩ := runs_accept hc rest pps xs _ _ _ w q (by simp; omega) hw
      rw [extract_push_size h bit h0 hle, accepts_push] at ha
      simp only [Bool.and_eq_true] at ha
      exact ⟨hw', ha.1⟩
    | wait wake senders =>
      obtain ⟨hw', -⟩ := runs_accept hc rest pps xs _ _ _ _ q (by simp; omega) hw
      cases hw'
    | _ => simp [Move.under] at hw

/-- **What the walk over the runs of a list says of each entry**: an accepted run read the entry's bit as accept,
and a move inside the entry's run is the run's own. -/
theorem runs_track (hc : ∀ view, check view = .ok () → Held.accepts (view.held.extract h0 view.held.size) = true) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statements specs) {W : Type}
      (input : W → Specs.Input specs) (L : Log) (h : Held) (w : Option Waits), h0 ≤ h.size →
    Specs.All (fun S pp x k =>
      (∀ q, (Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w = .output [] q (.ok ()) →
        ∃ t, build S pp .verifier x () (L.inside k) d = .done (some ⟨ACCEPT, t⟩)) ∧
      (((Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w).position.head? = some k →
        (Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w =
          (build S pp .verifier x () (L.inside k) d).under k)) specs pps xs h.size
  | [], _, _, _, _, _, _, _, _ => trivial
  | S :: rest, (pp, pps), (x, xs), W, input, L, h, w, hle => by
    have hR : (Specs.runs (S :: rest) (pp, pps) (x, xs) input (.last check)).walk .verifier d id parties () L h w =
        match innerOf d S.id S.parties (S.order pp x) (L.inside h.size) with
        | .done bit => (Specs.runs rest pps xs (fun w => (input w).2) (.last check)).walk .verifier d id parties ()
            (L.outside h.size) (h.push bit) w
        | .wait wake senders => (Specs.runs rest pps xs (fun w => (input w).2) (.last check)).walk .verifier d id
            parties () (L.outside h.size) (h.push none) (some (Waits.and wake senders w))
        | move => move.under h.size := walk_run _ _ _ _ _ _ _ _ _ _ _
    rw [hR]
    have hinner : innerOf d S.id S.parties (S.order pp x) (L.inside h.size) =
        if S.parties.contains .verifier then build S pp .verifier x () (L.inside h.size) d else .done none := rfl
    generalize hx : innerOf d S.id S.parties (S.order pp x) (L.inside h.size) = x0
    rw [hx] at hinner
    have hcont : ∀ (h' : Held) (w' : Option Waits) (b : Option Stamped), h'.size = h.size + 1 →
        Specs.All (fun S' pp' x' k =>
          (∀ q, (Specs.runs rest pps xs (fun w => (input w).2) (.last check)).walk .verifier d id parties ()
              (L.outside h.size) h' w' = .output [] q (.ok ()) →
            ∃ t, build S' pp' .verifier x' () (L.inside k) d = .done (some ⟨ACCEPT, t⟩)) ∧
          (((Specs.runs rest pps xs (fun w => (input w).2) (.last check)).walk .verifier d id parties ()
              (L.outside h.size) h' w').position.head? = some k →
            (Specs.runs rest pps xs (fun w => (input w).2) (.last check)).walk .verifier d id parties ()
              (L.outside h.size) h' w' = (build S' pp' .verifier x' () (L.inside k) d).under k))
          rest pps xs (h.size + 1) := by
      intro h' w' b hsz
      have ih := runs_track hc rest pps xs (fun w => (input w).2) (L.outside h.size) h' w' (by omega)
      rw [hsz] at ih
      refine Specs.All.imp _ _ _ _ (fun S' pp' x' i hi hP => ?_) ih
      rw [Log.inside_outside (show h.size ≠ i by omega)] at hP
      exact hP
    cases x0 with
    | done bit =>
      refine ⟨⟨fun q hq => ?_, fun hp => ?_⟩, hcont _ _ bit (by simp)⟩
      · obtain ⟨-, ha⟩ := runs_accept d id parties check h0 hc rest pps xs _ _ _ w q (by simp; omega) hq
        rw [extract_push_size h bit h0 hle, accepts_push] at ha
        simp only [Bool.and_eq_true] at ha
        obtain ⟨-, hb⟩ := ha
        cases bit with
        | none => simp at hb
        | some s =>
          simp at hb
          have hs : s = ⟨ACCEPT, s.time⟩ := by
            cases s
            simp only [Stamped.mk.injEq, and_true]
            exact bytes_eq_of_beq hb
          by_cases hcon : S.parties.contains .verifier = true
          · rw [ite_eq_left hcon] at hinner
            exact ⟨s.time, by rw [← hinner]; exact congrArg _ (congrArg _ hs)⟩
          · rw [ite_eq_right hcon] at hinner
            cases hinner
      · simp only at hp
        have := walk_top d _ id parties _ _ w h.size hp
        simp at this
        omega
    | wait wake senders =>
      refine ⟨⟨fun q hq => ?_, fun hp => ?_⟩, hcont _ _ none (by simp)⟩
      · obtain ⟨hw', -⟩ := runs_accept d id parties check h0 hc rest pps xs _ _ _ _ q (by simp; omega) hq
        cases hw'
      · simp only at hp
        have := walk_top d _ id parties _ _ _ h.size hp
        simp at this
        omega
    | _ =>
      refine ⟨⟨fun q hq => by simp [Move.under] at hq, fun _ => ?_⟩, Specs.All.intro _ _ _ _
        fun S' pp' x' i hi => ⟨fun q hq => by simp [Move.under] at hq,
          fun hp => absurd (position_under hp) (by omega)⟩⟩
      by_cases hcon : S.parties.contains .verifier = true
      · rw [ite_eq_left hcon] at hinner
        simp only
        rw [← hinner]
      · rw [ite_eq_right hcon] at hinner
        cases hinner
end Runs

end Properties.Spec.Loop

namespace Properties.Spec.Loop

/-- A move after which the verdict accepts or records an entry. -/
def Productive (now : Nat) (mv : Move) : Prop :=
  (∃ q, mv = .output [] q (.ok ())) ∨ ∃ e, Recorded now mv e

theorem go_productive (S : Spec) (pp : S.Params) (x : S.Statement) (now : Nat) (kept : String → Option ByteArray)
    {f : Nat} {L : Log} (h : Spec.verdictAt.go S pp x now kept f L = .ok ()) :
    Productive now (build S pp .verifier x () L { now, kept }) := by
  cases f with
  | zero => simp [Spec.verdictAt.go, throw, throwThe, MonadExceptOf.throw] at h
  | succ f =>
    rcases go_ok S pp x now kept h with ⟨q, hq⟩ | ⟨e, he, -⟩
    · exact .inl ⟨q, hq⟩
    · exact .inr ⟨e, he⟩

theorem not_productive_lastMove (d : Capabilities) (id : String) (why : String) (now : Nat) (M : Log) (h : Held) :
    ¬ Productive now (lastMove .verifier d id (fun _ => throw why) M h) := by
  rw [lastMove_verifier]
  intro hp
  split at hp
  · rcases hp with ⟨q, hq⟩ | ⟨e, ⟨j, r, p, res, hq, -⟩ | ⟨r, p, bytes, s, kp, hq, -⟩⟩ <;> cases hq
  · rcases hp with ⟨q, hq⟩ | ⟨e, ⟨j, r, p, res, hq, -⟩ | ⟨r, p, bytes, s, kp, hq, -⟩⟩ <;> try cases hq
    obtain ⟨-, -, hres⟩ := Move.output.inj hq
    split at hres <;> simp [throw, throwThe, MonadExceptOf.throw] at hres

/-- A step's move at a round whose message the verdict does not record is not productive. -/
theorem not_productive_step {W : Type} {m : Message W} {d : Capabilities} {id : String} {parties : List Party} {M : Log}
    {h : Held} {mv : Move} {now : Nat} (hs : m.step .verifier d id parties () M h = .move mv)
    (hsend : m.sender = .verifier → m.receivers ≠ []) : ¬ Productive now mv := by
  intro hp
  cases hmsg : M.message h.size with
  | none =>
    rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨hsender, _, h1⟩ <;> subst h1 <;>
      rcases hp with ⟨q, hq⟩ | ⟨e, ⟨j, r, p, res, hq, -⟩ | ⟨r, p, bytes, s, kp, hq, -⟩⟩ <;> try cases hq
    exact hsend hsender (Move.send.inj hq).2.2.1
  | some e =>
    obtain ⟨_, h1⟩ := step_move_some hmsg hs
    subst h1
    rcases hp with ⟨q, hq⟩ | ⟨e, ⟨j, r, p, res, hq, -⟩ | ⟨r, p, bytes, s, kp, hq, -⟩⟩ <;> cases hq

section Prefix

variable (T : Spec) (ppT : T.Params) (xT : T.Statement) (S : Spec) (pp : S.Params) (x : S.Statement) (K : Nat)
  (now : Nat) (kept : String → Option ByteArray)

/-- The last round of a run of `S` that reads that run's bit, at place `K`. -/
abbrev checkAt (K : Nat) : View Unit → Flock.V Unit :=
  fun view => if K > 1 && view.held.bytes 1 != view.held.bytes 0 then throw RELAYED
    else if Held.accepts (view.held.extract K view.held.size) then pure () else throw ADAPTIVE

/-- Where on each log of a family closed under pushes the outer walk is one run of `S` at place `K` and then a last
round that reads its bit, the outer walk tracks that run. -/
theorem prefix_tracks (Q : Log → Prop) (strip : Log → Log) (hK : Held) (hsize : hK.size = K)
    (hwalk : ∀ L, Q L → build T ppT .verifier xT () L { now, kept } =
      (S.run pp x (fun w : ByteArray × S.Input => w.2) (.last (checkAt K))).walk .verifier { now, kept } T.id
        T.parties () (strip L) hK none)
    (hstrip : ∀ L, (strip L).inside K = L.inside K) :
    ∀ L, Q L → Tracks T ppT xT S pp x K now kept L := by
  intro L hL
  have hc : ∀ view : View Unit, checkAt K view = .ok () →
      Held.accepts (view.held.extract K view.held.size) = true := by
    intro view hv
    by_cases ha : Held.accepts (view.held.extract K view.held.size) = true
    · exact ha
    · simp only [checkAt, ha] at hv
      split at hv <;> simp [throw, throwThe, MonadExceptOf.throw] at hv
  have ht := (runs_track { now, kept } T.id T.parties (checkAt K) K hc [S] (pp, ()) (x, ())
    (fun w : ByteArray × S.Input => (w.2, ())) (strip L) hK none (by omega)).1
  rw [hsize, hstrip] at ht
  refine ⟨fun q hq => ht.1 q ?_, fun hp => ?_⟩
  · rw [hwalk L hL] at hq
    exact hq
  · rw [hwalk L hL] at hp ⊢
    exact ht.2 hp

end Prefix

end Properties.Spec.Loop

namespace Properties.Spec.Loop

section Held

variable (d : Capabilities) (id : String) (parties : List Party) (check : View Unit → Flock.V Unit) (h0 : Nat)
  (P : Held → Prop)

/-- Where the walk over the runs of a list accepts, the held entries it started from have every property that the last
check reads and that holds of a held where it holds of one with more entries from `h0` on. -/
theorem runs_held (hc : ∀ view, check view = .ok () → P view.held)
    (hP : ∀ (h : Held) (b : Option Stamped), h0 ≤ h.size → P (h.push b) → P h) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statements specs) {W : Type}
      (input : W → Specs.Input specs) (L : Log) (h : Held) (w : Option Waits) (q : Nat), h0 ≤ h.size →
    (Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w = .output [] q (.ok ()) → P h
  | [], _, _, _, _, L, h, w, q, _, hw => by
    simp only [Specs.runs] at hw
    rw [walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only at hw
      rw [lastMove_verifier] at hw
      split at hw
      · cases hw
      · obtain ⟨-, -, hres⟩ := Move.output.inj hw
        split at hres
        · cases hres
        · exact hc _ hres
    · cases hw
  | S :: rest, (pp, pps), (x, xs), W, input, L, h, w, q, hle, hw => by
    simp only [Specs.runs, Spec.run] at hw
    rw [walk_run] at hw
    generalize innerOf d S.id S.parties (S.order pp x) (L.inside h.size) = x0 at hw
    cases x0 with
    | done bit => exact hP h bit hle (runs_held hc hP rest pps xs _ _ _ w q (by simp; omega) hw)
    | wait wake senders => exact hP h none hle (runs_held hc hP rest pps xs _ _ _ _ q (by simp; omega) hw)
    | _ => simp [Move.under] at hw

end Held

theorem no_own_withoutOwn {held : Log} {k : Nat} : ∀ e ∈ (held.withoutOwn).inside k, ¬ Own e := by
  intro e he ho
  rw [Log.withoutOwn_inside] at he
  have := (Array.mem_filter.mp he).2
  simp [ho.2.1, ho.2.2] at this

end Properties.Spec.Loop
