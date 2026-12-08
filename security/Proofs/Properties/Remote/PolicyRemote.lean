module

public import Proofs.Properties.Remote.PolicyList

/-!
# Remote's spec is sound for the policy's run: the proofs

Remote's spec says the list's statement in its first round, then runs the list on it, and its last round accepts where
the list's bit is accept (`remote_run`, `remote_accept`). The verifier's walk outputs the list's bit, accept, only where
it holds the policy's bit, accept (`remote_policy_bit`), and the policy's bit, accept, only where the policy's answer
accepts on what it holds of the policy's run at places 0 and 1 (`remote_policy_accept`); it sends nothing to no one in
either run (`remote_no_send_list`, `remote_no_send_policy`). So every run of the game keeps `Kept`: its bit is 0, an
own entry of the verifier at `[1]` that is accept means one at `[1, 0]`, and that one means `RemoteHeld`; and a run that
ends with bit 1 has `RemoteHeld` (`remoteHolds`, by `Core.Spec.prob_gameOf_eq_zero`).
-/

@[expose] public section

namespace Properties.Remote.Policy

open Core Core.Spec Properties.Spec.Loop
open Lean (Json)

theorem under_output {mv : Move} {k : Nat} {r : List Nat} {place : Nat} {res : Flock.V Unit}
    (h : mv.under k = .output r place res) : ∃ r', r = k :: r' ∧ mv = .output r' place res := by
  cases mv with
  | output r' p' res' =>
    simp only [Move.under, Move.output.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h
    exact ⟨r', rfl, rfl⟩
  | _ => simp [Move.under] at h

theorem under_send {mv : Move} {k : Nat} {r : List Nat} {place : Nat} {rs : List Party} {b : ByteArray}
    {s : String} {pg : Option String} {kp : Bool} (h : mv.under k = .send r place rs b s pg kp) :
    ∃ r', r = k :: r' ∧ mv = .send r' place rs b s pg kp := by
  cases mv with
  | send r' p' rs' b' s' pg' kp' =>
    simp only [Move.under, Move.send.injEq] at h
    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ := h
    exact ⟨r', rfl, rfl⟩
  | _ => simp [Move.under] at h

theorem under_send_nil {mv : Move} {k place : Nat} {rs : List Party} {b : ByteArray} {s : String}
    {pg : Option String} {kp : Bool} : mv.under k ≠ .send [] place rs b s pg kp := by
  intro h
  obtain ⟨_, h, _⟩ := under_send h
  cases h

/-- While the walk waits in a run, it outputs no bit of the run itself. -/
theorem walk_wait_output (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (ws : Waits) (place : Nat) (res : Flock.V Unit),
      O.walk .verifier d id parties () M h (some ws) ≠ .output [] place res := by
  induction O with
  | round m next ih =>
    intro id parties M h ws place res hw
    rw [walk_round] at hw
    split at hw
    · exact ih none _ _ _ _ _ _ _ hw
    · cases hw
  | run rid input rparties inner next _ ihn =>
    intro id parties M h ws place res hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · exact ihn _ _ _ _ _ _ _ hw
    · exact ihn _ _ _ _ _ _ _ hw
    · exact under_output_nil hw
  | last check =>
    intro id parties M h ws place res hw
    rw [walk_last] at hw
    cases hw

/-- A walk that ends with a bit found it, and the bit is the entry's bytes. -/
theorem walk_done_bytes (d : Device) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (b : Stamped),
    O.walk .verifier d id parties () M h w = .done (some b) → ∃ e ∈ M, Own e ∧ e.bytes = b.bytes := by
  induction O with
  | round m next ih =>
    intro id parties M h w b hw
    rw [walk_round] at hw
    split at hw
    · exact ih none id parties M _ w b hw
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
          exact ⟨e', Log.mem_without he', ho, hp⟩
      · cases hw
  | run rid input rparties inner next _ ihNext =>
    intro id parties M h w b hw
    rw [walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = x at hw
    split at hw
    · obtain ⟨e, he, ho, hp⟩ := ihNext id parties _ _ w b hw
      exact ⟨e, Log.mem_outside he, ho, hp⟩
    · obtain ⟨e, he, ho, hp⟩ := ihNext id parties _ _ _ b hw
      exact ⟨e, Log.mem_outside he, ho, hp⟩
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
        exact ⟨bit, h1, ⟨h2.1.1.1, h2.1.2, h2.2⟩, rfl⟩
      · cases hw
    · cases hw

/-- Where `O`'s walk would not output, the walk of `O.also extra` is `O`'s. -/
theorem walk_also_move (d : Device) (extra : View Unit → Flock.V Unit) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (R : Move),
      (∀ r place res, R ≠ .output r place res) →
      (O.also extra).walk .verifier d id parties () M h w = R → O.walk .verifier d id parties () M h w = R := by
  induction O with
  | round m next ih =>
    intro id parties M h w R hR hw
    rw [Order.also, walk_round] at hw
    rw [walk_round]
    by_cases hh : m.holds .verifier
    · simp only [hh, Bool.not_true, Bool.false_eq_true, ite_false] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · cases hs : m.step .verifier d id parties () M h with
        | move mv => simp only [hs] at hw ⊢; exact hw
        | on read L H => simp only [hs] at hw ⊢; exact ih read _ _ _ _ _ _ hR hw
      · exact hw
    · simp only [hh, Bool.not_false, ite_true] at hw ⊢
      exact ih none _ _ _ _ _ _ hR hw
  | run rid input rparties inner next _ ihn =>
    intro id parties M h w R hR hw
    rw [Order.also, walk_run] at hw
    rw [walk_run]
    cases hi : innerOf d rid rparties inner (M.inside h.size) <;> simp only [hi] at hw ⊢
    all_goals first | exact hw | exact ihn _ _ _ _ _ _ hR hw
  | last check =>
    intro id parties M h w R hR hw
    rw [Order.also, walk_last] at hw
    rw [walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw ⊢
      split at hw
      · exact hw
      · exact absurd hw.symm (hR _ _ _)
    · exact hw

theorem lastMove_not_send {d : Device} {id : String} {check : View Unit → Flock.V Unit} {M : Log} {hh : Held}
    {r : List Nat} {place : Nat} {rs : List Party} {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    lastMove .verifier d id check M hh ≠ .send r place rs b s pg kp := by
  rw [lastMove_verifier]
  split <;> simp

/-- The verifier's accepting last move is the run's own bit, and its check accepts. -/
theorem lastMove_ok {d : Device} {id : String} {check : View Unit → Flock.V Unit} {M : Log} {hh : Held}
    {r : List Nat} {place : Nat} (h : lastMove .verifier d id check M hh = .output r place (.ok ())) :
    r = [] ∧ check { given := (), held := hh, randomness := .empty, now := d.now, kept := d.kept id } = .ok () := by
  rw [lastMove_verifier] at h
  split at h
  · cases h
  · simp only [Move.output.injEq] at h
    obtain ⟨rfl, -, h⟩ := h
    refine ⟨rfl, ?_⟩
    split at h
    · cases h
    · exact h

/-- **At a round of the prover's message that the verifier holds, a move that is no wait, flip or abort of the
round read it**: the log holds the message, and the walk goes on from it. -/
theorem walk_prover_round {W : Type} {m : Message W} {next : Option ByteArray → Order W} {d : Device}
    {id : String} {parties : List Party} {M : Log} {hh : Held} {R : Move} (hs : m.sender = .prover)
    (hv : m.holds .verifier = true) (hR : (∀ wake senders, R ≠ .wait wake senders) ∧ (∀ n, R ≠ .flip n) ∧
      ∀ reason, R ≠ .abort [] hh.size reason)
    (h : (Order.round m next).walk .verifier d id parties () M hh none = R) :
    ∃ e, M.message hh.size = some e ∧ (next (if m.read parties then some e.bytes else none)).walk .verifier d id
      parties () (M.without hh.size) (hh.push (some ⟨e.bytes, e.time⟩)) none = R := by
  rw [walk_round] at h
  simp only [hv, Bool.not_true, Bool.false_eq_true, ite_false] at h
  split at h
  · rename_i mv hst
    subst h
    cases hmsg : M.message hh.size with
    | none =>
      rcases step_move_none hmsg hst with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨h2, _, _⟩
      · exact absurd h1 (hR.1 _ _)
      · exact absurd h1 (hR.2.1 _)
      · exact absurd h1 (hR.2.2 _)
      · rw [hs] at h2; cases h2
    | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hst; exact absurd h1 (hR.2.2 _)
  · rename_i rd L' h' hst
    obtain ⟨e, he, rfl, rfl, rfl⟩ := step_on hst
    exact ⟨e, he, h⟩

theorem send_not (place : Nat) (rs : List Party) (b : ByteArray) (s : String) (pg : Option String) (kp : Bool)
    (q : Nat) : (∀ wake senders, Move.send [] place rs b s pg kp ≠ .wait wake senders) ∧
      (∀ n, Move.send [] place rs b s pg kp ≠ .flip n) ∧ ∀ reason, Move.send [] place rs b s pg kp ≠ .abort [] q reason :=
  ⟨fun _ _ h => (by cases h), fun _ h => (by cases h), fun _ h => (by cases h)⟩

/-- The verifier's walk of the policy's spec sends nothing of the run itself. -/
theorem spec_no_send {pp : ByteArray} {x : Json} {L : Log} {d : Device} {place : Nat} {rs : List Party}
    {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    build spec pp .verifier x () L d ≠ .send [] place rs b s pg kp := by
  intro h
  simp only [build, spec, Protocol.checked] at h
  obtain ⟨_, -, h⟩ := walk_prover_round rfl (by decide) (send_not _ _ _ _ _ _ _) h
  obtain ⟨_, -, h⟩ := walk_prover_round rfl (by decide) (send_not _ _ _ _ _ _ _) h
  simp only [Protocol.ending, ite_true] at h
  obtain ⟨_, -, h⟩ := walk_prover_round rfl (by decide) (send_not _ _ _ _ _ _ _) h
  rw [walk_last] at h
  exact lastMove_not_send h

/-- The verifier's walk of the policy's entry sends nothing of the run itself. -/
theorem entry_no_send {pp : ByteArray} {x : Composition.Stated} {L : Log} {d : Device} {place : Nat}
    {rs : List Party} {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    build entry pp .verifier x () L d ≠ .send [] place rs b s pg kp := by
  intro h
  simp only [entry, Composition.Entry.ofCheck, Composition.entry] at h
  exact spec_no_send (x := x.outputs)
    (walk_also_move d _ _ _ _ L #[] none _ (fun _ _ _ h => by cases h) h)

/-- The verifier's walk of a run of each spec and then a last round sends nothing of the run itself. -/
theorem runs_no_send (d : Device) (check : View Unit → Flock.V Unit) (id : String) (parties : List Party) :
    ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs) {W : Type}
      (input : W → Specs.Input specs) (M : Log) (h : Held) (w : Option Waits) (place : Nat) (rs : List Party)
      (b : ByteArray) (s : String) (pg : Option String) (kp : Bool),
      (Specs.runs specs pp x input (.last check)).walk .verifier d id parties () M h w ≠ .send [] place rs b s pg kp
  | [], _, _, _, _, M, h, w, place, rs, b, s, pg, kp => by
    intro hw
    simp only [Specs.runs] at hw
    rw [walk_last] at hw
    rcases w with _ | _
    · exact lastMove_not_send hw
    · cases hw
  | S :: rest, (pp, pps), (x, xs), _, input, M, h, w, place, rs, b, s, pg, kp => by
    intro hw
    simp only [Specs.runs, Spec.run] at hw
    rw [walk_run] at hw
    generalize innerOf d S.id S.parties (S.order pp x) (M.inside h.size) = y at hw
    split at hw
    · exact runs_no_send d check id parties rest pps xs _ _ _ _ _ _ _ _ _ _ hw
    · exact runs_no_send d check id parties rest pps xs _ _ _ _ _ _ _ _ _ _ hw
    · exact under_send_nil hw

/-- Where the verifier's walk of a run of each spec and then the list's last round accepts, every bit it held
before is accept. -/
theorem runs_accepts (d : Device) (id : String) (parties : List Party) :
    ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs) {W : Type}
      (input : W → Specs.Input specs) (M : Log) (h : Held) (place : Nat),
      (Specs.runs specs pp x input (.last fun view => if view.held.accepts then pure () else throw LIST)).walk
        .verifier d id parties () M h none = .output [] place (.ok ()) → h.accepts = true
  | [], _, _, _, _, M, h, place => by
    intro hw
    simp only [Specs.runs] at hw
    rw [walk_last] at hw
    have hw := (lastMove_ok hw).2
    by_cases ha : h.accepts = true
    · exact ha
    · simp [ha] at hw
  | S :: rest, (pp, pps), (x, xs), _, input, M, h, place => by
    intro hw
    simp only [Specs.runs, Spec.run] at hw
    rw [walk_run] at hw
    generalize innerOf d S.id S.parties (S.order pp x) (M.inside h.size) = y at hw
    split at hw
    · have := runs_accepts d id parties rest pps xs _ _ _ _ hw
      simp only [Held.accepts, Array.all_push, Bool.and_eq_true] at this
      exact this.1
    · exact absurd hw (walk_wait_output d _ _ _ _ _ _ _ _)
    · exact absurd hw under_output_nil

/-- The list of remote's entries on the statement its text gives. -/
abbrev listOn : Hosted :=
  (Hosted.list (Remote.V1.entries.map Composition.Entry.hosted)).on
    (Hosted.list (Remote.V1.entries.map Composition.Entry.hosted)).spec.id Composition.Statement.ofJson
    fun x => Composition.statements x Remote.V1.entries

/-- How remote's spec reads the statement the prover says. -/
abbrev readOf (bytes : ByteArray) : Flock.V listOn.spec.Statement := do
  listOn.statement (← Flock.JsonParse.parse ((String.fromUTF8? bytes).getD ""))

theorem remote_parties : (listOn.spec.parties ++ [Party.prover, Party.verifier]).eraseDups.length ≤ 2 := by decide

/-- A move that the run's first message decides nothing of: no wait, flip, abort, end, or refusal of the run itself. -/
def Late (R : Move) : Prop :=
  (∀ wake senders, R ≠ .wait wake senders) ∧ (∀ n, R ≠ .flip n) ∧ (∀ reason, R ≠ .abort [] 0 reason) ∧
    (∀ b, R ≠ .done b) ∧ ∀ place why, R ≠ .output [] place (.error why)

theorem lastMove_late {d : Device} {id : String} {why : String} {M : Log} {hh : Held} {R : Move} (hR : Late R)
    (h : lastMove .verifier d id (fun _ => throw why) M hh = R) : False := by
  rw [lastMove_verifier] at h
  split at h
  · exact hR.2.2.2.1 _ h.symm
  · split at h
    · exact hR.2.2.2.2 _ _ h.symm
    · exact hR.2.2.2.2 _ _ h.symm

/-- **Remote's walk past its first round**: where it makes a late move, it read the statement, and the move is that of
the run of the list on it, and then the last round, whose check accepts only where every bit after the first is
accept. -/
theorem remote_run {pp : remote.Params} {M : Log} {d : Device} {R : Move} (hR : Late R)
    (h : build remote pp .verifier () () M d = R) :
    ∃ (e0 : Entry) (x : listOn.spec.Statement) (c : View Unit → Flock.V Unit),
      (∀ view, c view = .ok () → Held.accepts (view.held.extract 1 view.held.size) = true) ∧
      (listOn.spec.run pp x (fun x : ByteArray × listOn.spec.Input => x.2) (.last c)).walk .verifier d "verity/remote/v1"
        (listOn.spec.parties ++ [Party.prover, Party.verifier]).eraseDups () (M.without 0)
        #[some ⟨e0.bytes, e0.time⟩] none = R := by
  change build (listOn.spec.stated "verity/remote/v1" (fun _ => Composition.STATEMENT) readOf) pp .verifier () () M d
    = R at h
  simp only [build, Spec.stated] at h
  obtain ⟨e0, -, h⟩ := walk_prover_round (hh := #[]) rfl (by decide) ⟨hR.1, hR.2.1, hR.2.2.1⟩ h
  simp only [remote_parties, ite_true] at h
  split at h
  · rw [walk_last] at h
    exact (lastMove_late hR h).elim
  split at h
  · rw [walk_last] at h
    exact (lastMove_late hR h).elim
  · rename_i x _
    refine ⟨e0, x, _, fun view hv => ?_, h⟩
    simp only [gt_iff_lt, Nat.lt_irrefl, decide_false, Bool.false_and, Bool.false_eq_true, ite_false] at hv
    split at hv
    · assumption
    · cases hv

theorem bytes_beq {a b : ByteArray} : (a == b) = true ↔ a = b := by
  show (a.data == b.data) = true ↔ a = b
  rw [beq_iff_eq, ByteArray.ext_iff]

theorem accepts_one {bit : Option Stamped} (h : Held.accepts #[bit] = true) : ∃ s, bit = some s ∧ s.bytes = ACCEPT := by
  cases bit with
  | none => simp [Held.accepts] at h
  | some s => exact ⟨s, rfl, bytes_beq.mp (by simpa [Held.accepts] using h)⟩

theorem accepts_second {a bit : Option Stamped} (h : Held.accepts ((#[a].push bit).extract 1) = true) :
    ∃ s, bit = some s ∧ s.bytes = ACCEPT := by
  have : (#[a].push bit).extract 1 = #[bit] := rfl
  rw [this] at h
  exact accepts_one h

theorem mem_inside_run {L : Log} {k : Nat} {e : Entry} (h : e ∈ L.inside k) :
    ∃ e₀ ∈ L, e₀.run = k :: e.run ∧ e₀.sender = e.sender ∧ e₀.receivers = e.receivers ∧ e₀.bytes = e.bytes := by
  obtain ⟨e₀, h₀, hf⟩ := Array.mem_filterMap.mp h
  refine ⟨e₀, h₀, ?_⟩
  revert hf
  cases hr : e₀.run with
  | nil => simp
  | cons j r =>
    simp only
    split
    · rename_i hj
      intro hf
      cases hf
      simp only [beq_iff_eq] at hj
      exact ⟨by rw [hj], rfl, rfl, rfl⟩
    · intro hf; cases hf

/-- An own entry of the verifier at `run`, whose bytes are accept. -/
def OwnAt (run : List Nat) (e : Entry) : Prop :=
  e.run = run ∧ e.sender = .verifier ∧ e.receivers = [] ∧ e.bytes = ACCEPT

theorem late_output {r : List Nat} {place : Nat} : Late (.output r place (.ok ())) :=
  ⟨fun _ _ h => (by cases h), fun _ h => (by cases h), fun _ h => (by cases h), fun _ h => (by cases h),
    fun _ _ h => (by cases h)⟩

theorem late_send {r : List Nat} {place : Nat} {rs : List Party} {b : ByteArray} {s : String}
    {pg : Option String} {kp : Bool} : Late (.send r place rs b s pg kp) :=
  ⟨fun _ _ h => (by cases h), fun _ h => (by cases h), fun _ h => (by cases h), fun _ h => (by cases h),
    fun _ _ h => (by cases h)⟩

/-- **Where remote's walk accepts, it held the list's bit, accept**: an own entry of the verifier at `[1]`. -/
theorem remote_accept {pp : remote.Params} {M : Log} {d : Device} {place : Nat}
    (h : build remote pp .verifier () () M d = .output [] place (.ok ())) : ∃ e ∈ M, OwnAt [1] e := by
  obtain ⟨e0, x, c, hc, h⟩ := remote_run late_output h
  simp only [Spec.run] at h
  rw [walk_run] at h
  simp only [List.size_toArray, List.length_cons, List.length_nil, Nat.zero_add] at h
  cases hi : innerOf d listOn.spec.id listOn.spec.parties (listOn.spec.order pp x) ((M.without 0).inside 1) with
  | done bit =>
    rw [hi] at h
    simp only at h
    rw [walk_last] at h
    obtain ⟨s, rfl, hs⟩ := accepts_second (hc _ (lastMove_ok h).2)
    unfold innerOf at hi
    split at hi
    · obtain ⟨e, he, ho, hb⟩ := walk_done_bytes d _ _ _ _ _ _ _ hi
      obtain ⟨e₁, he₁, hr, hse, hre, hbe⟩ := mem_inside_run he
      refine ⟨e₁, Log.mem_without he₁, ?_, ?_, ?_, ?_⟩
      · rw [hr, ho.1]
      · rw [hse, ho.2.1]
      · rw [hre, ho.2.2]
      · rw [hbe, hb, hs]
    · cases hi
  | wait wake senders =>
    rw [hi] at h
    exact absurd h (walk_wait_output d _ _ _ _ _ _ _ _)
  | _ =>
    rw [hi] at h
    exact absurd h under_output_nil

/-- Where the verifier's walk of a list accepts, it held the first entry's bit, accept. -/
theorem list_accept_first (d : Device) (id : String) (parties : List Party) (S : Spec) (rest : List Spec)
    (pp : Specs.Params (S :: rest)) (x : Specs.Statement (S :: rest)) {W : Type} (input : W → Specs.Input (S :: rest))
    (M : Log) (place : Nat)
    (h : (Specs.runs (S :: rest) pp x input (.last fun view => if view.held.accepts then pure () else throw LIST)).walk
      .verifier d id parties () M #[] none = .output [] place (.ok ())) :
    ∃ e ∈ M.inside 0, Own e ∧ e.bytes = ACCEPT := by
  obtain ⟨p0, ps⟩ := pp
  obtain ⟨x0, xs⟩ := x
  simp only [Specs.runs, Spec.run] at h
  rw [walk_run] at h
  cases hi : innerOf d S.id S.parties (S.order p0 x0) (M.inside (#[] : Held).size) with
  | done bit =>
    rw [hi] at h
    simp only at h
    obtain ⟨s, rfl, hs⟩ := accepts_one (runs_accepts d id parties rest ps xs _ _ _ _ h)
    unfold innerOf at hi
    split at hi
    · obtain ⟨e, he, ho, hb⟩ := walk_done_bytes d _ _ _ _ _ _ _ hi
      exact ⟨e, he, ho, hb.trans hs⟩
    · cases hi
  | wait wake senders =>
    rw [hi] at h
    exact absurd h (walk_wait_output d _ _ _ _ _ _ _ _)
  | _ =>
    rw [hi] at h
    exact absurd h under_output_nil

/-- A walk of a list that moves in its first entry's run is that run's walk. -/
theorem list_first (d : Device) (id : String) (parties : List Party) (S : Spec) (rest : List Spec)
    (pp : Specs.Params (S :: rest)) (x : Specs.Statement (S :: rest)) {W : Type} (input : W → Specs.Input (S :: rest))
    (check : View Unit → Flock.V Unit) (M : Log) (R : Move) (hR : R.position.head? = some 0)
    (h : (Specs.runs (S :: rest) pp x input (.last check)).walk .verifier d id parties () M #[] none = R) :
    (innerOf d S.id S.parties (S.order pp.1 x.1) (M.inside 0)).under 0 = R := by
  obtain ⟨p0, ps⟩ := pp
  obtain ⟨x0, xs⟩ := x
  simp only [Specs.runs, Spec.run] at h
  rw [walk_run] at h
  cases hi : innerOf d S.id S.parties (S.order p0 x0) (M.inside (#[] : Held).size) with
  | done bit =>
    rw [hi] at h
    simp only at h
    have := walk_top d _ id parties _ _ _ 0 (h ▸ hR)
    simp at this
  | wait wake senders =>
    rw [hi] at h
    simp only at h
    have := walk_top d _ id parties _ _ _ 0 (h ▸ hR)
    simp at this
  | _ =>
    rw [hi] at h
    exact h

/-- Where remote's walk outputs a bit of the list's run, the list's walk outputs it. -/
theorem remote_list_output {pp : remote.Params} {M : Log} {d : Device} {r : List Nat} {place : Nat}
    (h : build remote pp .verifier () () M d = .output (1 :: r) place (.ok ())) :
    ∃ x, (listOn.spec.order pp x).walk .verifier d listOn.spec.id listOn.spec.parties () ((M.without 0).inside 1)
      #[] none = .output r place (.ok ()) := by
  obtain ⟨e0, x, c, -, h⟩ := remote_run late_output h
  simp only [Spec.run] at h
  rw [walk_run] at h
  simp only [List.size_toArray, List.length_cons, List.length_nil, Nat.zero_add] at h
  cases hi : innerOf d listOn.spec.id listOn.spec.parties (listOn.spec.order pp x) ((M.without 0).inside 1) with
  | done bit =>
    rw [hi] at h
    simp only at h
    rw [walk_last] at h
    cases (lastMove_ok h).1
  | wait wake senders =>
    rw [hi] at h
    simp only at h
    rw [walk_last] at h
    cases h
  | output r' place' res' =>
    rw [hi] at h
    obtain ⟨r'', hr, hm⟩ := under_output h
    cases hr
    cases hm
    unfold innerOf at hi
    split at hi
    · exact ⟨x, hi⟩
    · cases hi
  | _ =>
    rw [hi] at h
    cases h

/-- Where remote's walk sends a message of the list's run, the list's walk sends it. -/
theorem remote_list_send {pp : remote.Params} {M : Log} {d : Device} {r : List Nat} {place : Nat}
    {rs : List Party} {b : ByteArray} {s : String} {pg : Option String} {kp : Bool}
    (h : build remote pp .verifier () () M d = .send (1 :: r) place rs b s pg kp) :
    ∃ x, (listOn.spec.order pp x).walk .verifier d listOn.spec.id listOn.spec.parties () ((M.without 0).inside 1)
      #[] none = .send r place rs b s pg kp := by
  obtain ⟨e0, x, c, -, h⟩ := remote_run late_send h
  simp only [Spec.run] at h
  rw [walk_run] at h
  simp only [List.size_toArray, List.length_cons, List.length_nil, Nat.zero_add] at h
  cases hi : innerOf d listOn.spec.id listOn.spec.parties (listOn.spec.order pp x) ((M.without 0).inside 1) with
  | done bit =>
    rw [hi] at h
    simp only at h
    rw [walk_last] at h
    exact (lastMove_not_send h).elim
  | wait wake senders =>
    rw [hi] at h
    simp only at h
    rw [walk_last] at h
    cases h
  | send r' place' rs' b' s' pg' kp' =>
    rw [hi] at h
    obtain ⟨r'', hr, hm⟩ := under_send h
    cases hr
    cases hm
    unfold innerOf at hi
    split at hi
    · exact ⟨x, hi⟩
    · cases hi
  | _ =>
    rw [hi] at h
    cases h

/-- The rest of remote's entries' specs, after the policy's. -/
abbrev rest : List Spec := [(Remote.V1.workOf Remote.V1.tied Remote.V1.ties).hosted.spec,
  (Remote.V1.sampledOf Remote.V1.tied Remote.V1.ties).hosted.spec]

theorem listOn_order (pp : remote.Params) (x : listOn.spec.Statement) :
    listOn.spec.order pp x = Specs.runs (entry :: rest) pp (Composition.statements x Remote.V1.entries)
      (fun input => input) (.last fun view => if view.held.accepts then pure () else throw LIST) := rfl

/-- **Where remote's walk outputs the list's bit, accept, it held the policy's bit, accept**: an own entry of the
verifier at `[1, 0]`. -/
theorem remote_policy_bit {pp : remote.Params} {M : Log} {d : Device} {place : Nat}
    (h : build remote pp .verifier () () M d = .output [1] place (.ok ())) : ∃ e ∈ M, OwnAt [1, 0] e := by
  obtain ⟨x, h⟩ := remote_list_output h
  rw [listOn_order] at h
  obtain ⟨e, he, ho, hb⟩ := list_accept_first d _ _ entry rest _ _ _ _ _ h
  obtain ⟨e₁, he₁, hr₁, hs₁, hre₁, hb₁⟩ := mem_inside_run he
  obtain ⟨e₂, he₂, hr₂, hs₂, hre₂, hb₂⟩ := mem_inside_run he₁
  refine ⟨e₂, Log.mem_without he₂, ?_, ?_, ?_, ?_⟩
  · rw [hr₂, hr₁, ho.1]
  · rw [hs₂, hs₁, ho.2.1]
  · rw [hre₂, hre₁, ho.2.2]
  · rw [hb₂, hb₁, hb]

/-- **Where remote's walk outputs the policy's bit, accept**, the policy's answer accepts on what the verifier holds
of its run at places 0 and 1. -/
theorem remote_policy_accept {pp : remote.Params} {M : Log} {d : Device} {place : Nat}
    (h : build remote pp .verifier () () M d = .output [1, 0] place (.ok ())) :
    ∃ c e : Entry, ((M.inside 1).inside 0).message 0 = some c ∧ ((M.inside 1).inside 0).message 1 = some e ∧
      ∃ bs : Array ByteArray,
        ((InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).answer pp.1 c.bytes e.bytes bs).verdict = .accept := by
  obtain ⟨x, h⟩ := remote_list_output h
  rw [listOn_order] at h
  have h := list_first d _ _ entry rest _ _ _ _ _ _ rfl h
  obtain ⟨_, hr, hm⟩ := under_output h
  cases hr
  unfold innerOf at hm
  split at hm
  · simp only [entry, Composition.Entry.ofCheck, Composition.entry, Spec.also, Spec.on] at hm
    have hc := walk_also d _ _ _ _ _ _ _ _ hm
    obtain ⟨c, e, hc0, he1, bs, hv⟩ := walk_accept (pp := pp.1) hc
    rw [message_without_ne (by decide)] at he1
    rw [Log.inside_without] at hc0 he1
    exact ⟨c, e, hc0, he1, bs, hv⟩
  · cases hm

/-- Remote's walk sends no message of the list's run itself. -/
theorem remote_no_send_list {pp : remote.Params} {M : Log} {d : Device} {place : Nat} {rs : List Party}
    {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    build remote pp .verifier () () M d ≠ .send [1] place rs b s pg kp := by
  intro h
  obtain ⟨x, h⟩ := remote_list_send h
  rw [listOn_order] at h
  exact runs_no_send d _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h

/-- Remote's walk sends no message of the policy's run itself. -/
theorem remote_no_send_policy {pp : remote.Params} {M : Log} {d : Device} {place : Nat} {rs : List Party}
    {b : ByteArray} {s : String} {pg : Option String} {kp : Bool} :
    build remote pp .verifier () () M d ≠ .send [1, 0] place rs b s pg kp := by
  intro h
  obtain ⟨x, h⟩ := remote_list_send h
  rw [listOn_order] at h
  have h := list_first d _ _ entry rest _ _ _ _ _ _ rfl h
  obtain ⟨_, hr, hm⟩ := under_send h
  cases hr
  unfold innerOf at hm
  split at hm
  · exact entry_no_send hm
  · cases hm

section Game

variable (device : Party → Nat → Device)

theorem message_append (A B : Log) (p : Nat) : Log.message (A ++ B) p = (A.message p).or (B.message p) := by
  simp only [Log.message, Array.find?_append]

theorem inside_append (A B : Log) (k : Nat) : Log.inside (A ++ B) k = A.inside k ++ B.inside k := by
  apply Array.ext'
  simp only [Log.inside, Array.toList_filterMap, Array.toList_append, List.filterMap_append]

theorem of_append (A B : Log) (p : Party) : Log.of (A ++ B) p = A.of p ++ B.of p := by
  apply Array.ext'
  simp only [Log.of, Array.toList_filter, Array.toList_append, List.filter_append]

theorem remoteHeld_append {pp : ByteArray} {A : Log} (B : Log) (h : RemoteHeld pp { log := A }) :
    RemoteHeld pp { log := A ++ B } := by
  obtain ⟨c, e, hc, he, rest⟩ := h
  refine ⟨c, e, ?_, ?_, rest⟩
  · show Log.message (Log.of ((Log.inside (A ++ B) 1).inside 0) .verifier) 0 = some c
    rw [inside_append, inside_append, of_append, message_append]
    rw [show Log.message (Log.of ((A.inside 1).inside 0) .verifier) 0 = some c from hc]
    rfl
  · show Log.message (Log.of ((Log.inside (A ++ B) 1).inside 0) .verifier) 1 = some e
    rw [inside_append, inside_append, of_append, message_append]
    rw [show Log.message (Log.of ((A.inside 1).inside 0) .verifier) 1 = some e from he]
    rfl

theorem remoteHeld_push {pp : ByteArray} {A : Log} (e : Entry) (h : RemoteHeld pp { log := A }) :
    RemoteHeld pp { log := A.push e } := by
  rw [← Array.append_singleton]
  exact remoteHeld_append _ h

theorem into_stamp (arrival : Nat → Party → Nat) (k : Nat) (e : Entry) :
    Log.Into k (ListSim.stamp device arrival .verifier e) = (Log.Into k e).map (ListSim.stamp device arrival .verifier) := by
  unfold Log.Into ListSim.stamp
  cases hr : e.run with
  | nil => simp
  | cons j r =>
    simp only
    split <;> rfl

theorem inside_stamp (arrival : Nat → Party → Nat) (L : Log) (k : Nat) :
    Log.inside (L.map (ListSim.stamp device arrival .verifier)) k =
      (L.inside k).map (ListSim.stamp device arrival .verifier) := by
  rw [Log.inside_eq, Log.inside_eq, Array.filterMap_map, Array.map_filterMap]
  congr 1
  funext e
  exact into_stamp device arrival k e

/-- An own entry of the verifier in what it holds is one of the log's. -/
theorem ownAt_of_held {st : State} {r : List Nat} {e : Entry} (he : e ∈ holdsAt device st .verifier)
    (ho : OwnAt r e) : ∃ e₀ ∈ st.run.log, OwnAt r e₀ := by
  rw [ListSim.holdsAt_eq] at he
  obtain ⟨e₀, he₀, rfl⟩ := Array.mem_map.mp he
  exact ⟨e₀, (Array.mem_filter.mp he₀).1, ho⟩

theorem message_stamp (arrival : Nat → Party → Nat) (L : Log) (p : Nat) :
    Log.message (L.map (ListSim.stamp device arrival .verifier)) p =
      (L.message p).map (ListSim.stamp device arrival .verifier) := by
  rw [Log.message_eq, Log.message_eq, Array.find?_map]
  rfl

/-- **Where the policy's answer accepts on what the verifier holds of its run at places 0 and 1**, `RemoteHeld` holds
of the run. -/
theorem remoteHeld_of_held {st : State} {pp : ByteArray} {c e : Entry} {bs : Array ByteArray}
    (hc : (((holdsAt device st .verifier).inside 1).inside 0).message 0 = some c)
    (he : (((holdsAt device st .verifier).inside 1).inside 0).message 1 = some e)
    (hv : ((InferenceOnlyVerifier.Protocol.protocol : BlobProtocol).answer pp c.bytes e.bytes bs).verdict = .accept) :
    RemoteHeld pp { log := st.run.log } := by
  rw [ListSim.holdsAt_eq, inside_stamp, inside_stamp, message_stamp] at hc he
  rw [ListSim.of_inside, ListSim.of_inside] at hc he
  obtain ⟨c', hc', rfl⟩ := Option.map_eq_some_iff.mp hc
  obtain ⟨e', he', rfl⟩ := Option.map_eq_some_iff.mp he
  obtain ⟨p, cc, ee, hp, hcc, hee, pub, prof, hch⟩ :=
    (Properties.Composition.answer_accepts_iff _ _ _ _).mp hv
  exact ⟨c', e', hc', he', p, cc, ee, hp, hcc, hee, Properties.Remote.SecurityProofs.policyHeld hch⟩

/-- The entry the game pushes for the verifier's output is accept only where the output accepts. -/
theorem step_output_entry {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} {e : Entry} {path : List Nat} {place : Nat} {res : Flock.V Unit}
    (h : step send first ms run = .inr R) (hp : pickOf first ms = some (.verifier, .output path place res))
    (hl : R.log = run.log.push e) (hb : e.bytes = ACCEPT) : res = .ok () := by
  unfold step at h
  rw [hp] at h
  simp only at h
  split at h
  · cases h
  · cases h
    have he := congrArg Array.back? hl
    simp only [Array.back?_push, Option.some.injEq] at he
    rw [← he] at hb
    rcases res with why | ⟨⟩
    · simp [Except.isOk, Except.toBool, ACCEPT, REJECT] at hb
    · rfl

/-- What remote's runs keep: the bit is 0, the list's bit accept means the policy's is, and the policy's bit accept
means `RemoteHeld`. -/
def Kept (pp : ByteArray) (run : Run) : Prop :=
  run.bit = false ∧ ((∃ e ∈ run.log, OwnAt [1] e) → ∃ e ∈ run.log, OwnAt [1, 0] e) ∧
    ((∃ e ∈ run.log, OwnAt [1, 0] e) → RemoteHeld pp { log := run.log })

theorem remoteHolds : RemoteHolds := by
  intro pp x device fuel
  refine (soundFor_iff remote pp x device fuel _ 0).mpr fun P => le_of_eq ?_
  refine prob_gameOf_eq_zero remote.parties (fun p given => build remote pp p x given) device P (Kept pp.1) _
    (fun run hi h => by rw [hi.1] at h; cases h.1) ?_ ?_ fuel {} ⟨rfl, fun ⟨_, he, _⟩ => by simp at he, fun ⟨_, he, _⟩ => by simp at he⟩
  · intro st turn r R hi h
    have hb := ListSim.step_inr_bit h
    rcases ListSim.step_inr_log h with ⟨hl, -⟩ | ⟨q, mv, e, hp, hl, -, -, hs, hpu⟩
    · refine ⟨hb.trans hi.1, ?_, ?_⟩ <;> rw [hl]
      · exact hi.2.1
      · exact hi.2.2
    have hmv : ∀ q' mv', pickOf turn.first (remote.parties.map fun p =>
        (p, moveAt (fun p given => build remote pp p x given) device st turn (r p) p)) = some (q', mv') →
        q' = .verifier → build remote pp .verifier () () (holdsAt device st .verifier)
          (deviceAt device st .verifier (r .verifier)) = mv' := by
      intro q' mv' hp' hq'
      obtain ⟨q'', -, hq⟩ := List.mem_map.mp (ListSim.pickOf_mem hp')
      simp only [Prod.mk.injEq] at hq
      obtain ⟨rfl, hq⟩ := hq
      subst hq'
      exact hq
    have hV1 : OwnAt [1] e → ∃ e' ∈ st.run.log, OwnAt [1, 0] e' := by
      intro ho
      have hq : q = .verifier := hs ▸ ho.2.1
      subst hq
      rcases hpu with ⟨rs, bytes, s', pg, kp, rfl⟩ | ⟨-, res, rfl⟩
      · exact (remote_no_send_list (ho.1 ▸ hmv _ _ hp rfl)).elim
      · have hres := step_output_entry h hp hl ho.2.2.2
        subst hres
        obtain ⟨e', he', ho'⟩ := remote_policy_bit (ho.1 ▸ hmv _ _ hp rfl)
        exact ownAt_of_held device he' ho'
    have hV2 : OwnAt [1, 0] e → RemoteHeld pp.1 { log := st.run.log } := by
      intro ho
      have hq : q = .verifier := hs ▸ ho.2.1
      subst hq
      rcases hpu with ⟨rs, bytes, s', pg, kp, rfl⟩ | ⟨-, res, rfl⟩
      · exact (remote_no_send_policy (ho.1 ▸ hmv _ _ hp rfl)).elim
      · have hres := step_output_entry h hp hl ho.2.2.2
        subst hres
        obtain ⟨c, e', hc, he', bs, hv⟩ := remote_policy_accept (ho.1 ▸ hmv _ _ hp rfl)
        exact remoteHeld_of_held device hc he' hv
    refine ⟨hb.trans hi.1, ?_, ?_⟩
    · rw [hl]
      intro ⟨e'', he'', ho''⟩
      rcases Array.mem_push.mp he'' with he'' | rfl
      · obtain ⟨e₁, he₁, ho₁⟩ := hi.2.1 ⟨e'', he'', ho''⟩
        exact ⟨e₁, Array.mem_push_of_mem _ he₁, ho₁⟩
      · obtain ⟨e₁, he₁, ho₁⟩ := hV1 ho''
        exact ⟨e₁, Array.mem_push_of_mem _ he₁, ho₁⟩
    · rw [hl]
      intro ⟨e'', he'', ho''⟩
      rcases Array.mem_push.mp he'' with he'' | rfl
      · exact remoteHeld_push _ (hi.2.2 ⟨e'', he'', ho''⟩)
      · exact remoteHeld_push _ (hV2 ho'')
  · intro st turn r R hi h ⟨hbit, hG⟩
    rcases ListSim.step_inl_log h with hb | ⟨place, result, hp, hbit', hlog⟩
    · rw [hb, hi.1] at hbit
      cases hbit
    apply hG
    have hok : result = .ok () := by
      rw [hbit] at hbit'
      rcases result with _ | ⟨⟩
      · simp [Except.isOk, Except.toBool] at hbit'
      · rfl
    subst hok
    obtain ⟨q, -, hq⟩ := List.mem_map.mp (ListSim.pickOf_mem hp)
    simp only [Prod.mk.injEq] at hq
    obtain ⟨rfl, hq⟩ := hq
    obtain ⟨e, he, ho⟩ := remote_accept hq
    have := hi.2.2 (hi.2.1 (ownAt_of_held device he ho))
    show RemoteHeld pp.1 { log := R.log }
    rw [hlog]
    exact remoteHeld_push _ this

end Game

end Properties.Remote.Policy
