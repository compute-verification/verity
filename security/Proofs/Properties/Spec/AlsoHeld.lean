module

public import Proofs.Properties.Spec.Entry
public import Proofs.Properties.Spec.Held

/-!
# What the last round of a spec with more in it holds

`LastHeld`: the verifier's walk of an order on a log reaches the order's last round holding `h'`, and the last round's
check accepts there. `AlsoHeld`: where the last move of `S.also extra` accepts, the verifier's walk of `S`'s order on
what it held reaches the last round holding some `h'`, and `extra` accepts at `h'`: the other half of
`Core.Spec.alsoAccepted`.

The verifier's walk of `O.also extra` is that of `O` but at the last round, whose check accepts only where `O`'s and
`extra` do (`walk_also_last`). A walk that reaches its last round holds there what it held at its start
(`lastHeld_bytes`), and at a round the verifier holds, the log's message there (`lastHeld_read`); a last round that
refuses is reached by none (`not_lastHeld_throw`).
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

/-- **The verifier's walk of `O` reaches its last round holding `h'`**, on the log `M` from the held `h`, waiting on
`w`, and the last round's check accepts there: at a round it holds, it reads the log's message at the round's place;
at a round it doesn't, it holds nothing there; at a run inside, it holds some bit and goes on with some waits. -/
def LastHeld (d : Capabilities) : {W : Type} → Order W → String → List Party → Log → Held → Option Waits → Held → Prop
  | _, .round m next, id, parties, M, h, w, h' =>
    if m.holds .verifier then
      w = none ∧ ∃ e, M.message h.size = some e ∧
        LastHeld d (next (if m.read parties then some e.bytes else none)) id parties (M.without h.size)
          (h.push (some ⟨e.bytes, e.time⟩)) none h'
    else LastHeld d (next none) id parties M (h.push none) w h'
  | _, .run _ _ _ _ next, id, parties, M, h, _, h' =>
    ∃ bit w', LastHeld d next id parties (M.outside h.size) (h.push bit) w' h'
  | _, .last check, id, _, _, h, w, h' =>
    w = none ∧ h' = h ∧
      check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } = .ok ()

/-- **Where the verifier's walk of `O.also extra` accepts, its walk of `O` reaches the last round** holding some `h'`,
and `extra` accepts at `h'`. -/
theorem walk_also_last (d : Capabilities) (extra : View Unit → Flock.V Unit) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (place : Nat),
      (O.also extra).walk .verifier d id parties () M h w = .output [] place (.ok ()) →
        ∃ h', LastHeld d O id parties M h w h' ∧
          extra { given := (), held := h', randomness := .empty, now := d.now, kept := d.kept id } = .ok () := by
  induction O with
  | round m next ih =>
    intro id parties M h w place hw
    rw [Order.also, walk_round] at hw
    by_cases hh : m.holds .verifier
    · simp only [hh, Bool.not_true, Bool.false_eq_true, ite_false] at hw
      rcases w with _ | ⟨wake, senders⟩
      · simp only at hw
        split at hw
        · rename_i mv hs
          subst hw
          cases hmsg : M.message h.size with
          | none => rcases step_move_none hmsg hs with ⟨_, _, h1⟩ | ⟨_, h1⟩ | ⟨_, h1⟩ | ⟨_, _, h1⟩ <;> cases h1
          | some e => obtain ⟨_, h1⟩ := step_move_some hmsg hs; cases h1
        · rename_i rd L' h'' hs
          obtain ⟨e, he, rfl, rfl, rfl⟩ := step_on hs
          obtain ⟨h', hl, hx⟩ := ih _ _ _ _ _ _ _ hw
          refine ⟨h', ?_, hx⟩
          rw [LastHeld, ite_eq_left hh]
          exact ⟨rfl, e, he, hl⟩
      · cases hw
    · simp only [hh, Bool.not_false, ite_true] at hw
      obtain ⟨h', hl, hx⟩ := ih none _ _ _ _ _ _ hw
      refine ⟨h', ?_, hx⟩
      rw [LastHeld, ite_eq_right hh]
      exact hl
  | run rid input rparties inner next _ ihn =>
    intro id parties M h w place hw
    rw [Order.also, walk_run] at hw
    generalize innerOf d rid rparties inner (M.inside h.size) = mv at hw
    cases mv with
    | done bit =>
      obtain ⟨h', hl, hx⟩ := ihn _ _ _ _ _ _ hw
      exact ⟨h', by rw [LastHeld]; exact ⟨bit, w, hl⟩, hx⟩
    | wait wake senders =>
      obtain ⟨h', hl, hx⟩ := ihn _ _ _ _ _ _ hw
      exact ⟨h', by rw [LastHeld]; exact ⟨none, _, hl⟩, hx⟩
    | send => exact absurd hw under_output_nil
    | output => exact absurd hw under_output_nil
    | abort => exact absurd hw under_output_nil
    | flip => exact absurd hw under_output_nil
  | last check =>
    intro id parties M h w place hw
    rw [Order.also, walk_last] at hw
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw
      split at hw
      · cases hw
      · obtain ⟨-, -, hres⟩ := Move.output.inj hw
        split at hres
        · cases hres
        · cases hc : check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } with
          | error _ => rw [hc] at hres; cases hres
          | ok u =>
            rw [hc] at hres
            refine ⟨h, ?_, hres⟩
            rw [LastHeld]
            exact ⟨rfl, rfl, hc⟩
    · cases hw

/-- **An accepting last move of `S.also extra` holds `extra`**: on what the verifier held of the log, the verifier's
walk of `S`'s order reaches its last round holding some `h'`, with `S`'s check accepting there, and `extra` accepts at
`h'`. -/
def AlsoHeld : Prop :=
  ∀ (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params) (x : S.Statement) (log : Log),
    Accepted (S.also extra) pp x log → ∃ (held : Log) (d : Capabilities) (τ : Entry → Nat) (h' : Held),
      held = (log.of .verifier).pop.map (fun e => { e with time := τ e }) ∧
      LastHeld d (S.order pp x) S.id S.parties held #[] none h' ∧ extra pp x h' = .ok ()

theorem alsoHeld : AlsoHeld := by
  intro S extra pp x log ⟨held, d, place, τ, hheld, hb⟩
  obtain ⟨h', hl, hx⟩ := walk_also_last d _ (S.order pp x) _ _ _ _ _ _ hb
  exact ⟨held, d, τ, h', hheld, hl, hx⟩

theorem bytes_push {h : Held} {a : Option Stamped} {i : Nat} (hi : i < h.size) :
    Held.bytes (h.push a) i = h.bytes i := by
  simp [Held.bytes, Array.getElem?_push, Nat.ne_of_lt hi]

/-- **A walk that reaches its last round holds there what it held at its start.** -/
theorem lastHeld_bytes (d : Capabilities) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (h' : Held),
      LastHeld d O id parties M h w h' → ∀ i < h.size, h'.bytes i = h.bytes i := by
  induction O with
  | round m next ih =>
    intro id parties M h w h' hl i hi
    rw [LastHeld] at hl
    split at hl
    · obtain ⟨-, e, -, hl⟩ := hl
      rw [ih _ _ _ _ _ _ _ hl i (by simp; omega), bytes_push hi]
    · rw [ih _ _ _ _ _ _ _ hl i (by simp; omega), bytes_push hi]
  | run rid input rparties inner next _ ihn =>
    intro id parties M h w h' hl i hi
    rw [LastHeld] at hl
    obtain ⟨bit, w', hl⟩ := hl
    rw [ihn _ _ _ _ _ _ hl i (by simp; omega), bytes_push hi]
  | last check =>
    intro id parties M h w h' hl i _
    rw [LastHeld] at hl
    rw [hl.2.1]

/-- **At a round the verifier holds and reads, a walk that reaches its last round read the log's message there.** -/
theorem lastHeld_read {d : Capabilities} {W : Type} {m : Message W} {next : Option ByteArray → Order W} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {h' : Held}
    (hl : LastHeld d (.round m next) id parties M h w h') (hm : m.holds .verifier = true)
    (hread : m.read parties = true) :
    ∃ e, M.message h.size = some e ∧
      LastHeld d (next (some e.bytes)) id parties (M.without h.size) (h.push (some ⟨e.bytes, e.time⟩)) none h' := by
  rw [LastHeld, ite_eq_left hm] at hl
  obtain ⟨-, e, he, hl⟩ := hl
  rw [ite_eq_left hread] at hl
  exact ⟨e, he, hl⟩

/-- **A last round that refuses is reached by no walk.** -/
theorem not_lastHeld_throw {d : Capabilities} {W : Type} {why : String} {id : String} {parties : List Party} {M : Log}
    {h : Held} {w : Option Waits} {h' : Held} :
    ¬ LastHeld d (.last fun _ => throw why : Order W) id parties M h w h' := by
  intro hl
  rw [LastHeld] at hl
  exact absurd hl.2.2 (by simp [throw, throwThe, MonadExceptOf.throw])

end Core.Spec
