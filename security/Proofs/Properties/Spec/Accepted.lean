module

public import Properties.Spec.Sound
public import Proofs.Properties.Spec.Sound
public import Proofs.Properties.Spec.ListInv

/-!
# A run's bit is its last round's check

`Spec.Accepted`: in a log, the verifier's move by `build`, on the entries of the log it holds but the last, each at some
time, is the run's bit, and it accepts. `BitAccepted`: in the game against every prover, a run whose bit is 1 has its
log, up to its bit (`Spec.resultOf`), accepted so, with probability 1; that is, every spec is sound for it at 0.
`SoundOfAccepted` is its corollary: a spec is sound at 0 for every property of runs that such a last move gives.

The bit is not `Spec.verdictAt` on what the verifier holds: `verdictAt` computes again the bit of each run inside the
run, at one clock's reading, where the game's verifier read each such bit as it was output, at the reading then.

`prob_gameOf_eq_zero`: where an invariant of the run holds at the start, every step that goes on keeps it, and no run
the game holds or ends with under it has the event, the game has the event with probability 0. Under the invariant
that the bit is 0, a step that ends with bit 1 is the verifier's output of the run itself (`AllSim.step_inl_log`), its
move by `build` on what it holds (`holdsAt`); and what it holds is, but for its times, what it holds of the run's log up
to its bit but that bit (`resultOf_push_own`, `of_shared`). That is `bitAccepted`, and `soundOfAccepted` its corollary.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

/-- **The verifier accepts `log` at its last round**: on some device, and on the entries of `log` that it holds but the
last, each at some time, the verifier's move by `build` is the bit of the run itself, and it accepts. -/
def Accepted (S : Spec) (pp : S.Params) (x : S.Statement) (log : Log) : Prop :=
  ∃ (held : Log) (d : Capabilities) (place : Nat) (τ : Entry → Nat),
    held = (log.of .verifier).pop.map (fun e => { e with time := τ e }) ∧
      build S pp .verifier x () held d = .output [] place (.ok ())

/-- **A run's bit is its verifier's last move**: every spec, at its parameters, on every statement, device family and fuel,
is sound at 0 for its run's log up to its bit being accepted (`Accepted`). -/
def BitAccepted : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat),
    S.SoundFor pp x device fuel (fun run => Accepted S pp x (resultOf run.log).log) 0

/-- **A spec is sound at 0 for what its last move gives**: where every log `Accepted` holds of gives `G` of its run, `S` is
sound for `G` of the run up to its bit at 0, on every device family and for every fuel. -/
def SoundOfAccepted : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (G : Run → Prop),
    (∀ log, Accepted S pp x (resultOf log).log → G (resultOf log)) →
      ∀ device fuel, S.SoundFor pp x device fuel (fun run => G (resultOf run.log)) 0

section Loop

variable {W : Type} (parties : List Party) (alg : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Capabilities)

/-- **A game under an invariant of its runs has the event with probability 0**: where no run under the invariant has
the event, every step that goes on keeps the invariant, and no step under it ends with a run that has the event. -/
theorem prob_gameOf_eq_zero (P : Prover) (Inv : Run → Prop) (Ev : Run → Prop)
    (hrun : ∀ run, Inv run → ¬ Ev run)
    (hnext : ∀ st (turn : Turn) (r : Party → Nat → Option ByteArray) run, Inv st.run →
      step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg device st turn (r p) p)) st.run
        = .inr run → Inv run)
    (hend : ∀ st (turn : Turn) (r : Party → Nat → Option ByteArray) run, Inv st.run →
      step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg device st turn (r p) p)) st.run
        = .inl run → ¬ Ev run) :
    ∀ fuel st, Inv st.run →
      Game.prob Ev (gameOf parties alg device fuel st) (playOf parties alg device P fuel st) = 0
  | 0, st, hi => by simp [gameOf, playOf, Game.prob, hrun _ hi]
  | fuel + 1, st, hi => by
    refine le_antisymm ?_ bot_le
    let turn := P.turn device st
    show Game.prob Ev ((flips (fun p r => moveAt alg device st turn r p) (parties.eraseDups.filter (· != Party.prover))
        fun _ _ => none).bind _) (Game.Strategy.bind _ _ (flipsStrategy _ _ _) _) ≤ 0
    refine prob_flips_bind_le _ _ _ Ev 0 (fun r => ?_) _ _
    exact prob_after_le _ _ Ev 0 _ (fun run h => hend st turn r run hi h)
      (fun run h => (Verity.Game.avg_mono fun c =>
          (prob_gameOf_eq_zero P Inv Ev hrun hnext hend fuel _ (hnext st turn r run hi h)).le).trans
        (Verity.Game.avg_const 0).le)

end Loop

/-- What the verifier holds of what a party besides the prover holds is what it holds. -/
theorem of_shared (L : Log) : (shared L).of .verifier = L.of .verifier := by
  unfold shared Log.of
  rw [Array.filter_filter]
  congr 1
  funext e
  cases hs : e.sender <;> cases hr : e.receivers.contains .verifier <;>
    simp_all [List.any_eq_true]
  all_goals exact ⟨.verifier, hr, by decide⟩

theorem of_push_verifier (L : Log) (e : Entry) (h : e.sender = .verifier) :
    Log.of (L.push e) .verifier = (L.of .verifier).push e := by
  simp [Log.of, h]

/-- **A log whose last entry is the verifier's bit of the run itself is its own result**, of what a party besides the
prover holds. -/
theorem resultOf_push_own (L : Log) (place time : Nat) (bytes : ByteArray) :
    (resultOf (L.push ⟨[], place, .verifier, [], bytes, time⟩)).log =
      (shared L).push ⟨[], place, .verifier, [], bytes, time⟩ := by
  have hs : shared (L.push ⟨[], place, .verifier, [], bytes, time⟩) =
      (shared L).push ⟨[], place, .verifier, [], bytes, time⟩ := by
    rw [AllSim.shared_push]; simp
  simp only [resultOf, hs, toBit, Array.toList_push, List.reverse_append, List.reverse_cons, List.reverse_nil,
    List.nil_append, List.cons_append, List.findIdx?_cons]
  simp

theorem bitAccepted : BitAccepted := by
  intro S pp x device fuel
  refine (soundFor_iff S pp x device fuel _ 0).mpr fun P => le_of_eq ?_
  refine prob_gameOf_eq_zero S.parties (fun p given => build S pp p x given) device P (fun run => run.bit = false) _
    (fun run hi h => by simp_all) (fun st turn r run hi h => (AllSim.step_inr_bit h).trans hi) ?_ fuel {} rfl
  intro st turn r run hi h ⟨hb, hn⟩
  rcases AllSim.step_inl_log h with hb' | ⟨place, result, hp, hbit, hlog⟩
  · rw [hb', hi] at hb; cases hb
  apply hn
  have hok : result = .ok () := by
    rw [hb] at hbit
    rcases result with _ | ⟨⟩
    · simp [Except.isOk, Except.toBool] at hbit
    · rfl
  subst hok
  obtain ⟨q, -, hq⟩ := List.mem_map.mp (AllSim.pickOf_mem hp)
  simp only [Prod.mk.injEq] at hq
  obtain ⟨rfl, hq⟩ := hq
  refine ⟨holdsAt device st .verifier, deviceAt device st .verifier (r .verifier), place,
    fun e => (AllSim.stamp device st.arrival .verifier e).time, ?_, hq⟩
  rw [hlog, resultOf_push_own, of_push_verifier _ _ rfl, Array.pop_push, of_shared, AllSim.holdsAt_eq]
  rfl

theorem soundOfAccepted : SoundOfAccepted := by
  intro S pp x G hG device fuel P
  exact le_trans (Verity.Game.value_mono (fun run h => ⟨h.1, fun hA => h.2 (hG run.log hA)⟩) _)
    (bitAccepted S pp x device fuel P)

end Core.Spec
