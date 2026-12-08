module

public import Properties.Spec.Accepted
public import Proofs.Properties.Spec.Sound
public import Proofs.Properties.Spec.ListInv

/-!
# A run's bit is its last round's accept: the proofs

`prob_gameOf_eq_zero`: where an invariant of the run holds at the start, every step that goes on keeps it, and no run
the game holds or ends with under it has the event, the game has the event with probability 0. Under the invariant
that the bit is 0, a step that ends with bit 1 is the verifier's output of the run itself (`ListSim.step_inl_log`), its
move by `build` on what it holds (`holdsAt`); and what it holds is, but for its times, what it holds of the run's log up
to its bit but that bit (`resultOf_push_own`, `of_shared`). That is `bitAccepted`, and `soundOfAccepted` its corollary.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

section Loop

variable {W : Type} (parties : List Party) (alg : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Device)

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
    rw [ListSim.shared_push]; simp
  simp only [resultOf, hs, toBit, Array.toList_push, List.reverse_append, List.reverse_cons, List.reverse_nil,
    List.nil_append, List.cons_append, List.findIdx?_cons]
  simp

theorem bitAccepted : BitAccepted := by
  intro S pp x device fuel
  refine (soundFor_iff S pp x device fuel _ 0).mpr fun P => le_of_eq ?_
  refine prob_gameOf_eq_zero S.parties (fun p given => build S pp p x given) device P (fun run => run.bit = false) _
    (fun run hi h => by simp_all) (fun st turn r run hi h => (ListSim.step_inr_bit h).trans hi) ?_ fuel {} rfl
  intro st turn r run hi h ⟨hb, hn⟩
  rcases ListSim.step_inl_log h with hb' | ⟨place, result, hp, hbit, hlog⟩
  · rw [hb', hi] at hb; cases hb
  apply hn
  have hok : result = .ok () := by
    rw [hb] at hbit
    rcases result with _ | ⟨⟩
    · simp [Except.isOk, Except.toBool] at hbit
    · rfl
  subst hok
  obtain ⟨q, -, hq⟩ := List.mem_map.mp (ListSim.pickOf_mem hp)
  simp only [Prod.mk.injEq] at hq
  obtain ⟨rfl, hq⟩ := hq
  refine ⟨holdsAt device st .verifier, deviceAt device st .verifier (r .verifier), place,
    fun e => (ListSim.stamp device st.arrival .verifier e).time, ?_, hq⟩
  rw [hlog, resultOf_push_own, of_push_verifier _ _ rfl, Array.pop_push, of_shared, ListSim.holdsAt_eq]
  rfl

theorem soundOfAccepted : SoundOfAccepted := by
  intro S pp x G hG device fuel P
  exact le_trans (Verity.Game.value_mono (fun run h => ⟨h.1, fun hA => h.2 (hG run.log hA)⟩) _)
    (bitAccepted S pp x device fuel P)

end Core.Spec
