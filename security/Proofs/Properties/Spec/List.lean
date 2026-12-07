module

public import Proofs.Properties.Spec.Loop

/-!
# A list's verdict

`list_verdictAt`: a list's walk is its entries' runs and then its last round, so each entry's run tracks
(`runs_track`) and the loop's accept is each entry's (`simulate_accepts`).
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop

/-- **A list's verdict accepts each entry**: where the verifier's loop accepts a list at the clock's reading `now`, it
accepts each entry on the entry's part of the record, at the entry's parameters and statement. -/
theorem list_verdictAt (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement)
    (now : Nat) (held : Log) (fuel : Nat) (kept : String → Option ByteArray)
    (h : (Spec.list specs).verdictAt pp x now held fuel kept = .ok ()) :
    Specs.All (fun S pp x k => S.verdictAt pp x now (held.inside k) fuel kept = .ok ()) specs pp x 0 := by
  have hc : ∀ view : View Unit,
      (if view.held.accepts then pure () else throw LIST : Flock.V Unit) = .ok () →
      Held.accepts (view.held.extract 0 view.held.size) = true := by
    intro view hv
    rw [Array.extract_eq_self_of_le (Nat.le_refl _)]
    by_cases ha : view.held.accepts = true
    · exact ha
    · simp [ha, throw, throwThe, MonadExceptOf.throw] at hv
  have track : ∀ L, Specs.All (fun S pp' x' k => Tracks (Spec.list specs) pp x S pp' x' k now kept L) specs pp x 0 :=
    fun L => runs_track { now, kept } (Spec.list specs).id (Spec.list specs).parties
      (fun view => if view.held.accepts then pure () else throw LIST) 0 hc specs pp x (fun i => i) L #[] none
      (Nat.le_refl _)
  refine Specs.All.imp _ _ _ _ (fun S pp' x' k _ hT => ?_) (Specs.All.forall _ _ _ _ track)
  have := simulate_accepts (Spec.list specs) pp x S pp' x' k now kept (fun _ => True) (fun L _ => hT L)
    (fun _ _ _ _ => trivial) fuel held.withoutOwn trivial no_own_withoutOwn h
  rw [Log.withoutOwn_inside] at this
  exact this

end Properties.Spec.Loop
