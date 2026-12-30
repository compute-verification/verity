import constructions.FlockTyped
import constructions.Flock.Verifier.Sumchecks

/-! At `F128`, held in the clear or behind the pads, a round of `update` and of `zerocheckRound` is a round of the
dataflow program's sumchecks. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Held
open _root_.Flock
open Verity.Flock.Argument.Verifier (Held clear)
open Verity.Flock.Argument

variable {A : Type} (h : Held A)

local instance instInvF128 : Inv F128 := ⟨F128.inv⟩

theorem lincheck_round (i : Nat) (coordinates : Array F128) (claim : A) (q : F128 × F128) (r : F128) :
    (Verifier.lincheckRounds h).next i coordinates claim q r =
      letI : Add A := ⟨h.add⟩
      letI : HMul A F128 A := ⟨h.times⟩
      update claim (h.one q.1 (.lincheck i 0), h.one q.2 (.lincheck i 1)) r := rfl

theorem zerocheck_round (i : Nat) (coordinates : Array F128) (claim : A) (g : F128 × F128) (r : F128) :
    (Verifier.zerocheckRounds h).next i coordinates claim g r =
      letI : Add A := ⟨h.add⟩
      letI : HMul A F128 A := ⟨h.times⟩
      zerocheckRound coordinates[i]! claim (h.one g.1 (.zerocheck i 0), h.one g.2 (.zerocheck i 1)) r := rfl

/-- In the clear: the number is the element sent. -/
theorem clear_lincheck_round (i : Nat) (coordinates : Array F128) (claim : F128) (q : F128 × F128) (r : F128) :
    (Verifier.lincheckRounds clear).next i coordinates claim q r = update claim q r := rfl

theorem clear_zerocheck_round (i : Nat) (coordinates : Array F128) (claim : F128) (g : F128 × F128) (r : F128) :
    (Verifier.zerocheckRounds clear).next i coordinates claim g r = zerocheckRound coordinates[i]! claim g r := rfl

theorem run_bind_ok {α β : Type} {x : Transcript.TM α} {f : α → Transcript.TM β} {t t' : _root_.Flock.Transcript} {b : β}
    (h : (x >>= f).run t = .ok (b, t')) : ∃ a t₁, x.run t = .ok (a, t₁) ∧ (f a).run t₁ = .ok (b, t') := by
  rw [StateT.run_bind] at h
  rcases e : x.run t with _ | ⟨a, t₁⟩ <;> rw [e] at h
  · cases h
  · exact ⟨a, t₁, rfl, h⟩

theorem push_lt (xs : Array F128) (r : F128) (i : Nat) (hi : i < xs.size) : (xs.push r)[i]! = xs[i]! := by
  rw [getElem!_pos (xs.push r) i (by simp; omega), getElem!_pos xs i hi, Array.getElem_push_lt]

theorem push_last (xs : Array F128) (r : F128) : (xs.push r)[xs.size]! = r := by
  rw [getElem!_pos (xs.push r) xs.size (by simp), Array.getElem_push_eq]

/-- A run of a sumcheck's rounds that does not refuse ends at the fold of its claim update over the proof's messages and
the coins it drew. -/
theorem rounds_claim [Inhabited A] (s : Verifier.Sumcheck A) (coordinates : Array F128) (p : _root_.Flock.Proof) :
    ∀ (n k : Nat) (c : A) (pts : Array F128) (t t' : _root_.Flock.Transcript) (out : A × Array F128),
      pts.size = k →
      ((List.range' k n).foldlM (fun now i => s.round coordinates p i now) (c, pts) : Transcript.TM _).run t =
        .ok (out, t') →
      out.2.size = k + n ∧ (∀ i < k, out.2[i]! = pts[i]!) ∧
        out.1 = (List.range' k n).foldl (fun c i => s.next i coordinates c (s.message p i) out.2[i]!) c
  | 0, k, c, pts, t, t', out, hk, hrun => by
      simp only [List.range'_zero, List.foldlM_nil] at hrun
      cases hrun
      exact ⟨by simp [hk], fun _ _ => rfl, rfl⟩
  | n + 1, k, c, pts, t, t', out, hk, hrun => by
      rw [List.range'_succ, List.foldlM_cons] at hrun
      obtain ⟨now, t₃, e, hrun⟩ := run_bind_ok hrun
      unfold Verifier.Sumcheck.round Verifier.challenge at e
      obtain ⟨r, t₁, -, e⟩ := run_bind_ok e
      rw [StateT.run_pure] at e
      cases e
      obtain ⟨size, keep, claim⟩ := rounds_claim s coordinates p n (k + 1) _ (pts.push r) t₃ t' out
        (by simp [hk]) hrun
      refine ⟨by omega, fun i hi => by rw [keep i (by omega)]; exact push_lt pts r i (by omega), ?_⟩
      have hr : out.2[k]! = r := by rw [keep k (by omega), ← hk]; exact push_last pts r
      rw [claim, List.range'_succ, List.foldl_cons, hr]

theorem fold_range {α : Type} (g : α → Nat → α) (n : Nat) (c : α) :
    (List.range' 0 n).foldl g c = Fin.foldl n (fun c i => g c i.val) c := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Fin.foldl_succ_last, List.range'_concat, List.foldl_append, ih]; simp

/-- The lincheck's rounds in the clear, run on a proof, end at the fold of `update` over its messages and the drawn
coins. -/
theorem clear_lincheck_rounds (coordinates : Array F128) (p : _root_.Flock.Proof) (n : Nat) (c : F128)
    (t t' : _root_.Flock.Transcript) (out : F128 × Array F128)
    (hrun : (Verity.Local.steps ((Verifier.lincheckRounds clear).round coordinates p) n (c, #[])).run t = .ok (out, t')) :
    out.2.size = n ∧
      out.1 = Fin.foldl n (fun c i => update c p.lincheck.rounds[i.val]! out.2[i.val]!) c := by
  obtain ⟨size, -, claim⟩ := rounds_claim _ coordinates p n 0 c #[] t t' out rfl hrun
  exact ⟨by simpa using size, by rw [claim, fold_range]; rfl⟩

/-- The zerocheck's rounds in the clear, run on a proof, end at `zerocheckRounds` of its messages and the drawn coins. -/
theorem clear_zerocheck_rounds (coordinates : Array F128) (p : _root_.Flock.Proof) (n : Nat) (c : F128)
    (t t' : _root_.Flock.Transcript) (out : F128 × Array F128)
    (hrun : (Verity.Local.steps ((Verifier.zerocheckRounds clear).round coordinates p) n (c, #[])).run t = .ok (out, t')) :
    out.2.size = n ∧
      out.1 = zerocheckRounds (fun i : Fin n => coordinates[i.val]!) c (fun i => p.zerocheck.rounds[i.val]!)
        (fun i => out.2[i.val]!) := by
  obtain ⟨size, -, claim⟩ := rounds_claim _ coordinates p n 0 c #[] t t' out rfl hrun
  exact ⟨by simpa using size, by rw [claim, fold_range]; rfl⟩

end Constructions.FlockTyped.Held
