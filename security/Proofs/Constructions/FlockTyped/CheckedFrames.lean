module
public import Proofs.Constructions.FlockTyped.CheckedOpening
public import Proofs.Constructions.FlockTyped.FieldBits
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds
variable {E D : Type} (low : E → Nat)
variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq D]
    (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)
    (digest : Codec D) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)
    (packing : Packing E) (ω : Nat → E) (node : D → D → D) (leaf : List Word → List Bool → D)
    (salt : Nat)
    [DecidableEq E] (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (pos : 0 < bits) (back : ∀ x, coin.decode (coin.encode x) = some x)

include pos width back dw in
private theorem checked_repetition (S : Constraints) (cap : List D)
    (links : Fin (2*S.regions.length) → Claim E E S)
    (r : RepetitionResponse D E E S) (c : RepetitionCoins E S) (os : Openings D)
    (fit : c.opening.Fit S)
    (pass : Plain.check lagrange skip pinned packing ω node leaf salt low S cap links r c os = true) :
    cap.length = 2^(levelAt S.m 0).cap ∧
    ((repetitionPhase coin bits digest db S).messages r).map List.length =
      (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m ∧
    ((Format.queries digest db).write os).length = answersBits db salt (schedule S.m) := by
  simp only [Plain.check_eq,checkRepetition_eq,Bool.and_eq_true] at pass
  obtain ⟨hc,ho,ha⟩ := checked_opening low coin bits width digest db dw packing ω node leaf salt
    S cap _ r.opening c.opening os fit pass.1.1
  refine ⟨hc,?_,ha⟩
  obtain ⟨ms,ds,_,_,sizes,mess,_,_⟩ := Network.front_trace coin bits pos width back S
    r.zerocheck r.lincheck r.ringSwitch c.zerocheck c.lincheck c.ringSwitch
  simp only [repetitionPhase,Phase.messages,List.map_append]
  refine congrArg₂ List.append ?_ ho
  rw [← mess,← sizes]
  simp only [List.map_map,Function.comp_def,Network.pack_length coin bits width]

include pos width back dw in
/-- Every accepted transcript has the same sequence of frame lengths at this statement. -/
theorem checked_replay (S : Constraints) (m : SessionResponse D E E S) (c : SessionCoins E S)
    (fit : c.Fit)
    (pass : Plain.replay lagrange skip pinned packing ω node leaf salt low S m c = true) :
    (sessionMessages coin bits digest db S m).map List.length = replyBits bits db salt S := by
  rw [Plain.replay_checks,Bool.and_eq_true] at pass
  have one := checked_repetition low coin bits width digest db dw packing ω node leaf salt
    lagrange skip pinned pos back S m.root
  obtain ⟨cap,a,b⟩ := one _ _ _ _ fit.1 pass.1
  obtain ⟨_,c',d⟩ := one _ _ _ _ fit.2 pass.2
  simp only [sessionMessages,sessionPhase,twicePhase,Phase.messages,List.map_append,List.map_cons,List.map_nil,
    Format.fixedList,Format.fields_eq,length_list (Format.fixed digest db) db dw]
  rw [cap,a,c',b,d]
  rfl

theorem budget_all (S : Constraints) (k : Nat) :
    budget bits db salt S ≤ k ↔ ∀ n ∈ replyBits bits db salt S, n ≤ k := by
  unfold budget
  induction replyBits bits db salt S <;> simp [*]

theorem budget_iff (S : Constraints) (ms : List (List Bool))
    (sizes : ms.map List.length = replyBits bits db salt S) (k : Nat) :
    budget bits db salt S ≤ k ↔ ∀ m ∈ ms, m.length ≤ k := by
  simp [budget_all,← sizes]

end Constructions.FlockTyped.Frame
