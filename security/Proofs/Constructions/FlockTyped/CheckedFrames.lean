module
public import Proofs.Constructions.FlockTyped.CheckedOpening
public import Proofs.Constructions.FlockTyped.FieldBits
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds
variable {E D : Type} (low : E → Nat)
variable (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)
    (digest : Codec D) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)

include dw in
theorem session_bits (salt : Nat) (S : Constraints) (m : SessionResponse D E E S)
    (cap : m.root.length = 2^(levelAt S.m 0).cap)
    (a : ((repetitionPhase coin bits digest db S).messages m.first).map List.length =
      (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m)
    (b : ((Format.queries digest db).write m.openings.1).length = answersBits db salt (schedule S.m))
    (c' : ((repetitionPhase coin bits digest db S).messages m.second).map List.length =
      (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m)
    (d : ((Format.queries digest db).write m.openings.2).length = answersBits db salt (schedule S.m)) :
    (sessionMessages coin bits digest db S m).map List.length = replyBits bits db salt S := by
  simp only [sessionMessages,sessionPhase,twicePhase,Phase.messages,List.map_append,List.map_cons,List.map_nil,
    Format.fixedList,Format.fields_eq,length_list (Format.fixed digest db) db dw]
  rw [cap,a,c',b,d]
  rfl

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq D]
    (packing : Packing E) (ω : Nat → E) (node : D → D → D) (leaf : List Word → List Bool → D)
    (salt : Nat) (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (pos : 0 < bits) (back : ∀ x, coin.decode (coin.encode x) = some x)

include pos width back dw in
theorem checked_repetition (S : Constraints) (cap : List D)
    (b : Batched E E S)
    (r : RepetitionResponse D E E S) (c : RepetitionCoins E S) (os : Openings D)
    (fit : c.opening.Fit S)
    (pass : (checkOpening ω packing.pack low node leaf salt S cap b r.opening c.opening os).2 = true) :
    cap.length = 2^(levelAt S.m 0).cap ∧
    ((repetitionPhase coin bits digest db S).messages r).map List.length =
      (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m ∧
    ((Format.queries digest db).write os).length = answersBits db salt (schedule S.m) := by
  obtain ⟨hc,ho,ha⟩ := checked_opening low coin bits width digest db dw packing ω node leaf salt
    S cap _ r.opening c.opening os fit pass
  refine ⟨hc,?_,ha⟩
  obtain ⟨ms,ds,_,_,sizes,mess,_,_⟩ := Network.front_trace coin bits pos width back S
    r.zerocheck r.lincheck r.ringSwitch c.zerocheck c.lincheck c.ringSwitch
  simp only [repetitionPhase,Phase.messages,List.map_append]
  refine congrArg₂ List.append ?_ ho
  rw [← mess,← sizes]
  simp only [List.map_map,Function.comp_def,Network.pack_length coin bits width]

variable [DecidableEq E]

include pos width back dw in
/-- Every accepted transcript has the same sequence of frame lengths at this statement. -/
theorem checked_replay (S : Constraints) (m : SessionResponse D E E S) (c : SessionCoins E S)
    (fit : c.Fit)
    (pass : Plain.replay lagrange skip pinned packing ω node leaf salt low S m c = true) :
    (sessionMessages coin bits digest db S m).map List.length = replyBits bits db salt S := by
  rw [Plain.replay_checks,Bool.and_eq_true] at pass
  simp only [Plain.check_eq,checkRepetition_eq,Bool.and_eq_true] at pass
  have one := checked_repetition low coin bits width digest db dw packing ω node leaf salt pos back S m.root
  obtain ⟨cap,a,b⟩ := one _ m.first c.first m.openings.1 fit.1 pass.1.1.1
  obtain ⟨_,c',d⟩ := one _ m.second c.second m.openings.2 fit.2 pass.2.1.1
  exact session_bits coin bits digest db dw salt S m cap a b c' d

theorem budget_all (S : Constraints) (k : Nat) :
    budget bits db salt S ≤ k ↔ ∀ n ∈ replyBits bits db salt S, n ≤ k := by
  unfold budget
  induction replyBits bits db salt S <;> simp [*]

theorem budget_iff (S : Constraints) (ms : List (List Bool))
    (sizes : ms.map List.length = replyBits bits db salt S) (k : Nat) :
    budget bits db salt S ≤ k ↔ ∀ m ∈ ms, m.length ≤ k := by
  simp [budget_all,← sizes]

end Constructions.FlockTyped.Frame
