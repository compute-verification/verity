module

public import Proofs.Core.Interaction
public import Proofs.Flock.Claims.Bits
public import Proofs.Flock.Claims.ERepCost

/-! Transfer either Flock record's knowledge bound to an execution.
Every reset must expose the same messages and decision for the same challenges.
The record still supplies the relation, call logs and decoding rule. -/

@[expose] public section
set_option autoImplicit false
namespace Claims.Flock
open Verity.Security (KnowledgeSound)

variable {Coin Col T : Type} [Fintype Coin] [Nonempty Coin] [Inhabited Coin]
    [DecidableEq Col] [Zero Col] {H : Msg → Msg} {D : Deploy Coin Col T}

universe u

/-- The decoded witness can be transported separately with `KnowledgeSound.map`.
The call bound covers both parties, including any cost of representing the peer. -/
theorem Bits.replay (bits : Bits H D) (x : Msg) (b : ℝ)
    (enough : b ≤ lamOf (κ D x) (γ D x))
    (decoder : List (ℕ × Col) → List T) (within : ListWithin D.len D.enc D.θ decoder)
    {Peer : Type u} {Log : Type} (model : Peer → Prover Unit)
    (play : Peer → (Fin (D.V.k x) → Coin) → Log)
    (read : Log → Seen)
    (same : ∀ p r, read (play p r) = (run H (model p) D.V x () r).seen) :
    let recover := extractWaits H D.V D.waits D.k D.cap (fun v => [D.cols v])
      (assemble D.parse D.table decoder D.read) (check D.parse) x
    KnowledgeSound (Statement := Unit) (fun _ => R D.parse x) id (fun p r _ => play p r)
      (fun _ t => (read t).out = .acc)
      (fun E => E = fun _ ρ => (recover ρ).comap read)
      (fun p _ bad => ∀ t : ℕ, 1 ≤ t →
        (∀ r, let tr := run H (model p) D.V x () r
              tr.pLog.length + tr.vLog.length ≤ t) →
        (∀ hk : 0 < D.V.k x, StrictBirthday H (B H D.V (model p) x hk)) →
        Pr (fun u : Unit × _ => bad u.2) ≤ t * (2 : ℝ) ^ (-b)) := by
  intro recover
  refine ⟨_, rfl, fun p _ t ht calls birthday => ?_⟩
  have bound := bits decoder within x Unit (model p) t ht (fun _ => calls) birthday
  unfold E at bound
  rw [extractWaits_bad] at bound
  simp only [Verity.Security.Extractor.extract_comap, same, recover]
  exact bound.trans (mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) (neg_le_neg enough)) (Nat.cast_nonneg t))

end Claims.Flock

/-- Even when run unconditionally, the extractor never makes more than
one query per seed entry. Only accepted executions get the old mean bound
when averaged together with the zero work on rejected executions. -/
theorem Claims.extractWaits_reruns_le {Coin W Op : Type} [Fintype Coin] [Nonempty Coin] [Inhabited Coin]
    (H : Claims.Msg → Claims.Msg) (V : Claims.Verifier Coin) (m k K : Claims.Msg → ℕ)
    (opens : Claims.Seen → List Op) (assemble : Claims.Msg → List Op → Option W)
    (check : Claims.Msg → W → Bool) (x : Claims.Msg)
    (ρ : Fin (m x) → Fin (K x) → Fin (V.k x) → Coin)
    (play : (Fin (V.k x) → Coin) → Claims.Transcript) :
    ((Claims.extractWaits H V m k K opens assemble check x ρ).reruns fun c => (play c).seen) ≤
      m x * K x := by
  unfold Claims.extractWaits
  rw [(Claims.RP.toExtractor_eval H play _).2]
  refine (Claims.firstWait_runs_le H _ _ _ _ _ _).trans (le_of_eq ?_)
  simp [List.map_map, Function.comp_def, List.sum_replicate]
