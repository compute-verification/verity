module

public import Proofs.Core.Interaction
public import Proofs.Flock.Claims.Bits
public import Proofs.Flock.Claims.ERepCost
import Proofs.Flock.Claims.Prob

/-! Transfer either Flock record's knowledge bound to an execution.
Every reset must agree on acceptance and on what accepted runs open.
The record still supplies the relation, call logs and decoding rule. -/

@[expose] public section
set_option autoImplicit false
namespace Claims

variable {C W Op : Type} (H : Msg → Msg)
    (V : Verifier C) (m k K : Msg → ℕ) (opens : Seen → List Op)
    (assemble : Msg → List Op → Option W) (check : Msg → W → Bool) (x : Msg)
    (ρ : Fin (m x) → Fin (K x) → Fin (V.k x) → C)

local notation "recover" => extractWaits H V m k K opens assemble check x ρ

/-- Both the witness and the rerun count are independent of rejected replies
and of information outside the accepted openings. -/
theorem extractWaits_congr (left right : (Fin (V.k x) → C) → Seen)
    (same : ∀ r, ((left r).out = .acc ↔ (right r).out = .acc) ∧
      ((left r).out = .acc → opens (left r) = opens (right r))) :
    (recover).extract left = (recover).extract right ∧
    (recover).reruns left = (recover).reruns right := by
  let log := fun v : Seen => Transcript.mk v.msgs [] [] v.out
  unfold extractWaits
  have eq := firstWait_congr H (log ∘ left) (log ∘ right) opens opens (k x)
    (assemble x) (check x) same
    ((List.finRange (m x)).map fun i => (List.finRange (K x)).map (ρ i))
  have view (play : (Fin (V.k x) → C) → Seen) : (fun c => ((log ∘ play) c).seen) = play := rfl
  have eval := fun play => RP.toExtractor_eval (C := Fin (V.k x) → C) (W := W) H (log ∘ play)
  simp only [view] at eval
  rw [(eval left _).1, (eval right _).1, (eval left _).2, (eval right _).2]
  exact eq

/-- Even when run unconditionally, the extractor never makes more than
one query per seed entry. Only accepted executions get the old mean bound
when averaged together with the zero work on rejected executions. -/
theorem extractWaits_reruns_le (play : (Fin (V.k x) → C) → Seen) :
    (recover).reruns play ≤ m x * K x := by
  let log := fun r => Transcript.mk (play r).msgs [] [] (play r).out
  unfold extractWaits
  refine le_trans (le_of_eq (RP.toExtractor_eval H log _).2) ?_
  refine (firstWait_runs_le H _ _ _ _ _ _).trans (le_of_eq ?_)
  simp [List.map_map, Function.comp_def, List.sum_replicate]

end Claims

namespace Claims.Flock
open Verity.Security (KnowledgeSound)

variable {Coin Col T : Type} [Fintype Coin] [Nonempty Coin] [Inhabited Coin]
    [DecidableEq Col] [Zero Col] {H : Msg → Msg} {D : Deploy Coin Col T}

universe u

/-- The live check need only imply acceptance of the record. The extractor,
which knows the full challenge vector it drew, must recover the record verdict
on every rerun and the columns on accepted reruns. Its queries to the peer
are just the transmitted bits. The probability uses the image of the old draws.
The call bound includes both parties and any cost of representing the peer. -/
theorem Bits.replay (bits : Bits H D) (x : Msg) (b : ℝ)
    (enough : b ≤ lamOf (κ D x) (γ D x))
    (decoder : List (ℕ × Col) → List T) (within : ListWithin D.len D.enc D.θ decoder)
    {Peer : Type u} {Tape Log : Type} (model : Peer → Prover Unit)
    (send : (Fin (D.V.k x) → Coin) → Tape) (play : Peer → Tape → Log) (passes : Log → Prop)
    (read : (Fin (D.V.k x) → Coin) → Log → Seen)
    (accept : ∀ p r, passes (play p (send r)) → (run H (model p) D.V x () r).out = .acc)
    (verdict : ∀ p r, (read r (play p (send r))).out = .acc ↔ (run H (model p) D.V x () r).out = .acc)
    (columns : ∀ p r, (read r (play p (send r))).out = .acc →
      D.cols (read r (play p (send r))) = D.cols (run H (model p) D.V x () r).seen) :
    let recover := extractWaits H D.V D.waits D.k D.cap (fun v => [D.cols v])
      (assemble D.parse D.table decoder D.read) (check D.parse) x
    KnowledgeSound (Statement := Unit) (fun _ => R D.parse x) id (fun p r _ => play p r)
      (fun _ => passes)
      (fun E => E = fun _ ρ => (recover ρ).mapQueries send read)
      (fun p _ bad => ∀ t : ℕ, 1 ≤ t →
        (∀ r, let tr := run H (model p) D.V x () r
              tr.pLog.length + tr.vLog.length ≤ t) →
        (∀ hk : 0 < D.V.k x, StrictBirthday H (B H D.V (model p) x hk)) →
        Pr (fun u : Unit × (Fin (D.V.k x) → Coin) × _ => bad (send u.2.1, u.2.2)) ≤ t * (2 : ℝ) ^ (-b)) := by
  intro extract
  refine ⟨_, rfl, fun p _ t ht calls birthday => ?_⟩
  have bound := bits decoder within x Unit (model p) t ht (fun _ => calls) birthday
  unfold E at bound
  rw [extractWaits_bad] at bound
  have eq (seed) := (extractWaits_congr H D.V D.waits D.k D.cap (fun v => [D.cols v])
    (assemble D.parse D.table decoder D.read) (check D.parse) x seed
    (fun c => read c (play p (send c))) (fun c => (run H (model p) D.V x () c).seen)
    (fun c => ⟨verdict p c, fun ok => congrArg List.singleton (columns p c ok)⟩)).1
  refine le_trans ?_ (bound.trans (mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le (by norm_num) (neg_le_neg enough)) (Nat.cast_nonneg t)))
  apply Pr_mono
  rintro ⟨⟨⟩,r,seed⟩ ⟨ok,bad⟩
  refine ⟨accept p r ok, ?_⟩
  have same := (Verity.Security.Extractor.mapQueries_run (play p) send read (extract seed)).1
  exact fun ⟨w, hw, rel⟩ => bad ⟨w, same.trans ((eq seed).trans hw), rel⟩

end Claims.Flock
