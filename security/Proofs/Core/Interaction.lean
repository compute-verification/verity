module

public import Proofs.Core.Game.StatClose
public import Proofs.Core.Game.Tape
public import security.Proofs.Argument

/-! Core’s completeness, knowledge and privacy predicates at the interaction model.

The interaction model permits a replay of the judged challenges. Core's extractor
only sees its own seed. For repeated extraction the replay just checks the verdict.
On the event knowledge soundness bounds, that check has already passed. -/

@[expose] public section
set_option autoImplicit false
namespace Claims
open Verity.Security (KnowledgeSound)

variable {C W : Type}

/-- Keep the adaptive reruns and supply the fixed public hash locally. Core observes
the messages and decision. The original evaluation still accounts for hash calls. -/
def RP.toExtractor (H : Msg → Msg) : RP C (Option W) → Verity.Security.Extractor C Seen W
  | .ret a => .output a
  | .hash q next => (next (H q)).toExtractor H
  | .rerun c next => .rerun c fun v => (next v).toExtractor H

theorem RP.toExtractor_eval (H : Msg → Msg) (play : C → Transcript) (p : RP C (Option W)) :
    (p.toExtractor H).extract (fun c => (play c).seen) = (p.eval H play).1 ∧
    (p.toExtractor H).reruns (fun c => (play c).seen) = (p.eval H play).2.2 := by
  induction p with
  | ret => exact ⟨rfl, rfl⟩
  | hash q _ ih => exact ih (H q)
  | rerun c _ ih =>
    obtain ⟨out, count⟩ := ih (play c).seen
    exact ⟨out, congrArg Nat.succ count⟩

variable {Op : Type} [Fintype C] [Nonempty C] [Inhabited C]
  (H : Msg → Msg) (V : Verifier C) (m k K : Msg → ℕ)
  (opens : Seen → List Op) (assemble : Msg → List Op → Option W) (check : Msg → W → Bool)
  (x : Msg)

local notation "old" => ERep V m k K opens assemble check
local notation "challenges" => Fin (V.k x) → C
local notation "seed" => Fin (m x) → Fin (K x) → (challenges)

/-- Make only the waits on fresh challenges. No access to the judged transcript. -/
def extractWaits (ρ : seed) : Verity.Security.Extractor (challenges) Seen W :=
  (firstWait (k x) opens (assemble x) (check x)
    ((List.finRange (m x)).map fun i => (List.finRange (K x)).map (ρ i))).toExtractor H

local notation "waits" => extractWaits H V m k K opens assemble check x

/-- Pointwise equality on acceptance, for every fixed prover tape. -/
theorem extractWaits_on_accept {Ω : Type} (P : Prover Ω) (ω : Ω) (r : challenges) (ρ : seed)
    (ok : (run H P V x ω r).out = .acc) :
    let play := fun c => (run H P V x ω c).seen
    let result := (old).eval H P x ω r ρ
    (waits ρ).extract play = result.1 ∧ (waits ρ).reruns play + 1 = result.2.2 := by
  have h := RP.toExtractor_eval H (run H P V x ω)
    (firstWait (k x) opens (assemble x) (check x)
      ((List.finRange (m x)).map fun i => (List.finRange (K x)).map (ρ i)))
  simp only [Extractor.eval, ERep, RP.eval, Transcript.seen, ok, ↓reduceIte]
  exact ⟨h.1, congrArg Nat.succ h.2⟩

/-- The event agrees even for randomized provers. The same tape answers every rerun.
Rejection does not contribute, regardless of what the new extractor returns. -/
theorem extractWaits_bad (R : Rel W) {Ω : Type} [Fintype Ω] (P : Prover Ω) :
    PrBad H V R (old) x P =
      Pr (fun u : Ω × (challenges) × (seed) =>
        let play := fun c => (run H P V x u.1 c).seen
        (play u.2.1).out = .acc ∧
          ¬∃ w, (waits u.2.2).extract play = some w ∧ R x w) := by
  unfold PrBad
  apply congrArg Pr
  funext u
  apply propext
  refine and_congr_right fun ok => ?_
  rw [(extractWaits_on_accept H V m k K opens assemble check x P u.1 u.2.1 u.2.2 ok).1]
  cases (old).eval H P x u.1 u.2.1 u.2.2 with
  | mk out n => cases out <;> simp [Rel.ext]

/-- One extractor for all deterministic peers. This form can be transported by
`KnowledgeSound.execution`. The collision term still uses both parties' hash logs. -/
theorem KS.extractWaits {R : Rel W} {κ γ : Msg → ℝ}
    (h : KS H V R (old) κ γ) :
    KnowledgeSound (Statement := Unit) (Prover := Prover Unit)
      (fun _ => R x) id (fun P r _ => (run H P V x () r).seen)
      (fun _ t => t.out = .acc)
      (fun E => E = fun _ => waits)
      (fun P _ bad => Pr (fun u : Unit × (challenges) × (seed) => bad u.2) ≤
        κ x + Real.sqrt (γ x * PrB H V P x)) := by
  refine ⟨_, rfl, fun P _ => ?_⟩
  have bound := h x Unit P
  rw [extractWaits_bad] at bound
  exact bound

/-- Expected cost transfers when extraction is charged on accepted executions.
The ungated program can consume every trial against a peer that always rejects. -/
theorem ERepCost.extractWaits (h : ERepCost H V m k K opens assemble check)
    {Ω : Type} (P : Prover Ω) (ω : Ω) :
    Ex (fun u : (challenges) × (seed) =>
      if (run H P V x ω u.1).out = .acc then
        (((waits u.2).reruns (fun c => (run H P V x ω c).seen) + 1 : ℕ) : ℝ)
      else 1) ≤ 1 + (m x : ℝ) * k x := by
  apply le_trans (le_of_eq ?_) (h.2 x Ω P ω)
  apply congrArg Ex
  funext u
  split
  · rename_i ok
    exact congrArg Nat.cast (extractWaits_on_accept H V m k K opens assemble check x P ω u.1 u.2 ok).2
  · rename_i no
    simp [Extractor.eval, ERep, RP.eval, Transcript.seen, no]


omit [Nonempty C] in
/-- At a statement in scope, keep completeness at every honest tape. -/
theorem Complete.atStatement {Ω : Type} [Nonempty Ω] {P : W → Prover Ω}
    {R : Rel W} {scope : Msg → Prop} {δ : Msg → ℝ}
    (h : Complete H V P R scope δ) (hash : Out64 H) (served : scope x) :
    Verity.Security.Complete (Statement := Unit) (fun _ => R x)
      (fun _ w ω => (P w, ω)) id (fun p r _ => (run H p.1 V x p.2 r).seen)
      (fun _ t => t.out = .acc)
      (fun _ _ bad => ∀ ω, 1 - δ x ≤ Pr fun r => ¬bad (ω, r)) := by
  intro _ w hw ω
  simp only [not_not]
  exact h hash x w served hw ω

open Verity (StatClose)
open scoped ENNReal

/-- A single transcript simulator across supported witnesses, with the auditor's prior
sampled once. The observation may include that state and any stopping rule computed
from state and messages. The averaged fork term stays explicit. -/
theorem ZKmalR.observations {N Ω Θ A View : Type}
    [Fintype N] [Nonempty N] [Fintype Ω] [Nonempty Ω]
    {rounds : Msg → ℕ} {P : W → Prover (N × Ω)} {R : Rel W}
    {S : Simulator} {ε γ : Msg → ℝ}
    (h : ZKmalR H rounds P R S ε γ)
    (auditor : A → VStar Θ) (prior : A → PMF Θ) (observe : A → Θ → List (Msg × Out) → View)
    (lengths : ∀ a, (auditor a).k x = rounds x)
    (δ : ℝ≥0∞) (bound : ∀ a w, R x w →
      (∑' θ, prior a θ * ENNReal.ofReal (ε x + γ x * (Fork H (P w) (auditor a) θ x).Pr H)) ≤ δ)
    (efficient : PMF View → Prop)
    (cost : ∀ a, efficient ((prior a).bind fun θ =>
      (PMF.uniformOfFintype (S.C x)).map fun c => observe a θ (S.out H (auditor a) θ x c))) :
    Verity.Security.Private
      (fun a w => (prior a).bind fun θ => (PMF.uniformOfFintype (N × Ω)).map fun ω =>
        observe a θ (runStar H (P w) (auditor a) x ω θ).msgs)
      (R x) efficient (StatClose δ) := by
  intro a
  refine ⟨_, cost a, fun w hw => ?_⟩
  refine StatClose.mono (StatClose.bind_mean (prior a) _ ?_) (bound a w hw)
  intro θ
  apply StatClose.of_prCoin
  intro E
  have gap := abs_le.mp (h x w hw Θ (auditor a) θ (lengths a) (fun t => E (observe a θ t)))
  rw [Verity.Game.prCoin_eq_ofReal_pr, Verity.Game.prCoin_eq_ofReal_pr]
  constructor
  · exact (ENNReal.ofReal_le_ofReal (sub_le_iff_le_add'.mp gap.2)).trans ENNReal.ofReal_add_le
  · have back := neg_le.mp gap.1
    rw [neg_sub] at back
    exact (ENNReal.ofReal_le_ofReal (sub_le_iff_le_add'.mp back)).trans ENNReal.ofReal_add_le

end Claims
