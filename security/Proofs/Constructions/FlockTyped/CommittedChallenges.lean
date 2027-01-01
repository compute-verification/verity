module

public import Proofs.Constructions.FlockTyped.Live
public import Proofs.Flock.Claims.ZK.GKExp

/-! From a fixed challenge transcript to the committed-challenge protocol.
The verifier may stop or give an invalid opening after any prefix. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
open scoped ENNReal

private theorem eventPr {T V : Type} [Fintype T] [Nonempty T] (f : T → V) (E : V → Prop) :
    Claims.Pr (fun t => E (f t)) =
      (((PMF.uniformOfFintype T).map f).toOuterMeasure {v | E v}).toReal := by
  classical
  rw [PMF.toOuterMeasure_map_apply, PMF.toOuterMeasure_uniformOfFintype_apply,
    ENNReal.toReal_div, ENNReal.toReal_natCast, ENNReal.toReal_natCast, Fintype.card_subtype]
  rfl

private theorem eventBound {T U V : Type} [Fintype T] [Nonempty T] [Fintype U] [Nonempty U]
    {f : T → V} {g : U → V} {ε : ℝ≥0∞} (finite : ε ≠ ⊤)
    (h : StatClose ε ((PMF.uniformOfFintype T).map f) ((PMF.uniformOfFintype U).map g)) (E : V → Prop) :
    |Claims.Pr (fun t => E (f t)) - Claims.Pr (fun u => E (g u))| ≤ ε.toReal := by
  rw [eventPr f E, eventPr g E, abs_sub_le_iff]
  have side (p q : PMF V) (h : p.toOuterMeasure {v | E v} ≤ q.toOuterMeasure {v | E v} + ε) :
      (p.toOuterMeasure {v | E v}).toReal - (q.toOuterMeasure {v | E v}).toReal ≤ ε.toReal := by
    have hq := ne_top_of_le_ne_top ENNReal.one_ne_top (toOuterMeasure_le_one q {v | E v})
    rw [sub_le_iff_le_add, add_comm, ← ENNReal.toReal_add hq finite]
    exact ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨hq,finite⟩) h
  exact ⟨side _ _ (h _).1,side _ _ (h _).2⟩

private theorem at_fixed {I V : Type} (c : I) (bad : I → Bool) (ok : bad c = false)
    (p q : I → PMF V) (ε : ℝ≥0∞)
    (h : StatClose (ε + (PMF.pure c).toOuterMeasure {i | bad i})
      ((PMF.pure c).bind fun i => (p i).map (Prod.mk i))
      ((PMF.pure c).bind fun i => (q i).map (Prod.mk i))) :
    StatClose ε (p c) (q c) := by
  classical
  rw [PMF.pure_bind, PMF.pure_bind, PMF.toOuterMeasure_pure_apply, ite_eq_right (show c ∉ {i | bad i} from Bool.eq_false_iff.mp ok), add_zero] at h
  · have e := h.map Prod.snd
    rw [PMF.map_comp, PMF.map_comp] at e
    change StatClose ε ((p c).map id) ((q c).map id) at e
    simpa only [PMF.map_id] using e

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => FitCoins (E := F128) (constraints C s least)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Log" => List (Party × Message)
local notation "repair" => trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back
  pinned packing (maskSlot C s)

noncomputable def realLog (a : Witness) (c : Draw) : PMF Log :=
  (PMF.uniformOfFintype (Window F128 shape (maskSlot C s) 1536)).map
    (maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a c)

noncomputable def simulatedLog (refs : List (Draw)) (c : Draw) : PMF Log :=
  (simulated lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
    1536 innerPoint low D commit setup (maskSlot C) s ((),repair refs c)).map
      (renderTranscript numberCodec 128 digestCodec 512 pinned packing (maskSlot C s) c.1)

noncomputable def logError (δ : ℝ≥0∞) : ℝ≥0∞ := 2 * (2 ^ 40 + 2 * 2 ^ 13 : ℕ) * δ

theorem fixed_log_simulation {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s) (refs : List (Draw)) (c : Draw)
    (live : (repair refs c).1.stops packing pinned (maskSlot C s) = false)
    (a : Witness) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    StatClose (logError δ) (realLog C s least a c) (simulatedLog C s least refs c) := by
  refine at_fixed c (fun i => (repair refs i).1.stops packing pinned (maskSlot C s)) live
    (realLog C s least a) (simulatedLog C s least refs) (logError δ) ?_
  exact masked_transcript_simulation sizedNode sizedLeaf sizedTau 1536 low C least hide s cov
    numberCodec 128 digestCodec 512 deployed_codecs (PMF.pure c) refs a rel

open Claims (Msg ZKmalR SimCost)
open Claims.ZKMal (Proto)

def atStatement (x : Msg) : Claims.Rel (Witness) :=
  fun y a => y = x ∧ Relation D RowOp.eval commit s.toCircuitStatement a

/-- The same public conversion to prover messages works for every opening
and for the simulator. Completion is required for each challenge vector. -/
def RendersLogs (G : Proto (Witness)) (H : Msg → Msg) (x : Msg) (refs : List (Draw)) : Prop :=
  ∀ (ν : G.Nonce) (cs : Fin (G.K x) → G.Coin),
    ∃ (c : Draw) (render : Log → List Msg),
      (repair refs c).1.stops packing pinned (maskSlot C s) = false ∧
      (∀ a, Relation D RowOp.eval commit s.toCircuitStatement a →
        (PMF.uniformOfFintype G.Rand).map (fun r => G.realVec H x a ν r cs) =
          (realLog C s least a c).map render) ∧
      (PMF.uniformOfFintype (G.SimRand x)).map (fun u => ((G.sim x ν cs u).eval H).1) =
        (simulatedLog C s least refs c).map render

/-- The committed protocol against an arbitrary verifier with auxiliary state.
The fork term in ZKmalR charges inconsistent openings. SimCost counts
expected oracle calls. Prefix hiding is a separate adaptive hypothesis. -/
theorem malicious_simulation {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s) (finite : logError δ ≠ ⊤)
    (G : Proto (Witness)) (H : Msg → Msg) (x : Msg) (refs : List (Draw))
    (logs : RendersLogs C s least G H x refs) (δA : Msg → ℝ)
    (hPrefix : G.PrefixHides H (atStatement s x) δA) (binding : G.Binding H) (t : ℕ) (ht : 0 < t) :
    ZKmalR H G.k G.prover (atStatement s x) (G.simulatorE t (t * 3 ^ t))
      (fun y => 4 * δA y + 4 * t * (logError δ).toReal + 2 * (1 / 3) ^ t) (fun _ => 4 * t * 3 ^ t) ∧
    ∀ cChk cMsg cSim, G.CostLe H cChk cMsg cSim →
      SimCost H (G.simulatorE t (t * 3 ^ t)) fun y => (1 + 5 * t) * G.runBound cChk cMsg cSim y := by
  refine ⟨G.gkE_zk_pow H _ t ht δA (fun _ => (logError δ).toReal) hPrefix ?_
    (fun _ => ENNReal.toReal_nonneg) binding, fun _ _ _ hc => G.gkE_costExp H t _ _ _ _ hc⟩
  rintro y a ⟨rfl, rel⟩ ν cs E
  obtain ⟨c, render, live, real, sim⟩ := logs ν cs
  refine eventBound finite ?_ E
  rw [real a rel, sim]
  exact (fixed_log_simulation C s least hide cov refs c live a rel).map render

end Constructions.FlockTyped.Deployed
