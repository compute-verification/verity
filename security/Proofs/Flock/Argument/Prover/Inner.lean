import Proofs.Flock.Argument.Prover.Ligerito
import Proofs.Flock.Claims.Complete.Zk.Inner
import evidence.Constructions.Flock.Prover.Inner

/-!
# The inner proof is the deployed prover model's

`innerOf` (`evidence/Constructions/Flock/Prover/Inner.lean`), a pure function of the live coins, is what the deployed
model's inner prover (`FlockComplete.innerP`) returns in the pure session through SHA-512, at coins where it does not stop
(`innerStopped`).
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open FlockComplete (PS asksS)
open FlockComplete.Replay.Lg (cfOf)
open Verity.Flock.Argument.Prover

attribute [local irreducible] Sent.draw

def _root_.Verity.Flock.Argument.Prover.Pads.model (p : Pads) : FlockComplete.PadsZk := ⟨p.h, p.mu, p.padH, p.padMu, p.tauSalt⟩
def _root_.Verity.Flock.Argument.Prover.Padded.model (ic : Padded) : FlockComplete.InnerCommit := ⟨ic.ch, ic.cm, ic.salts, ic.layers, ic.root⟩

/-- **A step of the transcript monad** from `t`, `L + k` bodies sent before round `k`, returns `a` and ends at `t'`. -/
def RunsT (L : ℕ) {α : Type} (y : TMW PS α) (t : Transcript) (a : α) (t' : Transcript) : Prop :=
  ∀ l : Array Hash.Msg, l.size = L + t.k → ∃ l' : Array Hash.Msg, l'.size = L + t'.k ∧ (y.run t).go l = (.ok (a, t'), l')

section Steps
variable {L : ℕ} {α β : Type} (resp : ℕ → Hash.Msg)

theorem RunsT.bind {x : TMW PS α} {k : α → TMW PS β} {t u v : Transcript} {a : α} {b : β} (hx : RunsT L x t a u)
    (hk : RunsT L (k a) u b v) : RunsT L (x >>= k) t b v := by
  intro l hl
  obtain ⟨l₁, h₁, e₁⟩ := hx l hl
  obtain ⟨l₂, h₂, e₂⟩ := hk l₁ h₁
  exact ⟨l₂, h₂, by rw [FlockComplete.Replay.bind_go e₁]; exact e₂⟩

theorem RunsT.pure (t : Transcript) (a : α) : RunsT L (Pure.pure a : TMW PS α) t a t := fun l hl => ⟨l, hl, rfl⟩

theorem RunsT.absorb (x : TM Unit) (hx : ∀ t : Transcript, ∃ p, x t = .ok ((), { t with pending := p })) (t : Transcript) :
    RunsT L (liftTM x) t () (absorbed x t) := by
  intro l hl
  obtain ⟨p, e⟩ := hx t
  have e' : absorbed x t = { t with pending := p } := by simp only [absorbed, e]
  exact ⟨l, by rw [e']; exact hl, by rw [FlockComplete.Replay.liftTM_ok e l, e']⟩

theorem RunsT.squeeze (kind : UInt8) (n : ℕ) (t : Transcript) :
    RunsT L (FlockComplete.squeezeP (asksS resp) kind n) t (drawT (cfOf resp L) kind n t).1
      (drawT (cfOf resp L) kind n t).2 := fun l hl => squeezeP_draw (L := L) resp kind n { transcript := t } l hl

theorem RunsT.sample (t : Transcript) :
    RunsT L (FlockComplete.sampleP (asksS resp)) t ((drawT (cfOf resp L) 1 1 t).1.getD 0 0) (drawT (cfOf resp L) 1 1 t).2 :=
  (RunsT.squeeze resp 1 1 t).bind (RunsT.pure _ _)

theorem RunsT.lift (x : PS α) (a : α) (hx : ∀ l, x.go l = (.ok a, l)) (t : Transcript) :
    RunsT L (StateT.lift x : TMW PS α) t a t := by
  intro l hl
  refine ⟨l, hl, ?_⟩
  show ((x >>= fun c => Pure.pure (c, t)) : PS _).go l = _
  rw [FlockComplete.go_bind, hx l]
  rfl

theorem RunsT.ite {c : Prop} [Decidable c] {y z : TMW PS α} {t t' : Transcript} {a : α} (hc : ¬c)
    (hz : RunsT L z t a t') : RunsT L (if c then y else z) t a t' := by
  rw [ite_eq_right hc]; exact hz
end Steps

theorem tauCommitmentWith_go (tau : F128) (salt : ByteArray) (l : Array Hash.Msg) :
    (Zk.tauCommitmentWith (Hashes.ofSha512 Sha512.hash : Hashes PS) tau salt).go l = (.ok (Zk.tauCommitment tau salt), l) :=
  rfl

/-- **The inner proof is the model's.** Run in the pure session from a transcript at which `L + k` bodies have been sent,
at coins where it does not stop, the modelled inner prover returns `innerOf` and keeps `L + k` bodies sent. -/
theorem innerP_inner {L : ℕ} (resp : ℕ → Hash.Msg) (lay : Zk.PadLayout) (p : Pads) (ic : Padded) (finalC : F128)
    (cons : Array (String × Zk.Lin)) (t : Transcript) (go : innerStopped lay p finalC cons (cfOf resp L) t = false)
    (l : Array Hash.Msg) (hl : l.size = L + t.k) :
    ∃ l' : Array Hash.Msg, l'.size = L + (innerOf lay p ic finalC cons (cfOf resp L) t).2.k ∧
      ((FlockComplete.innerP (asksS resp) (Hashes.ofSha512 Sha512.hash) lay p.model ic.model finalC cons).run t).go l =
        (.ok (innerOf lay p ic finalC cons (cfOf resp L) t), l') := by
  simp only [innerStopped, Bool.or_eq_false_iff] at go
  unfold FlockComplete.innerP
  refine ((RunsT.absorb _ (fun t => ⟨_, Flock.RecAlgebra.label_eq _ t⟩) t).bind
    ((RunsT.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbF_eq _ t⟩) _).bind
    ((RunsT.sample resp _).bind ((RunsT.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind
    ((RunsT.squeeze resp 2 _ _).bind ?_))))) l hl
  dsimp only
  refine RunsT.ite (fun hc => absurd (hc.symm.trans go.1) (by decide)) ?_
  refine (RunsT.lift _ _ (tauCommitmentWith_go _ _) _).bind ((RunsT.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbBytes_eq _ t⟩) _).bind
    ((RunsT.sample resp _).bind ?_))
  refine RunsT.ite (fun hc => absurd (hc.symm.trans go.2) (by decide)) ?_
  refine (RunsT.absorb _ (fun t => ⟨_, Flock.RecAlgebra.absorbSlice_eq _ t⟩) _).bind ((RunsT.squeeze resp 2 _ _).bind ?_)
  exact RunsT.pure _ _

theorem columns_pow (p : Pads) : columns p = 2 ^ Nat.log2 (columns p) := by
  obtain ⟨k, hk⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (p.h ++ p.padH).size
  have e : columns p = 2 ^ (k + Zk.INNER_LOG_INV_RATE) := by rw [columns, hk, Nat.pow_add]
  rw [e, Nat.log2_two_pow]

/-- **The pads' commitment is the model's**, through SHA-512. -/
theorem innerCommitP_eq (p : Pads) (salt : ℕ → ByteArray) :
    FlockComplete.innerCommitP (Hashes.ofSha512 Sha512.hash : Hashes V) p.model salt = .ok (padsCommitted p salt).model := by
  unfold FlockComplete.innerCommitP
  simp only [Pads.model, Hm96.Default512.leafWith, Hashes.ofSha512, MerkleOps.hm96With, pure_bind]
  simp only [Array.mapM_pure, pure_bind]
  have hp := columns_pow p
  unfold columns at hp
  rw [Verity.Local.forIn_steps (m := Except String) _ _
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) => pure (ForInStep.yield
        (s.1.push ((Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!)),
        (Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!))))
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) =>
        pure (s.1.push ((Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!)),
        (Array.range (s.2.size / 2)).map fun i => Sha512.hash (s.2[2 * i]! ++ s.2[2 * i + 1]!))) (fun _ _ => rfl),
    Verity.Local.steps_pure]
  erw [layers_model .hm96Sha512 _ _ (by simp only [Array.size_map, Array.size_range]; exact hp) _ le_rfl]
  rfl

end FlockArgument.Prover
