module

public import Proofs.Constructions.FlockTyped.DeployedPrefix
public import Proofs.Constructions.FlockTyped.CommitmentCausal

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

private theorem row_roots [Inhabited (ByteDigest 64)] (S : Constraints) (sl : MaskSlot) (z : Table S)
    (r : Window F128 S sl 1536) (h : SaltIndex S → deployedLeaf.B → ByteDigest 64) (τ : Fin 2 → Word) :
    let roots := fun t => sessionRoots S (fun i => h i (sessionDigests S sl z r t i))
    roots τ = ((roots (fun _ _ => false)).1, fun j => h (.inr (.inr j)) (tauDigest (τ j))) := by
  simp only [sessionRoots, sessionDigests, Sum.elim_inr]
  refine congrArg₂ Prod.mk (congrArg (rootsFromLeaves S sizedNode) ?_) rfl
  funext i
  cases i <;> simp only [Sum.map_inl, Sum.map_inr, Sum.elim_inl, Sum.elim_inr]

variable [Inhabited (ByteDigest 64)] {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "slot" => maskSlot C s
local notation "Draw" => FitCoins (E := F128) (shape)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 (shape) (slot) 1536
local notation "Index" => SaltIndex (shape)

/-- The row hashes use no challenges, and the scalar hashes use only
the corresponding word. Refused challenges still truncate the log. -/
theorem hashed_agrees (a : Witness) (r : Tape) (h : Index → deployedLeaf.B → ByteDigest 64)
    (c c' : Draw) :
    let ds := fun k : Draw => maskedSessionDraws numberCodec 128 k.1
    let ms := fun k => preWithHashes C s least a k r (fun i => h i (preDigests C s least a k r i))
    Agrees (maskedSessionTurns shape 128) (ds c) (ds c') (ms c) (ms c') := by
  intro ds ms
  simp only [ms,preWithHashes,preDigests,releasedFrames_written,compiledMaskedResponse_eq]
  have changeRoots := fun k : Draw => row_roots (shape) (slot) (encode C s least a) r h (scalarWords packing
    (maskedResponse D commit setup (encode C · least) (maskSlot C) lagrange skip pinned packing omega
      _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s a (window r) k.1).1)
  dsimp only at changeRoots
  rw [changeRoots c, changeRoots c']
  refine agrees_take ?_ ?_
  · exact sealed_agrees numberCodec 128 digestCodec 512 lagrange skip pinned packing omega
      _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low D commit setup
      (encode C · least) (maskSlot C) deployed_codecs.long deployed_codecs.back s a (window r)
      c.1 c'.1 c.2 c'.2 (sessionRoots (shape) (fun i => h i (sessionDigests (shape) (slot)
        (encode C s least a) r (fun _ _ => false) i))).1 (fun j t => h (.inr (.inr j)) (tauDigest t))
  · intro k same
    simp only [lt_min_iff]
    exact and_congr_left' (sentBefore_agrees _ (fun t e =>
      MaskedSessionCoins.stopsAt_fixed numberCodec 128 pinned packing (slot) deployed_codecs.long
        deployed_codecs.back c.1 c'.1 c.2 c'.2 t e) k same)

end Constructions.FlockTyped.Deployed
