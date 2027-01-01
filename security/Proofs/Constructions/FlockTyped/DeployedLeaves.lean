module

public import Proofs.Constructions.FlockTyped.FrontCommitments
public import Proofs.Constructions.FlockTyped.DeployedField
public import Proofs.Constructions.FlockTyped.MaskedParameters
public import Proofs.Constructions.FlockTyped.ZkTable
public import Proofs.Flock.Soundness.ZK.XorBytes

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Claims.ZKMal (XorBytes)
open _root_.Flock
open _root_.Flock.Hm96.Default512
open scoped ENNReal

def digestBytes (x : ByteArray) : XorBytes := fun i => x.get! i.val

def maskedLeaf (p : XorBytes × ByteArray) : ByteDigest 64 :=
  ⟨treeLeaf (ByteArray.mk (Array.ofFn (n := 64) (fun i => p.1 i)) ++ p.2), sha512_size _⟩

/-- The deployed implementation combines the digest with the salt mask
by bytewise XOR, then binds the salt hash in the same leaf. -/
theorem leaf_bytes (x s : ByteArray) :
    leaf x s = (maskedLeaf (digestBytes x + digestBytes (mask s), Sha512.hash (saltPrefix ++ s))).1 := by
  have bytes : ((Array.range 64).map fun i => x.get! i ^^^ (mask s).get! i) =
      Array.ofFn (n := 64) (fun i => (digestBytes x + digestBytes (mask s) : XorBytes) i) := by
    apply Array.ext
    · simp
    · intro i hi hj
      rw [Array.getElem_map, Array.getElem_range, Array.getElem_ofFn]
      rfl
  unfold leaf commitString
  simp only [bytes]
  rfl

def deployedLeaf : Hm96Leaf sizedLeaf 1536 where
  B := XorBytes
  C := ByteArray
  decidable := inferInstanceAs (DecidableEq (Fin 64 → UInt8))
  My y := digestBytes (mask (saltOf y.bits))
  cs y := Sha512.hash (saltPrefix ++ saltOf y.bits)
  H := maskedLeaf
  dig row := digestBytes (Sha512.hash (MerkleScheme.rowBytes (row.map packing.pack).toArray))
  leaf_eq row y := Subtype.ext (leaf_bytes (Sha512.hash (MerkleScheme.rowBytes (row.map packing.pack).toArray)) (saltOf y.bits))

def tauDigest (w : Word) : deployedLeaf.B :=
  digestBytes (Sha512.hash (Zk.TAU_TAG ++ (packing.pack w).toBytes))

theorem sizedTau_eq (w : Word) (y : SaltBits 1536) :
    sizedTau w y.bits = deployedLeaf.H (tauDigest w + deployedLeaf.My y, deployedLeaf.cs y) :=
  Subtype.ext (leaf_bytes (Sha512.hash (Zk.TAU_TAG ++ (packing.pack w).toBytes)) (saltOf y.bits))

theorem sizedLeaf_hides {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding deployedLeaf.My deployedLeaf.cs δ) :
    LeafHides sizedLeaf 1536 δ := ⟨deployedLeaf, hide⟩

variable (S : Constraints) (sl : MaskSlot)
local notation "Tape" => Window F128 S sl 1536

/-- Digests in the order of the salt tape. The two scalars can depend
on the challenges, while rows are fixed before the first challenge. -/
def sessionDigests (w : Table S) (r : Tape) (τ : Fin 2 → Word) : SaltIndex S → deployedLeaf.B :=
  let rows := commitmentRows S sl 1536 omega Zk.PAD_C packing.pack packing.bit innerPoint w r
  Sum.elim (fun i => deployedLeaf.dig (rows (.inl i))) (Sum.elim
    (fun ri => deployedLeaf.dig (rows (.inr ri))) (fun j => tauDigest (τ j)))

variable [Inhabited (ByteDigest 64)]

def sessionRoots (hashes : SaltIndex S → ByteDigest 64) :=
  (rootsFromLeaves S sizedNode (fun i => hashes (Sum.map id Sum.inl i)),
    fun j => hashes (.inr (.inr j)))

theorem sessionRoots_eq (w : Table S) (r : Tape) (τ : Fin 2 → Word) (s : SaltIndex S → SaltBits 1536) :
    let t := replaceSalts S sl 1536 r s
    (frontRoots S sl 1536 sizedNode sizedLeaf omega Zk.PAD_C packing.pack packing.bit innerPoint w t,
      fun j => sizedTau (τ j) ((window t).pads j).tauSalt) =
    sessionRoots S (fun i => deployedLeaf.H
      (sessionDigests S sl w r τ i + deployedLeaf.My (s i), deployedLeaf.cs (s i))) := by
  dsimp only
  rw [frontRoots_replace]
  unfold sessionRoots
  apply congrArg₂ Prod.mk
  · apply congrArg (rootsFromLeaves S sizedNode)
    funext i
    cases i <;> simp only [sessionDigests, Sum.map_inl, Sum.map_inr, id_eq, Sum.elim_inl, Sum.elim_inr, deployedLeaf.leaf_eq]
  · funext j
    simp only [window, replaceSalts, PadsWindow.pads, ofFn_bitsEquiv, sizedTau_eq, sessionDigests, Sum.elim_inr]

end Constructions.FlockTyped.Deployed
