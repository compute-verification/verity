module

public import constructions.Flock.Prover.CommitAccepts
public import Proofs.Flock.Verifier.Hash

/-! The digests of hm96-sha512, the deployed Merkle scheme with salted leaves, have its length. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local

/-- The deployed lemma under this namespace's name. -/
abbrev sha512_size := @Sha512.hash_size

theorem sized_hm96 : Sized .hm96Sha512 := ⟨fun _ _ => Sha512.hash_size _,fun _ _ => Sha512.hash_size _⟩

end Verity.Flock.Argument.Prover
