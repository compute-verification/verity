module

public import Proofs.Flock.Claims.Deploy

/-! # SHA-512's outputs are 64 bytes -/

@[expose] public section

namespace FlockArgument

/-- SHA-512's outputs are 64 bytes. -/
theorem out64_sha512 : Claims.Out64 FlockDeploy.sha512 := fun m => by
  show (Claims.toMsg (_root_.Flock.Sha512.hash (Claims.ofMsg m))).length = 64
  have h := _root_.Flock.Sha512.hash_size (Claims.ofMsg m)
  generalize _root_.Flock.Sha512.hash (Claims.ofMsg m) = b at h ⊢
  cases b
  unfold Claims.toMsg
  rw [Array.length_toList]
  exact h

end FlockArgument
