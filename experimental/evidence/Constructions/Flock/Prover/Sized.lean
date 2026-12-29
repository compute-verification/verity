import evidence.Constructions.Flock.Prover.CommitAccepts

/-! Every deployed Merkle scheme's digests have its length, so the honest
    prover's commitment and openings pass the verifier's Merkle check with
    no hypothesis on the scheme. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local

theorem sha512_size (m : ByteArray) : (Sha512.hash m).size = 64 := by
  unfold Sha512.hash
  exact Array.size_ofFn

theorem sha256_size (m : ByteArray) : (Sha256.hash m).size = 32 := by
  unfold Sha256.hash
  exact Array.size_ofFn

theorem sized_hm96 : Sized .hm96Sha512 := ⟨fun _ _ => sha512_size _,fun _ _ => sha512_size _⟩

theorem sized_sha512 (id : String) : Sized (.sha512 id) := ⟨fun _ _ => sha512_size _,fun _ _ => sha512_size _⟩

theorem sized_sha256 (id : String) : Sized (.sha256 id) := ⟨fun _ _ => sha256_size _,fun _ _ => sha256_size _⟩

/-- **Every deployed scheme is sized.** -/
theorem sized_all (ms : MerkleScheme) (deployed : ms ∈ MerkleScheme.all) : Sized ms := by
  simp only [MerkleScheme.all,List.mem_cons,List.not_mem_nil,or_false] at deployed
  rcases deployed with rfl | rfl | rfl | rfl
  · exact sized_sha256 _
  · exact sized_sha256 _
  · exact sized_sha512 _
  · exact sized_hm96

/-- **The graphs accept at hm96-sha512**: commit, open and check, with no hypothesis on the scheme. -/
theorem merkle_accepts_hm96 (v : Verifier.Variant) {c d lanes n : Nat} (fits : c ≤ d)
    (rows : Array (Array F128)) (salts : Array ByteArray) (positions : Array Nat) (count : positions.size = n)
    (inside : ∀ j < n, positions[j]! < 2 ^ d) (wide : ∀ q < 2 ^ d, rows[q]!.size = lanes)
    (salted : ∀ q < 2 ^ d, salts[q]!.size = MerkleScheme.hm96Sha512.saltBytes)
    (x : Verifier.MerkleWire → Val (Verifier.Kind.type v)) (hp : x .positions = ⟨.indices,positions⟩)
    (hc : x .cap = ⟨.files,(committed .hm96Sha512 c d rows salts).cap⟩)
    (hr : x .rows = ⟨.rows,(openings .hm96Sha512 (committed .hm96Sha512 c d rows salts) (d - c) n positions).rows⟩)
    (hs : x .siblings = ⟨.files,(openings .hm96Sha512 (committed .hm96Sha512 c d rows salts) (d - c) n positions).siblings⟩)
    (ht : x .salts = ⟨.files,(openings .hm96Sha512 (committed .hm96Sha512 c d rows salts) (d - c) n positions).salts⟩) :
    Flow.eval (Verifier.truth v) (Verifier.merkleFlow v .hm96Sha512 c d lanes n) x = .ok Empty.elim :=
  merkle_accepts v sized_hm96 fits rows salts positions count inside wide salted x hp hc hr hs ht

end Verity.Flock.Argument.Prover
