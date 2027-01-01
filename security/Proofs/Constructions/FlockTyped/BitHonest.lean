module

public import Proofs.Constructions.FlockTyped.BitPrefix
public import Proofs.Constructions.FlockTyped.BitSound
public import Proofs.Constructions.FlockTyped.HonestLaw
public import Proofs.Constructions.FlockTyped.OpeningLengths

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

-- Keep the native digest default independent of legacy verifier imports.
attribute [local instance] instInhabitedByteDigest

open Format in
/-- The deployed variable-length opening can cross an ordinary typed
endpoint boundary. The limit applies separately to each incoming opening. -/
theorem transmit_queries {L A : Type} [DecidableEq L] {l : L} {limit : Nat}
    {p : Endpoint L (List (Queried (ByteDigest 64))) A}
    {t : List (Endpoint.Delivery L (List (Queried (ByteDigest 64))))} {a : A}
    (run : Endpoint.Follows l p t a)
    (fits : ∀ s x, ⟨s,l,x⟩ ∈ t → ((queries digestCodec 512).write x).length ≤ limit) :
    Endpoint.Follows l (p.transmit (queries digestCodec 512).write fun s =>
      Frame.receiveChecked s limit queryChecks.test >>= fun m =>
        .done (m.bind (queries digestCodec 512).codec.decode))
      (t.flatMap (Endpoint.Delivery.expand (queries digestCodec 512).write)) (some a) := by
  refine queryChecks.transmit (stable_queries digestCodec 512) run ?_
  intro s x mem
  refine ⟨fits s x mem,?_⟩
  have h := reads_queries digestCodec 512
    (reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) x []
  simpa only [Draws.next,StateT.run,List.append_nil] using h

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape
local notation "honest" => session (D := D) (commit := commit) (constraints := setup) (encode := (encode C · least))
  (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := omega) (node := sizedNode) (leaf := sizedLeaf) (saltBits := 1536) (low := low) s

/-- Only the public statement, opening and prover tape are needed to
start. The widths of incoming challenges are known before their values. -/
def honestBits (a : Opening D (Blind := Bits blindBits)) (tape : List Bool) :=
  let reply := honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
  Endpoint.sendFrames ((phase).peer reply) (drawWidths (phase).turns)

/-- The budget must cover each individual honest reply, including the
two variable-length openings. It need not cover their concatenation. -/
theorem bitReplies_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    Phase.bitReplies (phase).turns ((phase).frames limit) (honestBits C s least a tape) ((phase).draws c) =
      some ((phase).messages (honest a tape c)) := by
  let reply := honestReply numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape
  have b := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    False nofun shape
  have f := (sessionPhase_fits numberCodec 128 digestCodec 512 shape c).mpr fit
  obtain ⟨run,parts⟩ := honest_messages numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c deployed_codecs fit
  have shaped := session_shaped numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c fit
  have backs := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) shape
  exact (phase).bitReplies_peer limit reply c (honest a tape c)
    (.inr (session_last shape 128)) (sessionPhase_stable ..) b backs f shaped run parts fits

theorem exchangeBits_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    (phase).exchangeBits limit (honestBits C s least a tape) c =
      some (honest a tape c) := by
  rw [Phase.exchangeBits,bitReplies_honest C s least limit a tape c fit fits,Option.bind_some]
  have shaped := session_shaped numberCodec 128 digestCodec 512 D commit setup (encode C · least)
    lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s a tape c fit
  have backs := sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back
    True (fun _ => reads_number digestCodec 512 deployed_codecs.longDigest deployed_codecs.backDigest) shape
  exact ((phase).replied backs _ shaped).all

/-- A finite list of replies always fits some larger limit. This is used
only to compare runs. The deployed limit is computed from the statement. -/
theorem exists_frame_limit (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) :
    ∃ n ≥ limit, ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape
      (honest a tape c), m.length ≤ n := by
  generalize sessionMessages _ _ _ _ _ _ = ms
  exact ⟨max limit (ms.toFinset.sup List.length),le_max_left ..,
    fun m h => le_trans (Finset.le_sup (f := List.length) (List.mem_toFinset.mpr h)) (le_max_right ..)⟩

/-- Every bit in Core's log is accounted for by one challenge or one
reply, in order. This includes both sets of authentication paths. -/
theorem honest_bit_log (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit) :
    (Endpoint.connect verifier prover (bitVerifier C s least limit c) (honestBits C s least a tape)).1 =
      Phase.frameLog limit
        (Network.grouped (phase).turns ((phase).messages (honest a tape c)) ((phase).draws c)) := by
  obtain ⟨n,le,fits⟩ := exists_frame_limit C s least limit a tape c
  rw [bitVerifier,Endpoint.connect_return_log]
  rw [readBits_eq,Phase.Checks.endpoint_eq]
  exact Phase.bitReplies_log (phase).turns (phase).readers n limit le _ _ _
    (bitReplies_honest C s least n a tape c fit fits)

private theorem check_some {α : Type} (f : α → Bool) {v : Bool} {m : Option α} {x : α}
    (check : v = m.any f) (ok : m = some x) : v = f x := by
  rw [check,ok,Option.any_some]

theorem verifyBits_honest (limit : Nat) (a : Opening D (Blind := Bits blindBits))
    (tape : List Bool) (c : SessionCoins F128 shape) (fit : c.Fit)
    (fits : ∀ m ∈ sessionMessages numberCodec 128 digestCodec 512 shape (honest a tape c), m.length ≤ limit) :
    verifyBits C s least limit (honestBits C s least a tape) c =
      flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s
        (honest a tape c) c := by
  exact check_some (fun r => flock D commit setup lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low s r c) (verifyBits_eq C s least limit (honestBits C s least a tape) c)
    (exchangeBits_honest C s least limit a tape c fit fits)

/-- At any public budget, the whole sequence of senders and
challenge bits is independent of the witness and the contents of the
tape. This is a scheduling result, with prover payloads erased. -/
theorem honest_public_log (limit : Nat) (a b : Opening D (Blind := Bits blindBits))
    (t u : List Bool) (same : t.length = u.length)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    let log := fun x tape =>
      (Endpoint.connect verifier prover (bitVerifier C s least limit c) (honestBits C s least x tape)).1
    (log a t).map Phase.publicBit = (log b u).map Phase.publicBit := by
  dsimp only
  rw [honest_bit_log C s least limit a t c fit,honest_bit_log C s least limit b u c fit]
  exact Phase.public_log_eq limit _ _ _ _ (session_frame_lengths numberCodec 128 digestCodec 512
    deployed_codecs.long deployed_codecs.longDigest lagrange skip pinned packing omega sizedNode sizedLeaf
    1536 low D commit setup (encode C · least) s a b t u same c)

/-- The actual interrupted runtime retains the same sender sequence and
challenge bits at every cut, provided the guard cannot inspect a hidden
prover bit to decide whether the transfer occurs. -/
theorem honest_public_prefix (limit : Nat) (a b : Opening D (Blind := Bits blindBits))
    (t u : List Bool) (same : t.length = u.length)
    (c : SessionCoins F128 shape) (fit : c.Fit)
    (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool)
    (blind : guard ⟨prover,verifier,false⟩ = guard ⟨prover,verifier,true⟩) :
    let visible := fun x tape =>
      let net := Endpoint.peers verifier_ne_prover.symm (honestBits C s least x tape) (bitVerifier C s least limit c)
      (Endpoint.executePrefix net ss guard).1.map fun e => Phase.publicBit (e.src,e.value)
    visible a t = visible b u := by
  have idle (x : Opening D (Blind := Bits blindBits)) (tape : List Bool) :
      ∀ l, l ≠ verifier → l ≠ prover → ∃ y,
        Endpoint.peers verifier_ne_prover.symm (honestBits C s least x tape) (bitVerifier C s least limit c) l = .done y :=
    fun l hv hp => Endpoint.peers_idle verifier_ne_prover.symm _ _ l hp hv
  dsimp only
  rw [Endpoint.executePrefix_pair (idle a t),Endpoint.executePrefix_pair (idle b u)]
  exact (Phase.publicPrefix_iff guard).mpr blind ss _ _
    (Endpoint.connect_senders verifier prover (bitVerifier C s least limit c) (honestBits C s least a t))
    (Endpoint.connect_senders verifier prover (bitVerifier C s least limit c) (honestBits C s least b u))
    (honest_public_log C s least limit a b t u same c fit)

end Constructions.FlockTyped.Deployed
