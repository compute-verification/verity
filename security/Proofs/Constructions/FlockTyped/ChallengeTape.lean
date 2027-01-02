module
public import Proofs.Constructions.FlockTyped.WireReplay
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.Request
public import Proofs.Constructions.FlockTyped.MaskedCoins
public import Proofs.Constructions.FlockTyped.MaskedSessionCount
public import Proofs.Constructions.FlockTyped.CompletenessAt

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Common

theorem Draws.Exact.length_of_read {A : Type} {n : Nat} {r : Draws A} {bs : Message} {x : A}
    (h : r.Exact n) (read : r.all bs = some x) : bs.length = n :=
  (h.all_iff _).mp (by rw [read]; rfl)

/-- A successful read fixes the width shared by the sample space and the reader. -/
theorem FullSize.of_read {A : Type} {xs : List A} {r : Draws A} {bs : Message} {x : A}
    (count : ∃ n, FullSize xs n ∧ r.Exact n) (read : r.all bs = some x) :
    FullSize xs bs.length ∧ r.Exact bs.length := by
  obtain ⟨n,h,e⟩ := count
  rw [e.length_of_read read]
  exact ⟨h,e⟩

/-- A fixed-length injection with the correct number of inputs uses
every bit string once. -/
theorem FullSize.encode {A : Type} {xs : List A} {n : Nat}
    {r : Draws A} (space : FullSize xs n ∧ r.Exact n) (write : A → Message)
    (back : ∀ x ∈ xs, r.all (write x) = some x) :
    (xs.map write).Perm (seqs [false,true] n) := by
  have unique : (xs.map write).Nodup := space.1.1.map_on fun x hx y hy eq =>
    Option.some.inj ((back x hx).symm.trans ((congrArg r.all eq).trans (back y hy)))
  apply List.Subperm.perm_of_length_le
  · refine List.subperm_of_subset unique ?_
    intro w hw
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hw
    exact (mem_seqs _).mpr ⟨space.2.length_of_read (back x hx),by simp⟩
  · simp [length_seqs,space.1.2]

/-- Every full tape decodes to a supported challenge that writes it back. -/
theorem Draws.read_full {A : Type} {xs : List A} {write : A → Message} {r : Draws A}
    {n : Nat} (perm : (xs.map write).Perm (seqs [false,true] n))
    (back : ∀ x ∈ xs, r.all (write x) = some x) {bs : Message} (len : bs.length = n) :
    ∃ x ∈ xs, write x = bs ∧ r.all bs = some x := by
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp (perm.mem_iff.mpr ((mem_seqs _).mpr ⟨len,by simp⟩))
  exact ⟨x,hx,rfl,back x hx⟩

/-- Every completion of a prefix occurs in the sample space, even if a peer
supplies the prefix one bit at a time. No distribution on that peer is required. -/
theorem Draws.read_prefix {A : Type} {xs : List A} {write : A → Message} {r : Draws A}
    {pad : Message} (perm : (xs.map write).Perm (seqs [false,true] pad.length))
    (back : ∀ x ∈ xs, r.all (write x) = some x) (bs : Message) :
    (ChallengePrefix.read r.all pad bs).map write =
      if bs.length ≤ pad.length then some (bs ++ pad.drop bs.length) else none := by
  apply ChallengePrefix.read_spec
  intro bits len
  obtain ⟨x,_,rfl,read⟩ := Draws.read_full perm back len
  rw [read,Option.map_some]

namespace Deployed
open _root_.Flock (F128)
theorem everyNumber_full : FullSize everyNumber 128 := ⟨Finset.nodup_toList _,length_everyNumber⟩

variable (S : Constraints)

/-- No well-formedness assumption is needed for independence of
the request's outgoing bits from the replies. -/
theorem session_sends (c : SessionCoins F128 S) (answer : Nat → Message) :
    (sessionRequest S c).sentStream answer = challengeTape S c :=
  (Network.request_nonadaptive numberCodec 128 S c).sentStream_eq answer

theorem challengeTape_eq (c : SessionCoins F128 S) (fit : c.Fit) :
    challengeTape S c = (sessionDraws numberCodec 128 c).flatten := by
  rw [challengeTape,← Endpoint.sentStream_fragment,sessionRequest_eq S c fit,Endpoint.sentStream_fragment]
  exact Phase.request_sends (sessionTurns S 128) (sessionDraws numberCodec 128 c)
    (by rw [← draws_back numberCodec 128 S c fit,drawsIn_length]) _

theorem masked_sends (c : MaskedSessionCoins F128 S) (answer : Nat → Message) :
    (Network.maskedRequest numberCodec 128 S c).sentStream answer = maskedChallengeTape S c :=
  (Network.maskedRequest_nonadaptive numberCodec 128 S c).sentStream_eq answer

theorem maskedChallengeTape_eq (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    maskedChallengeTape S c = (maskedSessionDraws numberCodec 128 c).flatten := by
  rw [maskedChallengeTape,← Endpoint.sentStream_fragment,maskedRequest_eq S c fit,Endpoint.sentStream_fragment]
  exact Phase.request_sends (maskedSessionTurns S 128) (maskedSessionDraws numberCodec 128 c)
    (by rw [← masked_draws_back numberCodec 128 S c fit,drawsIn_length]) _

theorem decode_maskedChallengeTape (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    (Draws.maskedSession (Format.number numberCodec 128) S).all (maskedChallengeTape S c) = some c :=
  Network.read_maskedRequest numberCodec 128 number_length number_back S c fit

theorem masked_sample_space {xs : List F128} (full : FullSize xs 128) :
    FullSize (everyMaskedSession xs S) (maskedChallengeBits S) ∧
      Draws.Exact (Draws.maskedSession (Format.number numberCodec 128) S) (maskedChallengeBits S) :=
  FullSize.of_read (full.masked_session_count Format.suffix_number S)
    (decode_maskedChallengeTape S _ (zeroMaskedCoins_fit S))

theorem masked_width (S : Constraints) :
    Draws.Exact (Draws.maskedSession (Format.number numberCodec 128) S) (maskedChallengeBits S) :=
  (masked_sample_space S everyNumber_full).2

theorem maskedChallengeTape_length (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    (maskedChallengeTape S c).length = maskedChallengeBits S :=
  (masked_width S).length_of_read (decode_maskedChallengeTape S c fit)

/-- A fixed-width reader always decodes the completed prefix. In particular
the default in the reference calculation can never affect the result. -/
private theorem read_padded {α : Type} {r : Draws α} {pad bs : Message}
    (h : Draws.Exact r pad.length) (short : bs.length ≤ pad.length) (x : α) :
    ChallengePrefix.read r.all pad bs = some ((r.all (bs ++ pad.drop bs.length)).getD x) := by
  rw [ChallengePrefix.read,ite_eq_left short]
  obtain ⟨v,hv⟩ := Option.isSome_iff_exists.mp ((h.all_iff _).mpr (ChallengePrefix.padded_length short))
  rw [hv,Option.getD_some]

/-- Only the public request supplies bits missing from the challenge prefix. -/
def readMaskedPrefix (bs : Message) :=
  ChallengePrefix.read (Draws.maskedSession (Format.number numberCodec 128) S).all
    (maskedChallengeTape S (zeroMaskedCoins S)) bs

theorem readMaskedPrefix_eq (bs : Message) (short : bs.length ≤ maskedChallengeBits S) :
    readMaskedPrefix S bs = some (completeMaskedCoins numberCodec 128 S bs) := by
  rw [readMaskedPrefix,completeMaskedCoins,← maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S)]
  exact read_padded (pad := maskedChallengeTape S (zeroMaskedCoins S)) (masked_width S) short _

theorem challengeBitsBefore_eq (i : Nat) :
    challengeBitsBefore S i =
      ((drawWidths (sessionTurns S 128)).take (drawsBeforeSend (sessionTurns S 128) i)).sum := by
  unfold challengeBitsBefore
  have fit := zeroCoins_fit (E := F128) S
  rw [Phase.request_length (sessionTurns S 128) _ _ (sessionRequest_eq S _ fit)
    (sessionDraws_widths numberCodec 128 number_length number_back S _ fit),List.length_replicate]

theorem decode_challengeTape (c : SessionCoins F128 S) (fit : c.Fit) :
    (Draws.session (Format.number numberCodec 128) S).all (challengeTape S c) = some c :=
  Network.read_request numberCodec 128 number_length number_back S c fit

theorem sample_space :
    FullSize (everySession everyNumber S) (challengeBits S) ∧
      Draws.Exact (Draws.session (Format.number numberCodec 128) S) (challengeBits S) :=
  FullSize.of_read (everyNumber_full.session_count Format.suffix_number S)
    (decode_challengeTape S _ (zeroCoins_fit S))

theorem plain_width (S : Constraints) :
    Draws.Exact (Draws.session (Format.number numberCodec 128) S) (challengeBits S) :=
  (sample_space S).2

theorem challengeTape_length (c : SessionCoins F128 S) (fit : c.Fit) :
    (challengeTape S c).length = challengeBits S :=
  (plain_width S).length_of_read (decode_challengeTape S c fit)

theorem session_fit (c : SessionCoins F128 S) (hc : c ∈ everySession everyNumber S) : c.Fit := by
  obtain ⟨p,_,hp⟩ := List.mem_flatMap.mp hc
  obtain ⟨b,h,hb⟩ := List.mem_flatMap.mp hp
  obtain ⟨d,k,rfl⟩ := List.mem_map.mp hb
  exact ⟨(fit_repetitionDraws h),(fit_repetitionDraws k)⟩

/-- A uniformly random Boolean tape supplies exactly the verifier's
challenge distribution. There is no rejection sampling. -/
theorem challengeTape_perm :
    ((everySession everyNumber S).map (challengeTape S)).Perm (seqs [false,true] (challengeBits S)) :=
  FullSize.encode (sample_space S) (challengeTape S) fun c h => decode_challengeTape S c (session_fit S c h)

theorem challengeTape_complete (bs : Message) (len : bs.length = challengeBits S) :
    ∃ c : SessionCoins F128 S, c.Fit ∧ challengeTape S c = bs := by
  obtain ⟨c,hc,eq,_⟩ := Draws.read_full (challengeTape_perm S)
    (fun c h => decode_challengeTape S c (session_fit S c h)) len
  exact ⟨c,session_fit S c hc,eq⟩

/-- Use the public request to fill only the unread suffix. Reject
excess bits. A short input can end even inside a field element. -/
def readPrefix (bs : Message) : Option (SessionCoins F128 S) :=
  ChallengePrefix.read (Draws.session (Format.number numberCodec 128) S).all (challengeTape S (zeroCoins S)) bs

theorem readPrefix_tape (c : SessionCoins F128 S) (fit : c.Fit) :
    readPrefix S (challengeTape S c) = some c := by
  have len := challengeTape_length S c fit
  rw [readPrefix,ChallengePrefix.read_full _ (pad := challengeTape S (zeroCoins S)) len,
    decode_challengeTape S c fit]

theorem readPrefix_eq (bs : Message) (short : bs.length ≤ challengeBits S) :
    readPrefix S bs = some (completeCoins numberCodec 128 S bs) := by
  rw [readPrefix,completeCoins,← challengeTape_eq S _ (zeroCoins_fit S)]
  exact read_padded (pad := challengeTape S (zeroCoins S)) (plain_width S) short _

/-- The decoded challenges reproduce every received bit in order. -/
theorem readPrefix_spec (bs : Message) :
    (readPrefix S bs).map (challengeTape S) =
      if bs.length ≤ challengeBits S then
        some (bs ++ (challengeTape S (zeroCoins S)).drop bs.length)
      else none :=
  Draws.read_prefix (challengeTape_perm S) (fun c h => decode_challengeTape S c (session_fit S c h)) bs

section
local instance : Zero F128 := ⟨F128.zero⟩

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

/-- Running the framing circuits and both table checks on the delivered bits
agrees with ordinary message replay, even for malformed tapes or replies. -/
theorem verifyMessages_eq :
    verifyMessages (constraints s) = verifyPlain constraints s pathProgram := by
  funext drawn ms
  unfold verifyMessages verifyPlain
  rw [wireNumber_eq,wireDigest_eq]
  apply decideFramed_eq (plain_width _) (plainFraming _).correct
  intro m h c
  rw [replayMessages_eq h, Plain.replay_authenticate lagrange skip pinned packing omega sizedNode sizedLeaf
    1536 low (constraints s) m c (schedule (constraints s).m) pathProgram_agrees]

/-- Both repetitions are tested on exactly the messages that decode,
including on malformed input and interrupted deliveries. -/
theorem plain_decision :
    verifyMessages (constraints s) =
      decideBy (Draws.session (Format.number numberCodec 128) (constraints s))
        (Format.session numberCodec 128 digestCodec 512 (constraints s)).parse fun m c =>
          flock D commit constraints lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s m c := by
  have same (m c) := Plain.replay_authenticate lagrange skip pinned packing omega sizedNode sizedLeaf
    1536 low (constraints s) m c (schedule (constraints s).m) pathProgram_agrees
  rw [verifyMessages_eq constraints s]
  simp only [verifyPlain, same,
    Plain.flock_eq lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low constraints s]

/-- The standalone reader receives a separate challenge string. On
well-shaped challenges its verdict agrees on arbitrary reply bytes. -/
theorem checkBits_wire (c : SessionCoins F128 S) (fit : c.Fit) (ms : Option (List Message)) :
    checkBits S (c,ms) =
      ms.any (verifyMessages S (challengeTape S c)) := by
  cases ms with
  | none => rfl
  | some xs =>
    simp only [checkBits,Option.any_some,verifyMessages,wireNumber_eq,wireDigest_eq]
    exact (decideFramed_of_read (plain_width _) (plainFraming _).correct
      (decode_challengeTape S c fit) xs (replayMessages S xs)).symm

/-- Replay the delivered messages with the native verifier. The peer may
stop at any bit or produce malformed replies. -/
theorem projectedVerifier_native {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 (constraints s)) (fit : c.Fit) :
    (Endpoint.runAgainst verifier prover (projectedVerifier (constraints s) limit c) p).any Prod.fst =
      (projectedReplies (constraints s) limit p c).any
        (verifyPlain constraints s nativePath (challengeTape (constraints s) c)) := by
  rw [projectedVerifier_record,checkBits_wire _ c fit,verifyMessages_eq constraints s,pathProgram_eq]

end

end Deployed
end Constructions.FlockTyped
