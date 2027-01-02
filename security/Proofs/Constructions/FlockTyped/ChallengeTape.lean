module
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

/-- Every completion of a prefix occurs in the sample space, even if a peer
supplies the prefix one bit at a time. No distribution on that peer is required. -/
theorem Draws.read_prefix {A : Type} {xs : List A} {write : A → Message} {r : Draws A}
    {pad : Message} (perm : (xs.map write).Perm (seqs [false,true] pad.length))
    (back : ∀ x ∈ xs, r.all (write x) = some x) (bs : Message) :
    (ChallengePrefix.read r.all pad bs).map write =
      if bs.length ≤ pad.length then some (bs ++ pad.drop bs.length) else none := by
  apply ChallengePrefix.read_spec
  intro bits len
  obtain ⟨x,hx,rfl⟩ := List.mem_map.mp (perm.mem_iff.mpr ((mem_seqs _).mpr ⟨len,by simp⟩))
  rw [back x hx,Option.map_some]

namespace Deployed
open _root_.Flock (F128)
theorem everyNumber_full : FullSize everyNumber 128 := ⟨Finset.nodup_toList _,length_everyNumber⟩

variable (S : Constraints)

/-- Read the verifier's sends directly from its request. Empty replies
suffice because the request ignores their contents (session_sends). -/
def challengeTape (c : SessionCoins F128 S) : Message :=
  (sessionRequest S c).sentStream (fun _ => [])

def challengeBits : Nat := (challengeTape S (zeroCoins S)).length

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

/-- The masked challenge tape is read from the same public endpoint
that requests the prover's replies. -/
def maskedChallengeTape (c : MaskedSessionCoins F128 S) : Message :=
  (Network.maskedRequest numberCodec 128 S c).sentStream (fun _ => [])

theorem masked_sends (c : MaskedSessionCoins F128 S) (answer : Nat → Message) :
    (Network.maskedRequest numberCodec 128 S c).sentStream answer = maskedChallengeTape S c :=
  (Network.maskedRequest_nonadaptive numberCodec 128 S c).sentStream_eq answer

theorem maskedChallengeTape_eq (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    maskedChallengeTape S c = (maskedSessionDraws numberCodec 128 c).flatten := by
  rw [maskedChallengeTape,← Endpoint.sentStream_fragment,maskedRequest_eq S c fit,Endpoint.sentStream_fragment]
  exact Phase.request_sends (maskedSessionTurns S 128) (maskedSessionDraws numberCodec 128 c)
    (by rw [← masked_draws_back numberCodec 128 S c fit,drawsIn_length]) _

def maskedChallengeBits : Nat := (maskedChallengeTape S (zeroMaskedCoins S)).length

theorem maskedChallengeBits_eq :
    maskedChallengeBits S = (drawWidths (maskedSessionTurns S 128)).sum := by
  rw [maskedChallengeBits,maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S),List.length_flatten,
    maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S _ (zeroMaskedCoins_fit S)]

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

theorem readMaskedPrefix_excess (bs : Message)
    (long : (maskedChallengeTape S (zeroMaskedCoins S)).length < bs.length) :
    readMaskedPrefix S bs = none := by
  unfold readMaskedPrefix
  rw [ChallengePrefix.read,ite_eq_right (Nat.not_le.mpr long)]

/-- No assumptions on how many replies are available or how they were
chosen. A stalled request can only shorten the challenge tape. -/
theorem challengeTape_prefix (c : SessionCoins F128 S) (xs : List Message) :
    ((sessionRequest S c).repliesTo xs).flatMap Prod.snd <+: challengeTape S c := by
  have h := Endpoint.repliesTo_sentStream (sessionRequest S c) xs
  rwa [session_sends S c] at h

/-- The public request determines the challenge budget of reply i.
The contents of the i preceding replies are irrelevant. -/
def challengeBitsBefore (i : Nat) : Nat :=
  (((sessionRequest S (zeroCoins S)).repliesTo (List.replicate i [])).flatMap Prod.snd).length

private theorem challenge_length (c : SessionCoins F128 S) (fit : c.Fit) (xs : List Message) :
    (((sessionRequest S c).repliesTo xs).flatMap Prod.snd).length =
      ((drawWidths (sessionTurns S 128)).take (drawsBeforeSend (sessionTurns S 128) xs.length)).sum :=
  Phase.request_length (sessionTurns S 128) (sessionDraws numberCodec 128 c) xs (sessionRequest_eq S c fit)
    (sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit)

theorem challengeBitsBefore_eq (i : Nat) :
    challengeBitsBefore S i =
      ((drawWidths (sessionTurns S 128)).take (drawsBeforeSend (sessionTurns S 128) i)).sum := by
  rw [challengeBitsBefore,challenge_length S _ (zeroCoins_fit S),List.length_replicate]

/-- Exactly the available challenge bits after any given replies,
including when those replies are malformed. -/
theorem challenges_before (c : SessionCoins F128 S) (fit : c.Fit) (xs : List Message) :
    ((sessionRequest S c).repliesTo xs).flatMap Prod.snd =
      (challengeTape S c).take (challengeBitsBefore S xs.length) := by
  have eq := List.prefix_iff_eq_take.mp (challengeTape_prefix S c xs)
  rwa [challenge_length S c fit,← challengeBitsBefore_eq] at eq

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

theorem completeCoins_tape (c : SessionCoins F128 S) (fit : c.Fit) :
    completeCoins numberCodec 128 S (challengeTape S c) = c := by
  have len := challengeTape_length S c fit
  rw [completeCoins,← challengeTape_eq S _ (zeroCoins_fit S),
    List.drop_eq_nil_of_le len.ge,List.append_nil,decode_challengeTape S c fit]
  rfl

theorem challengeTape_complete (bs : Message) (len : bs.length = challengeBits S) :
    let c := completeCoins numberCodec 128 S bs
    c ∈ everySession everyNumber S ∧ challengeTape S c = bs ∧
      (Draws.session (Format.number numberCodec 128) S).all bs = some c := by
  have mem : bs ∈ seqs [false,true] (challengeBits S) := (mem_seqs _).mpr ⟨len,by simp⟩
  obtain ⟨c,hc,rfl⟩ := List.mem_map.mp ((challengeTape_perm S).mem_iff.mpr mem)
  have fit := session_fit S c hc
  dsimp only
  rw [completeCoins_tape S c fit]
  exact ⟨hc,rfl,decode_challengeTape S c fit⟩

/-- Use the public request to fill only the unread suffix. Reject
excess bits. A short input can end even inside a field element. -/
def readPrefix (bs : Message) : Option (SessionCoins F128 S) :=
  ChallengePrefix.read (Draws.session (Format.number numberCodec 128) S).all (challengeTape S (zeroCoins S)) bs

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

end Deployed
end Constructions.FlockTyped
