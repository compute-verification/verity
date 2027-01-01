module
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.MaskedCoins
public import Proofs.Constructions.FlockTyped.SessionCount
public import Proofs.Constructions.FlockTyped.CompletenessAt

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Common

/-- A fixed-length injection with the correct number of inputs uses
every bit string once. -/
theorem FullSize.encode {A : Type} {xs : List A} {n : Nat}
    (full : FullSize xs n) (write : A → List Bool) (read : List Bool → Option A)
    (width : ∀ x ∈ xs, (write x).length = n) (back : ∀ x ∈ xs, read (write x) = some x) :
    (xs.map write).Perm (seqs [false,true] n) := by
  have unique : (xs.map write).Nodup := full.1.map_on fun x hx y hy eq =>
    Option.some.inj ((back x hx).symm.trans ((congrArg read eq).trans (back y hy)))
  apply List.Subperm.perm_of_length_le
  · refine List.subperm_of_subset unique ?_
    intro w hw
    obtain ⟨x,hx,rfl⟩ := List.mem_map.mp hw
    exact (mem_seqs _).mpr ⟨width x hx,by simp⟩
  · simp [length_seqs,full.2]

namespace Deployed
open _root_.Flock (F128)
variable (S : Constraints)

/-- Read the verifier's sends directly from its request. Empty replies
suffice because the request ignores their contents (session_sends). -/
def challengeTape (c : SessionCoins F128 S) : Message :=
  (sessionRequest S c).sentStream (fun _ => [])

def challengeBits : Nat := (challengeTape S (zeroCoins S)).length

private theorem request_sends (ts : List Move) (ds : List Message)
    (count : ds.length = drawCount ts) (answer : Nat → Message) :
    (Phase.request ts ds).sentStream answer = ds.flatten := by
  induction ts generalizing ds answer with
  | nil =>
    have h : ds = [] := List.length_eq_zero_iff.mp count
    subst ds
    rfl
  | cons t ts ih =>
    cases t with
    | send => rw [Phase.request,Endpoint.sentStream,ih ds count]
    | draw w =>
      rw [drawCount_draw] at count
      cases ds with
      | nil => simp at count
      | cons d ds =>
        rw [Phase.request,Endpoint.sentStream,ih ds (Nat.succ.inj count),List.flatten_cons]

/-- No well-formedness assumption is needed for independence of
the request's outgoing bits from the replies. -/
theorem session_sends (c : SessionCoins F128 S) (answer : Nat → Message) :
    (sessionRequest S c).sentStream answer = challengeTape S c :=
  (Network.request_nonadaptive numberCodec 128 S c).sentStream_eq answer

theorem challengeTape_eq (c : SessionCoins F128 S) (fit : c.Fit) :
    challengeTape S c = (sessionDraws numberCodec 128 c).flatten := by
  rw [challengeTape,← Endpoint.sentStream_fragment,sessionRequest_eq S c fit,Endpoint.sentStream_fragment]
  exact request_sends (sessionTurns S 128) (sessionDraws numberCodec 128 c)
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
  exact request_sends (maskedSessionTurns S 128) (maskedSessionDraws numberCodec 128 c)
    (by rw [← masked_draws_back numberCodec 128 S c fit,drawsIn_length]) _

def maskedChallengeBits : Nat := (maskedChallengeTape S (zeroMaskedCoins S)).length

theorem maskedChallengeBits_eq :
    maskedChallengeBits S = (drawWidths (maskedSessionTurns S 128)).sum := by
  rw [maskedChallengeBits,maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S),List.length_flatten,
    maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S _ (zeroMaskedCoins_fit S)]

/-- Fill only the missing suffix. The masked reference prover defaults
to the zero vector on decoding failure. -/
def readMaskedPrefix (bs : Message) :=
  let pad := maskedChallengeTape S (zeroMaskedCoins S)
  let read := (Draws.maskedSession (Format.number numberCodec 128) S).all
  ChallengePrefix.read (fun xs => some ((read xs).getD (zeroMaskedCoins S))) pad bs

theorem readMaskedPrefix_eq (bs : Message)
    (short : bs.length ≤ (maskedChallengeTape S (zeroMaskedCoins S)).length) :
    readMaskedPrefix S bs = some (completeMaskedCoins numberCodec 128 S bs) := by
  unfold readMaskedPrefix
  rw [ChallengePrefix.read,ite_eq_left short,← Draws.maskedSession_eq,
    maskedChallengeTape_eq S _ (zeroMaskedCoins_fit S)]
  rfl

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

private theorem request_length (ts : List Move) (ds xs : List Message)
    (widths : ds.map List.length = drawWidths ts) :
    (((Phase.request ts ds).repliesTo xs).flatMap Prod.snd).length =
      ((drawWidths ts).take (drawsBeforeSend ts xs.length)).sum := by
  induction ts generalizing ds xs with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases xs with
      | nil => rfl
      | cons x xs => exact ih ds xs widths
    | draw n =>
      cases ds with
      | nil => contradiction
      | cons d ds =>
        rw [List.map_cons,drawWidths,List.cons.injEq] at widths
        rw [Phase.request,Endpoint.repliesTo,List.flatMap_cons,List.length_append,
          ih ds xs widths.2,drawWidths,drawsBeforeSend,Nat.add_comm 1,List.take_succ_cons,List.sum_cons]
        exact congrArg (· + _) widths.1

private theorem challenge_length (c : SessionCoins F128 S) (fit : c.Fit) (xs : List Message) :
    (((sessionRequest S c).repliesTo xs).flatMap Prod.snd).length =
      ((drawWidths (sessionTurns S 128)).take (drawsBeforeSend (sessionTurns S 128) xs.length)).sum := by
  rw [← Endpoint.repliesTo_fragment,sessionRequest_eq S c fit,Endpoint.repliesTo_fragment]
  exact request_length (sessionTurns S 128) (sessionDraws numberCodec 128 c) xs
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

theorem challengeBits_eq : challengeBits S = (drawWidths (sessionTurns S 128)).sum := by
  rw [challengeBits,challengeTape_eq S _ (zeroCoins_fit S),List.length_flatten,
    sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S _ (zeroCoins_fit S)]

theorem challengeTape_length (c : SessionCoins F128 S) (fit : c.Fit) :
    (challengeTape S c).length = challengeBits S := by
  rw [challengeBits_eq,challengeTape_eq S c fit,List.length_flatten,
    sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit]

theorem session_fit (c : SessionCoins F128 S) (hc : c ∈ everySession everyNumber S) : c.Fit := by
  obtain ⟨p,_,hp⟩ := List.mem_flatMap.mp hc
  obtain ⟨b,h,hb⟩ := List.mem_flatMap.mp hp
  obtain ⟨d,k,rfl⟩ := List.mem_map.mp hb
  exact ⟨(fit_repetitionDraws h),(fit_repetitionDraws k)⟩

/-- A uniformly random Boolean tape supplies exactly the verifier's
challenge distribution. There is no rejection sampling. -/
theorem challengeTape_perm :
    ((everySession everyNumber S).map (challengeTape S)).Perm (seqs [false,true] (challengeBits S)) := by
  have full : FullSize everyNumber 128 := ⟨Finset.nodup_toList _,length_everyNumber⟩
  have count := full.session_count S
  rw [← challengeBits_eq S] at count
  refine FullSize.encode count (challengeTape S)
    (readSessionCoins numberCodec 128 S).all (fun c h => challengeTape_length S c (session_fit S c h)) ?_
  intro c h
  rw [challengeTape_eq S c (session_fit S c h)]
  exact readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c (session_fit S c h)

theorem completeCoins_tape (c : SessionCoins F128 S) (fit : c.Fit) :
    completeCoins numberCodec 128 S (challengeTape S c) = c := by
  have len := (challengeTape_length S (zeroCoins S) (zeroCoins_fit S)).trans
    (challengeTape_length S c fit).symm
  rw [challengeTape_eq S _ (zeroCoins_fit S),challengeTape_eq S c fit] at len
  rw [challengeTape_eq S c fit]
  unfold completeCoins
  rw [List.drop_eq_nil_of_le len.le,List.append_nil,
    readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit]
  rfl

theorem challengeTape_complete (bs : Message) (len : bs.length = challengeBits S) :
    let c := completeCoins numberCodec 128 S bs
    c ∈ everySession everyNumber S ∧ challengeTape S c = bs ∧
      (readSessionCoins numberCodec 128 S).all bs = some c := by
  have mem : bs ∈ seqs [false,true] (challengeBits S) := (mem_seqs _).mpr ⟨len,by simp⟩
  obtain ⟨c,hc,rfl⟩ := List.mem_map.mp ((challengeTape_perm S).mem_iff.mpr mem)
  have fit := session_fit S c hc
  dsimp only
  rw [completeCoins_tape S c fit]
  refine ⟨hc,rfl,?_⟩
  rw [challengeTape_eq S c fit]
  exact readSessionCoins_back numberCodec 128 deployed_codecs.long deployed_codecs.back S c fit

/-- Use the public request to fill only the unread suffix. Reject
excess bits. A short input can end even inside a field element. -/
def readPrefix (bs : Message) : Option (SessionCoins F128 S) :=
  ChallengePrefix.read (readSessionCoins numberCodec 128 S).all (challengeTape S (zeroCoins S)) bs

theorem readPrefix_eq (bs : Message) (short : bs.length ≤ challengeBits S) :
    readPrefix S bs = some (completeCoins numberCodec 128 S bs) := by
  have read := (challengeTape_complete S _ (ChallengePrefix.padded_length (pad := challengeTape S (zeroCoins S)) short)).2.2
  change bs.length ≤ (challengeTape S (zeroCoins S)).length at short
  rw [readPrefix,ChallengePrefix.read,ite_eq_left short]
  unfold completeCoins
  rw [← challengeTape_eq S _ (zeroCoins_fit S),read]
  rfl

/-- The decoded challenges reproduce every received bit in order. -/
theorem readPrefix_spec (bs : Message) :
    (readPrefix S bs).map (challengeTape S) =
      if bs.length ≤ challengeBits S then
        some (bs ++ (challengeTape S (zeroCoins S)).drop bs.length)
      else none := by
  apply ChallengePrefix.read_spec
  intro xs len
  obtain ⟨_,eq,read⟩ := challengeTape_complete S xs len
  rw [read,Option.map_some,eq]

theorem decoded_tapes :
    ((seqs [false,true] (challengeBits S)).map (completeCoins numberCodec 128 S)).Perm
      (everySession everyNumber S) := by
  refine ((challengeTape_perm S).symm.map (completeCoins numberCodec 128 S)).trans ?_
  rw [List.map_map, Function.comp_def, List.map_congr_left (g := id)
    (fun c h => completeCoins_tape S c (session_fit S c h)),List.map_id]

end Deployed
end Constructions.FlockTyped
