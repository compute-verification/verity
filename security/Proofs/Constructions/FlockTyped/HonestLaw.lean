module

import constructions.Common.Count
public import Proofs.Constructions.FlockTyped.Channel
public import constructions.FlockTyped.PlainSession
public import Proofs.Constructions.FlockTyped.HonestCoins
public import Proofs.Constructions.FlockTyped.SessionCausal

/-! **The honest run** (`response_honest`): the honest prover answers each turn with the session's message at the coins
it completes from the draws so far, which is the session's message at the coins drawn (`session_causal`, at the mixed
coins of `completeCoins_mixed`); so its run is the session's messages and the draws woven (`chain_weave`), and the
response read back is the session (`readSession_back`, the openings having the schedule's shape: `opening_shaped`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## The honest run -/

section run
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
  (constraints := constraints) (encode := encode)

theorem length_sessionMessages (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) (fit : c.Fit) :
    (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c)).length =
      sendCount (sessionTurns (constraints s) numberBits) :=
  Phase.length_messages (sessionPhase coin numberBits digest digestBits (constraints s)) _
    (session_shaped coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low s a tape c fit)

/-- **The honest run's messages**: against coins of the schedule's lengths, the honest session's messages and the draws,
woven in the moves' order; they split back. -/
theorem honest_messages (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    let ms := sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c)
    let all := weave (sessionTurns (constraints s) numberBits) ms (sessionDraws coin numberBits c)
    chainMessages (sessionTurns (constraints s) numberBits)
      (honestProver coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
        saltBits low s a tape) (sessionDraws coin numberBits c) = all.map some ∧
      split (sessionTurns (constraints s) numberBits) all = (ms, sessionDraws coin numberBits c) := by
  have long := codecs.long
  have back := codecs.back
  have hm := length_sessionMessages coin numberBits digest digestBits D commit constraints encode lagrange skip pinned
    packing ω node leaf saltBits low s a tape c fit
  have widths := sessionDraws_widths coin numberBits long back (constraints s) c fit
  have hd : (sessionDraws coin numberBits c).length = drawCount (sessionTurns (constraints s) numberBits) := by
    rw [← length_drawWidths, ← widths, List.length_map]
  have run := chain_weave (honestReply coin numberBits digest digestBits D commit constraints encode
      lagrange skip pinned packing ω node leaf saltBits low s a tape)
    (sessionTurns (constraints s) numberBits)
    (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c))
    (sessionDraws coin numberBits c) hm.ge hd.ge (fun a' b' e => by
      have hs := split_weave_prefix a' (.send :: b')
        (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c))
        (sessionDraws coin numberBits c)
        (by rw [hm, e, sendCount_append, sendCount_send]; omega) (by rw [hd, e, drawCount_append, drawCount_send]; omega)
      rw [← e] at hs
      obtain ⟨c'', f'', e'', cc⟩ := completeCoins_mixed coin numberBits long back (constraints s) c fit (drawCount a')
      show (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape
        (completeCoins coin numberBits (constraints s) (split (sessionTurns (constraints s) numberBits)
          (weave a' _ _)).2.flatten)))[sendCount a']? = _
      rw [hs, cc]
      refine session_causal coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω
        node leaf saltBits low s a tape long back c'' c (sendCount a') f'' fit ?_
      have j : drawCount a' ≤ (sessionDraws coin numberBits c).length := by
        rw [hd, e, drawCount_append, drawCount_send]; omega
      rw [e, drawsBeforeSend_at, e'']
      exact List.take_left' (List.length_take_of_le j))
    (fun a' b' bits e => widths_at widths a' b' bits e) (sessionTurns (constraints s) numberBits) [] [] rfl
    (by simp [said, weave]) (by simp [delivered]; rfl)
  exact ⟨run.1, split_weave _ _ _ hm hd⟩

/-- Parsing an honest run returns the session computed with the same challenges. -/
theorem response_honest (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    response coin numberBits digest digestBits D commit constraints s
      (honestProver coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω
        node leaf saltBits low s a tape) c = some (sessionOf s a tape c) := by
  obtain ⟨run, parts⟩ := honest_messages coin numberBits digest digestBits D commit constraints encode lagrange skip
    pinned packing ω node leaf saltBits low s a tape c codecs fit
  unfold response
  rw [run, mapM_map_some, Option.bind_some, parts]
  have shaped := session_shaped coin numberBits digest digestBits D commit constraints encode
    lagrange skip pinned packing ω node leaf saltBits low s a tape c fit
  have back := sessionPhase_backs coin numberBits digest digestBits codecs.long codecs.back True
    (fun _ => reads_number digest digestBits codecs.longDigest codecs.backDigest) (constraints s)
  exact (Phase.replied _ back _ shaped).all

/-- Over whole-message rendezvous the honest endpoint returns precisely
the typed session at these challenges, for both repetitions. -/
theorem exchange_honest (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : List Bool) (c : SessionCoins E (constraints s))
    (codecs : Codecs coin numberBits digest digestBits) (fit : c.Fit) :
    let phase := sessionPhase coin numberBits digest digestBits (constraints s)
    let reply := honestReply coin numberBits digest digestBits D commit constraints encode
      lagrange skip pinned packing ω node leaf saltBits low s a tape
    phase.exchange (phase.peer reply) c = some (sessionOf s a tape c) := by
  intro phase reply
  exact (phase.exchange_peer reply c
    (sessionPhase_backs coin numberBits digest digestBits codecs.long codecs.back False nofun _)
    ((sessionPhase_fits ..).mpr fit)).trans
      (response_honest coin numberBits digest digestBits D commit constraints encode lagrange skip pinned
        packing ω node leaf saltBits low s a tape c codecs fit)

/-- On any supported multiset of tapes and challenges, running the honest
peer against the program verifier leaves completeness unchanged. -/
theorem exchange_complete_iff [DecidableEq E] [DecidableEq Digest]
    (eval : ∀ {n}, Op n → Bits n → Bool) (s : DecidedStatement D commit)
    (codecs : Codecs coin numberBits digest digestBits)
    (draws : List (List Bool × SessionCoins E (constraints s))) (fits : ∀ d ∈ draws, d.2.Fit) (ε : Nat) :
    let phase := sessionPhase coin numberBits digest digestBits (constraints s)
    Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a)
      (fun _ a tape => phase.peer (honestReply coin numberBits digest digestBits D commit constraints encode
        lagrange skip pinned packing ω node leaf saltBits low s a tape)) id
      (fun p c _ => (phase.exchange p c).any fun m =>
        Plain.replay lagrange skip pinned packing ω node leaf saltBits low (constraints s) m c)
      (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ ε) ↔
    Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s draws ε := by
  intro phase
  unfold Completeness Complete
  refine forall_congr' fun x => forall_congr' fun a => imp_congr_right fun _ => ?_
  apply iff_of_eq
  apply congrArg (fun n : Nat => n ≤ ε)
  refine hits_congr draws fun d mem => not_congr ?_
  dsimp only [id]
  have h := exchange_honest coin numberBits digest digestBits D commit constraints encode lagrange skip
    pinned packing ω node leaf saltBits low s a d.1 d.2 codecs (fits d mem)
  dsimp only at h
  unfold phase
  simp only [h,Option.any_some,Plain.flock_eq lagrange skip pinned packing ω node leaf saltBits low constraints s]

end run

end Constructions.FlockTyped
