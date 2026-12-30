import Proofs.Constructions.FlockTyped.HonestCoins
import Proofs.Constructions.FlockTyped.SessionCausal
import Proofs.Constructions.FlockTyped.SessionBack

/-! **The honest run** (`honest_law`): the honest prover answers each turn with the session's message at the coins
it completes from the draws so far, which is the session's message at the coins drawn (`session_causal`, at the mixed
coins of `completeCoins_mixed`); so its run is the session's messages and the draws woven (`chain_weave`), and the
response read back is the session (`readSession_back`, the openings having the schedule's shape: `opening_shaped`). -/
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

theorem length_sessionMessages (long : ∀ e, (coin.encode e).length = numberBits)
    (back : ∀ e, coin.decode (coin.encode e) = some e) (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : List Bool) (c : SessionCoins E (constraints s)) (fit : c.Fit) :
    (sessionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c)).length =
      sendCount (sessionTurns (constraints s) numberBits) := by
  have r₁ : (repetitionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c).first).length =
      sendCount (repetitionTurns (constraints s) numberBits) :=
    length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low
      _ _ _ _ fit.1
  have r₂ : (repetitionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c).second).length =
      sendCount (repetitionTurns (constraints s) numberBits) :=
    length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low
      _ _ _ _ fit.2
  simp only [sessionMessages, sessionTurns, List.length_append, sendCount_append, List.length_cons, List.length_nil, r₁,
    r₂]
  simp [sendCount_send, sendCount_draw, show sendCount [] = 0 from rfl]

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
    packing ω node leaf saltBits low long back s a tape c fit
  have widths := sessionDraws_widths coin numberBits long back (constraints s) c fit
  have hd : (sessionDraws coin numberBits c).length = drawCount (sessionTurns (constraints s) numberBits) := by
    rw [← length_drawWidths, ← widths, List.length_map]
  have run := chain_weave (fun k xs => (sessionMessages coin numberBits digest digestBits (constraints s)
      (sessionOf s a tape (completeCoins coin numberBits (constraints s)
        (split (sessionTurns (constraints s) numberBits) xs.tail).2.flatten)))[k]?)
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

/-- **The honest run** (`HonestLaw`). -/
theorem honest_law : HonestLaw coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing
    ω node leaf saltBits low := by
  intro s a tape c codecs fit
  obtain ⟨run, parts⟩ := honest_messages coin numberBits digest digestBits D commit constraints encode lagrange skip
    pinned packing ω node leaf saltBits low s a tape c codecs fit
  unfold response
  rw [run, mapM_map_some, Option.bind_some, parts]
  exact readSession_back coin numberBits digest digestBits codecs.long codecs.back codecs.longDigest codecs.backDigest _ _
    (opening_shaped ω node leaf low saltBits packing.pack packing.bit _ _ _ _ fit.1)
    (opening_shaped ω node leaf low saltBits packing.pack packing.bit _ _ _ _ fit.2)

end run

end Constructions.FlockTyped
