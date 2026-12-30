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

/-! ## The honest opening has the schedule's shape -/

section shape
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- The levels' folds: one a level, each with as many lane messages as its lane coins, and two samples. -/
theorem levelStep_shape (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E)) f cm
    (acc : List (Fold Digest E)) os, (∀ k (h : k < xs.length), xs[k].2.samples.length = 2) →
    ∃ fs : List (Fold Digest E),
      (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, acc, os)).2.2.1 = acc ++ fs ∧
      fs.length = xs.length ∧
      ∀ k (h : k < fs.length) (h' : k < xs.length), fs[k].rounds.length = xs[k].2.rounds.length ∧ fs[k].samples.length = 2
  | [], _, _, acc, _, _ => ⟨[], by simp, rfl, fun k h => by simp at h⟩
  | (l, ⟨rs, ss, q⟩) :: xs, f, cm, acc, os, two => by
    have t₀ : ss.length = 2 := by have := two 0 (by simp); rw [List.getElem_cons_zero] at this; exact this
    match ss, t₀ with
    | [(z₀, β₀), (z₁, β₁)], _ =>
    simp only [List.foldl_cons, levelStep]
    obtain ⟨fs, e, len, each⟩ := levelStep_shape sch tape xs _ _ _ _
      (fun k h => by have := two (k + 1) (by simp; omega); rw [List.getElem_cons_succ] at this; exact this)
    refine ⟨(foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rs, [(z₀, β₀), (z₁, β₁)], q⟩).2.1 :: fs,
      by rw [e]; simp, by simp [len], fun k h h' => ?_⟩
    cases k with
    | zero => simp [foldLevel_two, Front.length_rounds]
    | succ k => simpa using each k (by simp at h; omega) (by simp at h'; omega)

/-- **The honest opening has the schedule's shape**, at coins of the schedule's lengths. -/
theorem opening_shaped (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) (fit : c.Fit S) :
    ((opening ω node leaf low saltBits pack unpack S w b c).2).Shaped S.m := by
  obtain ⟨nf, fits⟩ := foldFits_of_fit S c fit
  have R3 := levelsAt_ge S.m
  have lanesLast : lanesAt S.m (levelsAt S.m - 1) = 4 := by
    simp only [lanesAt, levelAt]; split <;> omega
  have fr : c.rounds.length = 4 := fit.2.2.2.1
  rw [opening_view]
  simp only [levelsFrom_eq, length_schedule]
  obtain ⟨fs, e, len, each⟩ := levelStep_shape ω node leaf low saltBits unpack (schedule S.m) w.tape
    ((List.range (levelsAt S.m - 1)).zip c.folds) (firstFront S (packed pack w) b c).1
    (commitLevel ω node leaf unpack ((schedule S.m).getD 0 noLevel) (packed pack w)
      (saltsAt saltBits (schedule S.m) w.tape 0)).1 [] [] (fun k h => by
        simp only [List.length_zip, List.length_range] at h
        simpa using (fits k (by omega)).2.1)
  rw [List.nil_append] at e
  refine ⟨by rw [e, len]; simp [nf], fun l h => ?_, by simp [Front.length_rounds, fr, lanesLast]⟩
  simp only [e] at h ⊢
  have h' : l < ((List.range (levelsAt S.m - 1)).zip c.folds).length := by rw [← len]; exact h
  obtain ⟨r, two⟩ := each l h h'
  refine ⟨?_, two⟩
  rw [r]
  simp only [List.length_zip, List.length_range] at h'
  have := (fits l (by omega)).1
  simp only [Nat.zero_add] at this
  simp [List.getElem_zip, this]

end shape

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
      _ _ _ _ fit.1 long back
  have r₂ : (repetitionMessages coin numberBits digest digestBits (constraints s) (sessionOf s a tape c).second).length =
      sendCount (repetitionTurns (constraints s) numberBits) :=
    length_repetitionMessages coin numberBits digest digestBits lagrange skip pinned packing ω node leaf saltBits low
      _ _ _ _ fit.2 long back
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
