module

public import Proofs.Constructions.FlockTyped.MaskedHonestLaw
public import Proofs.Core.Game.StatClose
public import Proofs.Constructions.FlockTyped.Completeness

/-! A completed response simulates a stopped transcript if the replacement
challenges preserve every draw used by a delivered reply. Keep the original
challenges in the log, including the draw that triggered refusal. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Common
open scoped ENNReal

theorem Agrees.take {ts : List Move} {d d' ms ms' : List Message}
    (h : Agrees ts d d' ms ms') {n : Nat}
    (same : ∀ k < n, d.take (drawsBeforeSend ts k) = d'.take (drawsBeforeSend ts k)) :
    ms.take n = ms'.take n := by
  apply List.ext_getElem?
  intro k
  rw [List.getElem?_take,List.getElem?_take]
  split
  · exact h k (same k ‹_›)
  · rfl

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- The public test for using c' to simulate c. The replacement can change
even a delivered challenge if no subsequent reply was delivered. -/
def PreservesReplies {S : Constraints} (sl : MaskSlot) (c c' : MaskedSessionCoins E S) : Prop :=
  let ts := maskedSessionTurns S numberBits
  ∀ k < sentBefore ts (c.stopsAt pinned packing sl numberBits),
    (maskedSessionDraws coin numberBits c).take (drawsBeforeSend ts k) =
      (maskedSessionDraws coin numberBits c').take (drawsBeforeSend ts k)

/-- Render a response using the original verifier's challenges and public cutoff. -/
def renderTranscript {S : Constraints} (sl : MaskSlot) (c : MaskedSessionCoins E S)
    (r : Option (MaskedSessionResponse Digest E S)) : List (Party × Message) :=
  let ts := maskedSessionTurns S numberBits
  let ms := r.elim [] (maskedSessionMessages coin numberBits digest digestBits S)
  Phase.transcript ts (ms.take (sentBefore ts (c.stopsAt pinned packing sl numberBits)))
    (maskedSessionDraws coin numberBits c)

/-- Every message delivered by the two endpoints in order. -/
def maskedLog (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (c : FitCoins (E := E) (constraints s)) (t : Window E (constraints s) (slot s) saltBits) :
    List (Party × Message) :=
  let ts := maskedSessionTurns (constraints s) numberBits
  let ds := maskedSessionDraws coin numberBits c.1
  let f := maskedHonestReply coin numberBits digest digestBits D commit constraints encode slot lagrange
    skip pinned packing ω padding node leaf tauLeaf saltBits point low s a (window t)
  (Endpoint.connect prover verifier (Phase.serve f ts 0 [[]]) (Phase.request ts ds)).1

omit [DecidableEq Digest] in
/-- For each public pair of challenges one simulator works across all valid
openings. For a live run take c' = c. A stopped run requires a live completion
or a separate bound on its probability. -/
theorem transcript_simulation (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : DecidedStatement D commit) (tapes : PMF (Window E (constraints s) (slot s) saltBits))
    (sim : Unit × FitCoins (E := E) (constraints s) → PMF (Option (MaskedSessionResponse Digest E (constraints s))))
    {ε : ℝ≥0∞}
    (zk : Simulation D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s tapes sim (StatClose ε))
    (codecs : Codecs coin numberBits digest digestBits)
    (c c' : FitCoins (E := E) (constraints s))
    (same : PreservesReplies coin numberBits pinned packing (slot s) c.1 c'.1)
    (answers : ∀ a, Relation D eval commit s.toCircuitStatement a → ∀ t : Window E (constraints s) (slot s) saltBits,
      (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low s a (window t) c'.1).isSome = true)
    (a : Opening D (Blind := Blind)) (rel : Relation D eval commit s.toCircuitStatement a) :
    StatClose ε (tapes.map (maskedLog coin numberBits digest digestBits D commit constraints encode slot lagrange
      skip pinned packing ω padding node leaf tauLeaf saltBits point low s a c))
      ((sim ((),c')).map (renderTranscript coin numberBits digest digestBits pinned packing (slot s) c.1)) := by
  obtain ⟨_,rfl,h⟩ := zk ()
  have close := h ((),c') a rel
  dsimp only at close
  rw [PMF.monad_map_eq_map] at close
  have result := close.map (renderTranscript coin numberBits digest digestBits pinned packing (slot s) c.1)
  rw [PMF.map_comp] at result
  refine Eq.mp (congrArg (fun g => StatClose ε (tapes.map g) _) ?_) result
  funext t
  have live := answers a rel t
  have ag := maskedSession_agrees coin numberBits digest digestBits lagrange skip pinned packing ω padding node leaf
    tauLeaf saltBits point low D commit constraints encode slot codecs.long codecs.back s a (window t) c.1 c'.1 c.2 c'.2
  have eq := ag.take same
  have run := masked_transcript coin numberBits digest digestBits D commit constraints encode slot lagrange
    skip pinned packing ω padding node leaf tauLeaf saltBits point low s a (window t) c.1 codecs c.2
  refine Eq.trans ?_ run.symm
  simp only [Function.comp_apply,maskedSession] at live ⊢
  split at live <;> simp_all only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
  split at live <;> simp_all only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
  rfl

omit [DecidableEq Digest] in
/-- Honest-verifier privacy for the joint law of challenges and the entire
delivery log. No completion hypothesis is needed. The simulator can discard
a stopped run at the cost of its probability, even if the prefix leaks. -/
theorem transcript_simulation_bound (eval : ∀ {n}, Op n → Bits n → Bool)
    (s : DecidedStatement D commit) (tapes : PMF (Window E (constraints s) (slot s) saltBits))
    (sim : Unit × FitCoins (E := E) (constraints s) → PMF (Option (MaskedSessionResponse Digest E (constraints s))))
    {ε : ℝ≥0∞}
    (zk : Simulation D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s tapes sim (StatClose ε))
    (codecs : Codecs coin numberBits digest digestBits)
    (draws : PMF (FitCoins (E := E) (constraints s)))
    (correct : EncodeCorrect D eval commit constraints encode)
    (unread : (slot s).Unread (constraints s)) (lo : 25 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35)
    (answers : MaskedSessionAnswers D commit constraints encode slot lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low)
    (a : Opening D (Blind := Blind)) (rel : Relation D eval commit s.toCircuitStatement a) :
    StatClose (ε + draws.toOuterMeasure {c | c.1.stops packing pinned (slot s)})
      (draws.bind fun c => (tapes.map (maskedLog coin numberBits digest digestBits D commit constraints encode slot lagrange
      skip pinned packing ω padding node leaf tauLeaf saltBits point low s a c)).map (Prod.mk c))
      (draws.bind fun c => ((sim ((),c)).map
        (renderTranscript coin numberBits digest digestBits pinned packing (slot s) c.1)).map (Prod.mk c)) := by
  apply StatClose.bind_except
  intro c good
  apply StatClose.map
  refine transcript_simulation coin numberBits digest digestBits D commit constraints encode slot lagrange skip
    pinned packing ω padding node leaf tauLeaf saltBits point low eval s tapes sim zk codecs c c
    (fun _ _ => rfl) ?_ a rel
  intro w valid t
  apply answers s w (window t) c.1 (correct s w valid) unread lo hi c.2.1 c.2.2 _ (window_pads_salted t)
    (Bool.eq_false_iff.mpr good)
  apply salted_of_length
  change tapeBits saltBits (constraints s) ≤ (List.ofFn t.salts).length
  rw [List.length_ofFn]
  have h := headD_le_sum ((schedule (constraints s).m).map fun lv => 2 ^ lv.d * saltBits)
  simp only [tapeBits,maskedTapeLength]
  omega

end Constructions.FlockTyped
