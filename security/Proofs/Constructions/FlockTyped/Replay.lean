module

public import constructions.FlockTyped.Compile
public import constructions.FlockTyped.EncodingProgram

/-! Reuse the security games of the typed conversation. The compiled prover
sends the same messages. Replay changes only the decision on the transcript,
so the same extractor sees the same answers to every rerun. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Plain
open Verity Verity.Security

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  {E Digest : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat) (s : DecidedStatement D commit)

local notation "verify" => replay lagrange skip pinned packing ω node leaf saltBits low (constraints s)

/-- Matrix encoding followed by Merkle compilation and replay preserves
the honest decision for every tape and challenge, hence every error count. -/
theorem complete_iff [Inhabited Digest] (eval : ∀ {n}, Op n → Bits n → Bool)
    (tableOf : (x : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints x))
    (draws : List (List Bool × SessionCoins E (constraints s))) (ε : Nat) :
    Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a)
      (fun _ a (t : List Bool) => (a, t)) id
      (fun wt (c : SessionCoins E (constraints s)) _ =>
        let tables := IOP.prove lagrange skip pinned packing ω low (constraints s) (tableOf s wt.1)
          c (schedule (constraints s).m) (Encoding.codeword ω packing)
        (verify (IOP.compile node leaf saltBits low wt.2 c tables) c).getD false)
      (fun _ accepted => accepted = true) (fun _ _ event => hits draws event ≤ ε) ↔
    Completeness D eval commit constraints tableOf lagrange skip pinned packing ω node leaf saltBits low s draws ε := by
  simp only [Encoding.prove_eq, IOP.replay_compiled, Option.getD_some, Completeness]

/-- For any prover type and any bound, keep the original
interaction and transcript parser. A missing response still rejects.
The extractor's efficiency requirement is identical on both sides. -/
theorem knowledgeSound_iff {P : Type _} {W V C Seed : Type}
    (relation : Unit → W → Prop) (verifier : C → V)
    (play : P → V → Unit → RunTranscript (E := E) (Digest := Digest) (constraints s))
    (efficient : (Unit → Seed → Extractor C (RunTranscript (E := E) (Digest := Digest) (constraints s)) W) → Prop)
    (within : P → Unit → (C × Seed → Prop) → Prop) :
    KnowledgeSound relation verifier play
      (fun _ t => t.2.any fun m => (verify m t.1).getD false) efficient within ↔
    KnowledgeSound relation verifier play
      (fun _ t => t.2.any fun m =>
        flock D commit constraints lagrange skip pinned packing ω node leaf saltBits low s m t.1)
      efficient within := by
  simp only [flock_eq, Option.getD_some]

end Constructions.FlockTyped.Plain
