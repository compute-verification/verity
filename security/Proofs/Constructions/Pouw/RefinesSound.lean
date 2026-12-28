import Proofs.Constructions.Pouw.Refines
import constructions.PearlPlus.Headline

/-!
# PoUW, the library's soundness at the deployed scheme

`deployed_sound` is the library's headline `sound` at `deployed width P.draws`, beside the refinement of every deployed
accepted run of any number of retained passes. Kinds of hypothesis: the sampler idealized with error η (`within`); no break of the
commitment and no restriction on the prover's computation; the collisions of `AcceptedRun.salt_declared` returned, not
assumed away; the scope a run of any number of retained passes whose tickets hold weight. Not established: that the deployed prover's runs
are runs of a library strategy on the library's wire (the count is over library strategies, the refinement over the
deployed runs' words); a bound on η; that the salted products are jointly hard, which is Core's question.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw
open _root_.Constructions.PearlPlus (verdict Short Within miss readTicket total checks)

/-- **Pearl+ at the deployed primitives.** COUNT over every first challenge of `C1` and every sample source of
`sources`, for any ONE prover σ of Core's execution and any declaration d: at `deployed width P.draws`, the runs
accepted while the wrong tiles hold at least `num x / den` of the tickets, x the run's draws over the bound, are at most
`cap` of den^t for each first challenge, and η sources for each (`sound`). And ONE execution: every accepted run of the
deployed boundary on a version-2 record, whose tickets hold weight, is accepted by the library's
check on the words read from it at the same scheme, or exhibits one of three collisions (`refines_declared`).
Idealized: the deployed sample within η of uniform at every total σ's tickets lay out (`within`). -/
theorem deployed_sound (width : ℕ) {P : Params} {select : Rounds.Message → Option Declaration}
    (saltBits sampleBits : ℕ) (σ : Rounds.Execution.Strategy) (d : Rounds.Message) (C1 sources : List Rounds.Message)
    (η : ℕ) (num : ℕ → ℕ) (den cap : ℕ)
    (within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (_root_.Constructions.PearlPlus.dec width ticket) = some T →
      Within (fun c2 => (deployed width P.draws).sample (_root_.Constructions.PearlPlus.unword c2) T.words
        (total (deployed width P.draws) T)) P.draws sources (total (deployed width P.draws) T) η)
    (small : ∀ x, num x ≤ den → miss den (num x) P.draws x ≤ cap) :
    hits (C1.flatMap fun c1 => sources.map (Prod.mk c1))
        (fun ω => verdict (deployed width P.draws) saltBits sampleBits σ d ω.1 ω.2 = some [true] ∧
          Short (deployed width P.draws) σ d sources num den ω.1 ω.2) * den ^ P.draws ≤
      C1.length * (cap * sources.length + η * den ^ P.draws) ∧
    ∀ (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}, bytes? r.transcript.salt = some c →
      Coins.ofChallenge? c = some k → ∀ {w : Lean.Json}, r.declared.window = some w → wVersion w = .ok W_VERSION →
      ticketTotal (tickets r.passes) ≠ 0 →
      (checks (deployed width P.draws) (rootsOf (declaredRoots w)) (code c) (ticketOf (declaredRoots w) r.passes).words
          (code r.decoded.source) (openingsOf width P.draws r (declaredRoots w) (code r.decoded.source))).isSome ∨
        (∃ p ∈ r.passes, ∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∨
        (∃ p ∈ r.passes, ∃ q ∈ r.passes, SaltCollision k p.weightsRoot q.weightsRoot) ∨
        ∃ p ∈ r.passes, ∃ q ∈ r.passes, FoldCollision p.weightRoots q.weightRoots :=
  ⟨_root_.Constructions.PearlPlus.sound saltBits sampleBits C1 P.draws η num den cap within small,
    fun r _ _ hc hk _ hw version hW => refines_declared width r hc hk hw version hW⟩

end Verity.Constructions.Pouw.Refines
