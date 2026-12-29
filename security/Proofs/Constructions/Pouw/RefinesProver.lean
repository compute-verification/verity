import Proofs.Constructions.Pouw.RefinesProverWire

/-!
# PoUW, a prover of the deployed graph is a prover of the library's

`deployed_sound` counts library strategies on the library's wire, and refines the deployed check on the words of each
accepted run. Here any prover τ of the deployed graph (`deployedGraph`: `Rounds.pouw` with the deployed check on the
deployed boundary) induces a library strategy (`lift`) at each declaration: delivered the first challenge, it reads
τ's ticket and sends the library's words of its passes (`ticketOf`); delivered both, it reads τ's openings and sends the
library's words of the tiles the sample draws (`openingWords`). `lift_accepts` (ONE execution): at the same two
challenges, a deployed accept in scope is a library accept of `lift τ d` at `wired`, the deployed scheme reading the
library's challenges as the deployed boundary reads its own, or one of three collisions is returned. `deployed_count`
(COUNT): `headline`'s bound on the counted runs of any prover τ. `deployed_count_each` (COUNT): the same where the
declaration and the prover depend on the first challenge, since `headline` bounds each first challenge on its own.

## The orders

The library graph and the deployed graph are one order: the declaration d, an input that reaches the verifier's turns
only; the first challenge c1; the ticket, the prover's reply to [c1]; the second challenge c2; the openings, its reply
to [c1, c2]; the check. The library's check computes the salt from c1 and d, the deployed boundary derives the salt
coin's commitment from c1 and the check holds the salt the passes state to it (`AcceptedRun.salt_declared`).

The lists' run (`RunSpec.spec`) has two runs an epoch, and a list holds only the second (`RunSpec.afterServing`).
Before serving: the verifier flips its fresh bytes in private and sends their commitment, which its device keeps; the
prover sends the fixed operands' root; the verifier opens the salt coin after `epochOpenRoot` of that root. After
serving: the verifier sends the kept commitment; the prover's device sends the run's commitment, the retained passes'
manifests, each carrying the salt coin's opening; the verifier flips fresh bytes, sends their commitment and opens them
after `runCommitment` of the passes; the prover's device claims the opened tiles over their bound; one `MatmulSpec`
run a matrix multiplication sends the prover's files, with no coin; the verifier's bit is `RunSpec.check`.

What differs from the deployed graph, by name: the declaration is the root, sent after the salt coin's commitment and
before its opening, so it may depend on the commitment (`deployed_count_each` covers that), and the operands under the
root are the record's, tied to it up to a fold collision; the salt coin reaches the prover at its opening and its
manifests relay it, where the deployed boundary hands the prover c1; the two runs are joined by the commitment the
verifier's device keeps; the sample is the deployed `drawKey` of the fresh bytes on the run's commitment and its
streams, a hash of the second challenge, which `Within` idealizes at η; and the claim of the tiles over their bound is
a message of its own after the sample, which an accepted run fixes from the openings. Not established here: that a
prover of the lists' run induces a prover of the deployed graph with the same accepted runs.

## Side conditions, by kind

Returned: the collisions of `AcceptedRun.salt_declared` (`Collides`), fixed by the first challenge and the ticket,
before the sample. Canonical decoding: the library's words fit its width (`Fits`). Scope: a declared version-2 record,
any number of retained passes, tickets with weight (`InScope`). Nothing about τ's computation. Idealized: the
deployed sample within η of uniform (`Within`), at `wired`'s sample.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw
open _root_.Constructions.Common (unword enc dec dec_enc)
open _root_.Constructions.PearlPlus (Ask checks verdict verdict_eq accepts verdicts Short Within
  miss readTicket total picks unframes Opening)

variable (width t : ℕ) (P : Params) (select : Message → Option Declaration)

/-! ## The induced strategy -/

/-- The record the declaration states. -/
def windowAt (d : Message) : Option Lean.Json := (select d).bind (·.window)

/-- The retained passes of a ticket, loaded under the first challenge's coins, as the deployed `plan` loads them. -/
def passesAt (c1 ticket : Message) : Option (List Pass) := do
  let coins ← Boundary.bytes.coins c1
  let ms ← Boundary.bytes.manifests ticket
  (ms.mapM (load coins)).toOption

/-- The library's declaration: the operands the record registers. -/
def declWords (d : Message) : Option (List ℕ) := (windowAt select d).map fun w => rootsOf (declaredRoots w)

/-- The library's ticket: the words of the retained passes. -/
noncomputable def ticketWords (d c1 ticket : Message) : Option (List ℕ) := do
  let w ← windowAt select d
  let ps ← passesAt c1 ticket
  some (ticketOf (declaredRoots w) ps).words

/-- The library's openings: the deployed openings of the tiles the library's sample draws, as words. -/
noncomputable def openingWords (d c1 ticket c2 openings : Message) : Option (List ℕ) := do
  let s ← select d
  let w ← s.window
  let coins ← Boundary.bytes.coins c1
  let ms ← Boundary.bytes.manifests ticket
  let src ← Boundary.bytes.source c2
  let op ← Boundary.bytes.opener openings
  let pl ← (plan (inputOf P s coins ms src)).toOption
  some (unframes (((picks (deployed width t) (ticketOf (declaredRoots w) pl.passes) (code src)).map fun u =>
    openingOf (match slot pl.passes u with
      | some x => (op ms pl x.1 x.2).toOption.getD default
      | none => default)).map Opening.words))

/-- The library's declaration message. -/
def liftDecl (d : Message) : Message := ((declWords select d).map (enc width)).getD []

/-- **The library strategy a deployed prover induces** at declaration d: it runs τ on what it is delivered, which is
what τ is delivered, and sends the words of τ's messages. -/
noncomputable def lift (τ : Rounds.Execution.Strategy) (d : Message) : Rounds.Execution.Strategy
  | [[c1]] => (τ [[c1]]).bind fun tk => (ticketWords select d c1 tk).map (enc width)
  | [_, [c1, c2]] => (τ [[c1]]).bind fun tk => (τ [[c1], [c1, c2]]).bind fun os =>
      (openingWords width t P select d c1 tk c2 os).map (enc width)
  | _ => none

/-! ## The side conditions -/

/-- **Scope**: the declaration states a version-2 record and the ticket's retained passes have tickets with weight. -/
def InScope (d c1 ticket : Message) : Prop :=
  ∃ w ps, windowAt select d = some w ∧ wVersion w = .ok W_VERSION ∧ passesAt c1 ticket = some ps ∧
    ticketTotal (tickets ps) ≠ 0

/-- **Canonical decoding**: the words fit the library's width. -/
def Fits (o : Option (List ℕ)) : Prop := ∀ ws, o = some ws → ∀ x ∈ ws, x < 2 ^ width

/-- **A returned collision**, data of the first challenge and the ticket: of the salt coin's opening the ticket's
manifests state (`CoinBreak`), of the salt, or of the fold of the operands' roots (`AcceptedRun.salt_declared`). -/
def Collides (c1 ticket : Message) : Prop :=
  ∃ c k ps, bytes? c1 = some c ∧ Coins.ofChallenge? c = some k ∧ passesAt c1 ticket = some ps ∧
    ((∃ coins ms, Boundary.bytes.coins c1 = some coins ∧ Boundary.bytes.manifests ticket = some ms ∧
        CoinBreak coins ms k) ∨
      (∃ p ∈ ps, ∃ q ∈ ps, SaltCollision k p.weightsRoot q.weightsRoot) ∨
      ∃ p ∈ ps, ∃ q ∈ ps, FoldCollision p.weightRoots q.weightRoots)

/-! ## One execution -/

theorem coins_bytes {m : Message} {e : EpochCoins} (h : Boundary.bytes.coins m = some e) :
    ∃ c k, bytes? m = some c ∧ Coins.ofChallenge? c = some k := by
  simp only [Boundary.bytes] at h
  cases hb : bytes? m with
  | none => simp [hb] at h
  | some c =>
    cases hk : Coins.ofChallenge? c with
    | none => simp [hb, hk] at h
    | some k => exact ⟨c, k, rfl, hk⟩

theorem passesAt_run (r : AcceptedRun Boundary.bytes P select) :
    passesAt r.transcript.salt r.transcript.ticket = some r.passes := by
  have hm := (planMeans _ _ r.decoded.planned).2.1
  simp only [passesAt, r.decoded.salt_eq, r.decoded.ticket_eq, Option.bind_eq_bind, Option.bind_some]
  exact congrArg Except.toOption hm

theorem openingWords_run (r : AcceptedRun Boundary.bytes P select) {w : Lean.Json} (hw : r.declared.window = some w)
    :
    openingWords width t P select r.transcript.declaration r.transcript.salt r.transcript.ticket r.transcript.sample
      r.transcript.openings = some (openingsOf width t r (declaredRoots w) (code r.decoded.source)) := by
  simp only [openingWords, r.selected, hw, r.decoded.salt_eq, r.decoded.ticket_eq, r.decoded.sample_eq,
    r.decoded.openings_eq, r.decoded.planned, Option.bind_eq_bind, Option.bind_some, Except.toOption]
  rfl

/-- **A deployed accept is a library accept of the induced strategy.** ONE execution, for any prover τ of the deployed
graph, any declaration d and any two challenges: if the deployed graph's run accepts, the declaration states a
version-2 record and the ticket's retained passes have tickets with weight, and the library's words fit its width,
then the library graph's run of `lift τ d` at `wired`, on the library declaration and the same two challenges,
accepts; or a collision fixed by the first challenge and the ticket is returned. No hypothesis on τ. -/
theorem lift_accepts (saltBits sampleBits : ℕ) (pos : 0 < width) (τ : Rounds.Execution.Strategy) (d c1 c2 : Message)
    (ok : deployedVerdict P select saltBits sampleBits τ d c1 c2 = some [true])
    (scope : ∀ tk, τ [[c1]] = some tk → InScope select d c1 tk)
    (fitD : Fits width (declWords select d))
    (fitT : ∀ tk, τ [[c1]] = some tk → Fits width (ticketWords select d c1 tk))
    (fitO : ∀ tk os, τ [[c1]] = some tk → τ [[c1], [c1, c2]] = some os →
      Fits width (openingWords width P.draws P select d c1 tk c2 os)) :
    verdict (wired width P.draws saltBits sampleBits) saltBits sampleBits (lift width P.draws P select τ d) (liftDecl width select d)
        c1 c2 = some [true] ∨
      ∃ tk, τ [[c1]] = some tk ∧ Collides c1 tk := by
  rw [deployedVerdict_eq] at ok
  by_cases h1 : c1.length = saltBits
  swap
  · simp [h1] at ok
  cases e1 : τ [[c1]] with
  | none => simp [h1, e1] at ok
  | some tk =>
  by_cases h2 : c2.length = sampleBits
  swap
  · simp [h1, e1, h2] at ok
  cases e2 : τ [[c1], [c1, c2]] with
  | none => simp [h1, e1, h2, e2] at ok
  | some os =>
  simp only [h1, e1, h2, e2, ite_true, Option.bind_some, Option.some.injEq, List.cons.injEq, and_true] at ok
  obtain ⟨s, hs, acc⟩ := (Option.any_eq_true _ _).1 (show (select d).any _ = true from ok)
  obtain ⟨D⟩ := Boundary.decoded acc
  let r : AcceptedRun Boundary.bytes P select := ⟨⟨d, c1, tk, c2, os⟩, s, hs, D⟩
  obtain ⟨w, ps, hw, version, hpass, hW⟩ := scope tk e1
  have hw' : r.declared.window = some w := by simpa [windowAt, hs] using hw
  have hps : r.passes = ps := Option.some.inj ((passesAt_run P select r).symm.trans hpass)
  subst hps
  obtain ⟨c, k, hc, hk⟩ := coins_bytes D.salt_eq
  rcases refines_declared width r hc hk hw' version hW with yes | coll
  swap
  · refine .inr ⟨tk, rfl, c, k, r.passes, hc, hk, hpass, ?_⟩
    rcases coll with h | h | h
    · exact .inl ⟨_, _, D.salt_eq, D.ticket_eq, h⟩
    · exact .inr (.inl h)
    · exact .inr (.inr h)
  refine .inl ?_
  have hd : declWords select d = some (rootsOf (declaredRoots w)) := by simp [declWords, hw]
  have ht : ticketWords select d c1 tk = some (ticketOf (declaredRoots w) r.passes).words := by
    simp [ticketWords, hw, hpass]
  have ho : openingWords width P.draws P select d c1 tk c2 os =
      some (openingsOf width P.draws r (declaredRoots w) (code D.source)) :=
    openingWords_run width P.draws P select r hw'
  have hsrc : bytes? c2 = some D.source := D.sample_eq
  rw [verdict_eq]
  simp only [h1, h2, ite_true, lift, e1, e2, Option.bind_some, ht, ho, Option.map_some]
  show some [(verdicts _ _ _ _ _ _).isSome] = some [true]
  simp only [verdicts, liftDecl, hd, Option.map_some, Option.getD_some]
  rw [show (wired width P.draws saltBits sampleBits).width = width from rfl, dec_enc pos (fitD _ hd), dec_enc pos (fitT tk e1 _ ht), dec_enc pos (fitO tk os e1 e2 _ ho), checks_wired]
  rw [← h1, ← h2, wireBytes_unword hc, wireBytes_unword hsrc]
  exact congrArg (fun b => some [b]) yes

/-! ## The count -/

/-- **A counted run**: the deployed graph accepts it in scope, its words fit the width, it returns no collision, and the
wrong tiles of the induced strategy hold at least `num x / den` of the tickets, x the run's draws over the bound. -/
def Counted (saltBits sampleBits : ℕ) (sources : List Message) (num : ℕ → ℕ) (den : ℕ) (τ : Rounds.Execution.Strategy)
    (d : Message) (ω : Message × Message) : Prop :=
  deployedVerdict P select saltBits sampleBits τ d ω.1 ω.2 = some [true] ∧
    (∀ tk, τ [[ω.1]] = some tk → InScope select d ω.1 tk ∧ ¬Collides ω.1 tk) ∧
    Fits width (declWords select d) ∧
    (∀ tk, τ [[ω.1]] = some tk → Fits width (ticketWords select d ω.1 tk)) ∧
    (∀ tk os, τ [[ω.1]] = some tk → τ [[ω.1], [ω.1, ω.2]] = some os →
      Fits width (openingWords width P.draws P select d ω.1 tk ω.2 os)) ∧
    Short (wired width P.draws saltBits sampleBits) (lift width P.draws P select τ d) (liftDecl width select d)
      sources num den ω.1 ω.2

/-- The sample idealized at the induced ticket of every first challenge of `C1`. -/
def WithinAt (saltBits sampleBits : ℕ) (sources : List Message) (η : ℕ) (τ : Rounds.Execution.Strategy) (d c1 : Message) :
    Prop :=
  ∀ ticket T, lift width P.draws P select τ d [[c1]] = some ticket → readTicket (dec width ticket) = some T →
    Within (fun c2 => (wired width P.draws saltBits sampleBits).sample (unword c2) T.words
      (total (wired width P.draws saltBits sampleBits) T)) P.draws sources (total (wired width P.draws saltBits sampleBits) T) η

/-- **Pearl+ for any prover of the deployed graph.** COUNT over every first challenge of `C1` and every sample source
of `sources`, for any ONE prover τ of the deployed graph and any declaration d: the counted runs (`Counted`: accepted
by the deployed graph in scope, words that fit the width, no returned collision, and the wrong tiles of the induced
strategy holding at least `num x / den` of the tickets, x the run's draws over the bound) are at most `cap` of den^t
for each first challenge, and η sources for each. Idealized: the deployed sample, read on the library's wire
(`wired`), within η of uniform at every total the induced ticket lays out (`WithinAt`). -/
theorem deployed_count (saltBits sampleBits : ℕ) (pos : 0 < width) (τ : Rounds.Execution.Strategy) (d : Message)
    (C1 sources : List Message) (η : ℕ) (num : ℕ → ℕ) (den cap : ℕ)
    (within : ∀ c1 ∈ C1, WithinAt width P select saltBits sampleBits sources η τ d c1)
    (small : ∀ x, num x ≤ den → miss den (num x) P.draws x ≤ cap) :
    hits (C1.flatMap fun c1 => sources.map (Prod.mk c1))
        (Counted width P select saltBits sampleBits sources num den τ d) * den ^ P.draws ≤
      C1.length * (cap * sources.length + η * den ^ P.draws) := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono_mem _ fun ω _ h => ?_))
    (_root_.Constructions.PearlPlus.headline (S := wired width P.draws saltBits sampleBits)
      (σ := lift width P.draws P select τ d) (d := liftDecl width select d) (sources := sources) saltBits sampleBits C1
      P.draws η num den cap within small)
  obtain ⟨ok, scope, fd, ft, fo, short⟩ := h
  refine ⟨?_, short⟩
  rcases lift_accepts width P select saltBits sampleBits pos τ d ω.1 ω.2 ok
    (fun tk e => (scope tk e).1) fd ft fo with yes | ⟨tk, e, coll⟩
  · exact yes
  · exact absurd coll (scope tk e).2

private theorem sum_mul_le {α : Type} (f : α → ℕ) (K B : ℕ) :
    ∀ l : List α, (∀ a ∈ l, f a * K ≤ B) → (l.map f).sum * K ≤ l.length * B
  | [], _ => by simp
  | a :: l, h => by
    have ha := h a List.mem_cons_self
    have hl := sum_mul_le f K B l fun b m => h b (List.mem_cons_of_mem _ m)
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.succ_mul]
    omega

/-- **The same count where the declaration and the prover depend on the first challenge.** COUNT over every first
challenge of `C1` and every sample source of `sources`: for any family of provers `T c1` and declarations `D c1` of the
deployed graph, as when the deployed prover states the fixed operands' root after seeing the salt coin's commitment,
the counted runs are at most `cap` of den^t for each first challenge, and η sources for each. Idealized as
`deployed_count`. -/
theorem deployed_count_each (saltBits sampleBits : ℕ) (pos : 0 < width) (T : Message → Rounds.Execution.Strategy)
    (D : Message → Message) (C1 sources : List Message) (η : ℕ) (num : ℕ → ℕ) (den cap : ℕ)
    (within : ∀ c1 ∈ C1, WithinAt width P select saltBits sampleBits sources η (T c1) (D c1) c1)
    (small : ∀ x, num x ≤ den → miss den (num x) P.draws x ≤ cap) :
    hits (C1.flatMap fun c1 => sources.map (Prod.mk c1))
        (fun ω => Counted width P select saltBits sampleBits sources num den (T ω.1) (D ω.1) ω) * den ^ P.draws ≤
      C1.length * (cap * sources.length + η * den ^ P.draws) := by
  rw [hits.rows]
  refine sum_mul_le _ _ _ C1 fun c1 m => ?_
  have h := deployed_count width P select saltBits sampleBits pos (T c1) (D c1) [c1] sources η num den cap
    (fun c m' => by rw [List.mem_singleton.mp m']; exact within c1 m) small
  rw [hits.rows] at h
  simpa using h

end Verity.Constructions.Pouw.Refines
