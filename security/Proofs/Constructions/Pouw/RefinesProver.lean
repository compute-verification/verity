import Proofs.Constructions.Pouw.Refines
import constructions.PearlPlus.Headline

/-!
# PoUW, a prover of the deployed graph is a prover of the library's

`deployed_sound` is the library's `headline` at `deployed width P.draws`, a count over library provers on the
library's wire, beside the refinement of every deployed accepted run of any number of retained passes. Not
established: a bound on the sampler's error η; that the salted products are jointly hard, which is Core's question.
Any prover τ of the deployed graph (`deployedGraph`: `Rounds.pouw` with the deployed check on the deployed boundary)
induces a library prover (`lift`) at each declaration: delivered the first challenge, it reads τ's ticket and sends
the library's words of its passes (`ticketOf`); delivered both, it reads τ's openings and sends the library's words of
the tiles the sample draws (`openingWords`). `lift_accepts` (ONE execution): at the same two challenges, a deployed
accept in scope is a library accept of `lift τ d` at `wired`, the deployed scheme reading the library's challenges as
the deployed boundary reads its own, or one of three collisions is returned. `deployed_count` (COUNT): `headline`'s
bound on the counted runs of any prover τ.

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
before its opening, so it may depend on the commitment, which `deployed_count` covers one first challenge at a time
(`C1` a single challenge, any prover and any declaration); and the operands under the
root are the record's, tied to it up to a fold collision; the salt coin reaches the prover at its opening and its
manifests relay it, where the deployed boundary hands the prover c1; the two runs are joined by the commitment the
verifier's device keeps; the sample is the deployed `drawKey` of the fresh bytes on the run's commitment and its
streams, a hash of the second challenge, which `Within` idealizes at η; and the claim of the tiles over their bound is
a message of its own after the sample, which an accepted run fixes from the openings. Not established here: that a
prover of the lists' run induces a prover of the deployed graph with the same accepted runs.

## The wire

`wired width t saltBits sampleBits` is `deployed width t` reading the library's challenges as the deployed check reads
its own: a challenge's word is turned back into its bits at its width and read as bytes (`wireBytes`), so the library's
salt and sample at a challenge are the deployed ones at the same challenge (`checks_wired`, `wireBytes_unword`).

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
open _root_.Constructions
open _root_.Constructions.Common (unword enc dec dec_enc)
open _root_.Constructions.PearlPlus (Ask checks coins verdict verdict_eq accepts verdicts Short Within
  miss readTicket total picks unframes)

/-! ## The library's provers -/

/-- **Pearl+ at the deployed primitives.** COUNT over every first challenge of `C1` and every sample source of
`sources`, for any ONE prover σ of Core's execution and any declaration d: at `deployed width P.draws`, the runs
accepted while the wrong tiles hold at least `num x / den` of the tickets, x the run's draws over the bound, are at most
`cap` of den^t for each first challenge, and η sources for each (`headline`). And ONE execution: every accepted run of the
deployed boundary on a version-2 record, whose tickets hold weight, is accepted by the library's
check on the words read from it at the same scheme, or exhibits one of three collisions (`refines_declared`).
Idealized: the deployed sample within η of uniform at every total σ's tickets lay out (`within`). -/
theorem deployed_sound (width : ℕ) {P : Params} {select : Rounds.Message → Option Declaration}
    (saltBits sampleBits : ℕ) (σ : Rounds.Execution.Strategy) (d : Rounds.Message) (C1 sources : List Rounds.Message)
    (η : ℕ) (num : ℕ → ℕ) (den cap : ℕ)
    (within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (Common.dec width ticket) = some T →
      Within (fun c2 => (deployed width P.draws).sample (Common.unword c2) T.words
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
        r.CoinBreak k ∨
        (saltBreak k r.passes).isSome = true ∨
        (foldBreak r.passes).isSome = true :=
  ⟨PearlPlus.headline saltBits sampleBits C1 P.draws η num den cap within small,
    fun r _ _ hc hk _ hw version hW => refines_declared width r hc hk hw version hW⟩

/-! ## Words on the library's wire -/

theorem unword_cons (b : Bool) (bs : Message) : unword (b :: bs) = 2 * unword bs + b.toNat := rfl

theorem word_succ (w n : ℕ) : Common.word (w + 1) n = n.testBit 0 :: Common.word w (n / 2) := by
  simp only [Common.word, List.range_succ_eq_map, List.map_cons, List.map_map]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  simp [Nat.testBit_add_one]

/-- A challenge is its word's bits at its own width. -/
theorem word_unword : ∀ m : Message, Common.word m.length (unword m) = m
  | [] => rfl
  | b :: bs => by
    rw [List.length_cons, word_succ, unword_cons]
    have h0 : (2 * unword bs + b.toNat).testBit 0 = b := by
      cases b <;> simp [Nat.testBit_zero, Nat.mul_mod_right, Nat.add_mod]
    have h1 : (2 * unword bs + b.toNat) / 2 = unword bs := by cases b <;> (simp; try omega)
    rw [h0, h1, word_unword bs]

/-! ## The deployed scheme on the library's challenges -/

/-- A challenge's word as the bytes of its bits at width `n` (`bytes?`, the deployed boundary's reading). -/
def wireBytes (n x : ℕ) : ByteArray := (bytes? (Common.word n x)).getD .empty

theorem wireBytes_unword {m : Message} {b : ByteArray} (h : bytes? m = some b) : wireBytes m.length (unword m) = b := by
  simp [wireBytes, word_unword, h]

/-- **The deployed scheme on the library's wire**: `deployed width t`, its salt and its sample reading each challenge's
word as the deployed boundary reads the challenge, its bits at their width as bytes. -/
noncomputable def wired (width t saltBits sampleBits : ℕ) : PearlPlus.Scheme :=
  { deployed width t with
    salt := fun coin => (deployed width t).salt (code (wireBytes saltBits coin))
    sample := fun source => (deployed width t).sample (code (wireBytes sampleBits source)) }

/-- The check opens a list of rows by the scheme's `opens` alone. -/
theorem opensAll_congr {S S' : PearlPlus.Scheme} (h : S.opens = S'.opens) :
    PearlPlus.opensAll S = PearlPlus.opensAll S' := by
  funext d r is os
  induction is generalizing os <;> cases os <;> simp_all [PearlPlus.opensAll]

theorem checks_wired (width t saltBits sampleBits : ℕ) (roots : List ℕ) (coin : ℕ) (ticket : List ℕ) (source : ℕ)
    (openings : List ℕ) : checks (wired width t saltBits sampleBits) roots coin ticket source openings =
      checks (deployed width t) roots (code (wireBytes saltBits coin)) ticket (code (wireBytes sampleBits source))
        openings := by
  have e : PearlPlus.opensAll (wired width t saltBits sampleBits) = PearlPlus.opensAll (deployed width t) :=
    opensAll_congr rfl
  unfold checks PearlPlus.tileCheck
  rw [e]
  rfl

/-! ## The deployed graph against any prover -/

/-- **The deployed graph**: Core's `Rounds.pouw`, the challenges `saltBits` and `sampleBits` wide, its test the deployed
check on the deployed boundary (`pearl Boundary.bytes`). The prover's two messages are any prover's. -/
def deployedGraph (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ) : Graph Ask 1 :=
  pearl Boundary.bytes P select "prover" "verifier" (Ask.work "prover") (Ask.salt "verifier", saltBits)
    (Ask.sample "verifier", sampleBits) (fun _ _ => none) (fun _ _ _ => none)

/-- The verdict of a prover's run of the deployed graph on a declaration under the two challenges. -/
def deployedVerdict (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ) (τ : Rounds.Execution.Strategy)
    (d c1 c2 : Message) : Option Message :=
  ((τ.play "prover" (coins c1 c2) (deployedGraph P select saltBits sampleBits) (fun _ => some d)).run []).1 ()

/-- **The run of the deployed graph against any prover**, in closed form: delivered the first challenge, the prover
replies with the ticket; delivered both, with the openings; the verdict is the deployed test of the five messages. -/
theorem deployedVerdict_eq (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ)
    (τ : Rounds.Execution.Strategy) (d c1 c2 : Message) : deployedVerdict P select saltBits sampleBits τ d c1 c2 =
      if c1.length = saltBits then (τ [[c1]]).bind fun ticket =>
        if c2.length = sampleBits then (τ [[c1], [c1, c2]]).bind fun openings =>
          some [Rounds.onStatement select (Boundary.bytes.accepts P) [d, c1, ticket, c2, openings]] else none
      else none := by
  simp only [deployedVerdict, deployedGraph, pearl, Rounds.pouw, Rounds.Execution.Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldM, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Rounds.Execution.Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Action.challenge, Action.reply, Action.reply₂, Action.test, Action.ofFn, Action.respond,
    PrivateInput.respond, coins, delivered, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits
  · simp only [h1, ite_true, Option.bind_some]
    cases e1 : τ [[c1]] with
    | none => simp
    | some ticket =>
      by_cases h2 : c2.length = sampleBits
      · simp only [h2, ite_true, Option.bind_some]
        cases e2 : τ [[c1], [c1, c2]] with
        | none => simp [e2]
        | some openings => simp [e2]
      · simp [h2]
  · simp [h1]

variable (width t : ℕ) (P : Params) (select : Message → Option Declaration)

/-! ## The induced prover -/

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
      | none => default)).map PearlPlus.TileOpening.words))

/-- The library's declaration message. -/
def liftDecl (d : Message) : Message := ((declWords select d).map (enc width)).getD []

/-- **The library prover a deployed prover induces** at declaration d: it runs τ on what it is delivered, which is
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
      (saltBreak k ps).isSome = true ∨
      (foldBreak ps).isSome = true)

/-! ## One execution -/

theorem passesAt_run (r : AcceptedRun Boundary.bytes P select) :
    passesAt r.transcript.salt r.transcript.ticket = some r.passes := by
  have hm := (planMeans _ _ r.decoded.planned).2.1
  simp only [passesAt, r.decoded.salt_eq, r.decoded.ticket_eq, Option.bind_eq_bind, Option.bind_some]
  exact congrArg Except.toOption hm

theorem openingWords_run (r : AcceptedRun Boundary.bytes P select) {w : Lean.Json} (hw : r.declared.window = some w) :
    openingWords width t P select r.transcript.declaration r.transcript.salt r.transcript.ticket r.transcript.sample
      r.transcript.openings = some (openingsOf width t r (declaredRoots w) (code r.decoded.source)) := by
  simp only [openingWords, r.selected, hw, r.decoded.salt_eq, r.decoded.ticket_eq, r.decoded.sample_eq,
    r.decoded.openings_eq, r.decoded.planned, Option.bind_eq_bind, Option.bind_some, Except.toOption]
  rfl

/-- **An accept of Core's graph is a run of its prover**: where the deployed graph's run against any prover τ of Core's
execution accepts at two challenges, τ, as a Pearl+ prover (`TicketProver.ofGeneral`), has an accepted run on them, the
runs `sound_play_joint`, `sound_play_joint_declared` and `sound_tied` speak of. ONE execution. -/
theorem runs_of_verdict {saltBits sampleBits : ℕ} {τ : Rounds.Execution.Strategy} {d c1 c2 : Message}
    (ok : deployedVerdict P select saltBits sampleBits τ d c1 c2 = some [true]) :
    ∃ r : AcceptedRun Boundary.bytes P select, (TicketProver.ofGeneral τ).runs d c1 r ∧ r.transcript.sample = c2 ∧
      c1.length = saltBits ∧ c2.length = sampleBits := by
  rw [deployedVerdict_eq] at ok
  split at ok <;> [rename_i h1; cases ok]
  obtain ⟨tk, e1, ok⟩ := Option.bind_eq_some_iff.1 ok
  split at ok <;> [rename_i h2; cases ok]
  obtain ⟨os, e2, ok⟩ := Option.bind_eq_some_iff.1 ok
  have ok : onStatement select (Boundary.bytes.accepts P) [d, c1, tk, c2, os] = true := by simpa using ok
  obtain ⟨s, hs, acc⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨D⟩ := Boundary.decoded acc
  exact ⟨⟨⟨d, c1, tk, c2, os⟩, s, hs, D⟩, ⟨rfl, rfl, e1, e2⟩, rfl, h1, h2⟩

/-- **A deployed accept is a library accept of the induced prover.** ONE execution, for any prover τ of the deployed
graph, any declaration d and any two challenges: if the deployed graph's run accepts, the declaration states a
version-2 record and the ticket's retained passes have tickets with weight, and the library's words fit its width,
then the library graph's run of `lift τ d` at `wired`, on the library declaration and the same two challenges,
accepts; or a collision fixed by the first challenge and the ticket is returned. No hypothesis on τ. -/
theorem lift_accepts (saltBits sampleBits : ℕ) (pos : 0 < width) (τ : Rounds.Execution.Strategy) (d c1 c2 : Message)
    (ok : deployedVerdict P select saltBits sampleBits τ d c1 c2 = some [true])
    (scope : ∀ tk, τ [[c1]] = some tk → InScope select d c1 tk) (fitD : Fits width (declWords select d))
    (fitT : ∀ tk, τ [[c1]] = some tk → Fits width (ticketWords select d c1 tk))
    (fitO : ∀ tk os, τ [[c1]] = some tk → τ [[c1], [c1, c2]] = some os →
      Fits width (openingWords width P.draws P select d c1 tk c2 os)) :
    verdict (wired width P.draws saltBits sampleBits) saltBits sampleBits (lift width P.draws P select τ d)
        (liftDecl width select d) c1 c2 = some [true] ∨
      ∃ tk, τ [[c1]] = some tk ∧ Collides c1 tk := by
  obtain ⟨⟨⟨d, c1, tk, c2, os⟩, s, hs, D⟩, ⟨ed, es, e1, e2⟩, ec, h1, h2⟩ := runs_of_verdict P select ok
  dsimp only [TicketProver.ofGeneral] at ed es e1 e2 ec
  subst ed es ec
  let r : AcceptedRun Boundary.bytes P select := ⟨⟨d, c1, tk, c2, os⟩, s, hs, D⟩
  obtain ⟨w, ps, hw, version, hpass, hW⟩ := scope tk e1
  have hw' : r.declared.window = some w := by simpa [windowAt, hs] using hw
  have hps : r.passes = ps := Option.some.inj ((passesAt_run P select r).symm.trans hpass)
  subst hps
  obtain ⟨c, k, hc, hk, -⟩ := coins_bytes D.salt_eq
  rcases refines_declared width r hc hk hw' version hW with yes | coll
  swap
  · exact .inr ⟨tk, e1, c, k, r.passes, hc, hk, hpass, coll.imp_left fun h => ⟨_, _, D.salt_eq, D.ticket_eq, h⟩⟩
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
  rw [show (wired width P.draws saltBits sampleBits).width = width from rfl, dec_enc pos (fitD _ hd),
    dec_enc pos (fitT tk e1 _ ht), dec_enc pos (fitO tk os e1 e2 _ ho), checks_wired, ← h1, ← h2,
    wireBytes_unword hc, wireBytes_unword hsrc]
  exact congrArg (fun b => some [b]) yes

/-! ## The count -/

/-- **A counted run**: the deployed graph accepts it in scope, its words fit the width, it returns no collision, and the
wrong tiles of the induced prover hold at least `num x / den` of the tickets, x the run's draws over the bound. -/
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
prover holding at least `num x / den` of the tickets, x the run's draws over the bound) are at most `cap` of den^t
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
    (PearlPlus.headline (S := wired width P.draws saltBits sampleBits)
      (σ := lift width P.draws P select τ d) (d := liftDecl width select d) (sources := sources) saltBits sampleBits C1
      P.draws η num den cap within small)
  obtain ⟨ok, scope, fd, ft, fo, short⟩ := h
  refine ⟨?_, short⟩
  rcases lift_accepts width P select saltBits sampleBits pos τ d ω.1 ω.2 ok
    (fun tk e => (scope tk e).1) fd ft fo with yes | ⟨tk, e, coll⟩
  · exact yes
  · exact absurd coll (scope tk e).2

end Verity.Constructions.Pouw.Refines
