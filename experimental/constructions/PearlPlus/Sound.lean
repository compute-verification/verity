import constructions.PearlPlus.Honest
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout, and no
    assumption: the run against any strategy in closed form, what is fixed before each challenge, the
    equations of the drawn tiles, and the one break returned, of the commitment. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity.Security

variable (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message)

/-- **The run of the graph against any prover.** The prover is delivered the first challenge and
    replies with the ticket; it is then delivered both challenges and replies with the openings; the
    verdict is the check of the five messages. A challenge of the wrong width or a missing reply ends
    the run with no verdict. -/
theorem verdict_eq : verdict S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then (σ [[c1]]).bind fun ticket =>
      if c2.length = sampleBits then (σ [[c1], [c1, c2]]).bind fun openings =>
        some [accepts S d c1 ticket c2 openings] else none
    else none := by
  simp only [verdict, graph, Rounds.pouw, Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldM, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Action.challenge, Action.reply, Action.reply₂, Action.test, Action.ofFn, Action.respond,
    PrivateInput.respond, coins, delivered, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits
  · simp only [h1, ite_true, Option.bind_some]
    cases e1 : σ [[c1]] with
    | none => simp
    | some ticket =>
      by_cases h2 : c2.length = sampleBits
      · simp only [h2, ite_true, Option.bind_some]
        cases e2 : σ [[c1], [c1, c2]] with
        | none => simp [e2]
        | some openings => simp [e2, test]
      · simp [h2]
  · simp [h1]

/-- The prover's replies in the run's log, in order: the ticket, then the openings. -/
def said : List (Option Message) :=
  replies "prover" ((σ.play "prover" (coins c1 c2) (graph S "prover" "verifier" saltBits sampleBits)
    (fun _ => some d)).run []).2

/-- The ticket of the run: the prover's first reply in the log. -/
def ticketOf : Option Message := ((said S saltBits sampleBits σ d c1 c2)[0]?).join

theorem ticketOf_eq : ticketOf S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then σ [[c1]] else none := by
  simp only [ticketOf, said, graph, Rounds.pouw, Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldM, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Action.challenge, Action.reply, Action.reply₂, Action.test, Action.ofFn, Action.respond,
    PrivateInput.respond, coins, delivered, replies, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits
  · cases e1 : σ [[c1]] <;> by_cases h2 : c2.length = sampleBits <;> simp [h1, e1, h2]
  · simp [h1]

/-- **The ticket is fixed before the sample.** Over the runs of one prover as the two challenges vary,
    the ticket read off the run's log is fixed by the first challenge alone. With it are fixed the
    tiles it lays out, their tickets, and the salt, which the check computes from the first challenge
    and the declaration. The openings may depend on both challenges. -/
theorem ticket_fixed : FixedBy (fun ω : Message × Message => ω.1)
    (fun ω => ticketOf S saltBits sampleBits σ d ω.1 ω.2) := by
  intro u v same
  simp only [ticketOf_eq]
  rw [show u.1 = v.1 from same]

variable {S} {d c1 c2}

/-- A sequence of checks that all pass: each item has its result. -/
private theorem mapM_mem {α β : Type} (f : α → Option β) : ∀ (l : List α) (bs : List β),
    l.mapM f = some bs → ∀ x ∈ l, ∃ b, f x = some b
  | [], _, _, _, m => nomatch m
  | a :: l, bs, h, x, m => by
    rw [List.mapM_cons] at h
    cases ha : f a with
    | none => simp [ha] at h
    | some b =>
      cases hl : l.mapM f with
      | none => simp [ha, hl] at h
      | some bs' =>
        rcases List.mem_cons.mp m with rfl | m
        · exact ⟨b, ha⟩
        · exact mapM_mem f l bs' hl x m

/-- What a successful reading of a run holds: the ticket and the openings parse, the ticket has
    tickets, there is one opening for each ticket drawn, and each drawn tile's check passes. -/
theorem verdicts_some {ticket openings : Message} {vs : List Bool}
    (h : verdicts S d c1 ticket c2 openings = some vs) :
    ∃ T fs, readTicket (dec S.width ticket) = some T ∧ frames (dec S.width openings) = some fs ∧
      0 < total S T ∧ fs.length = (picks S T (unword c2)).length ∧
      ((picks S T (unword c2)).zip fs).mapM (fun x : Nat × List Nat =>
        tileCheck S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T x.1 x.2) = some vs := by
  unfold verdicts checks at h
  cases hT : readTicket (dec S.width ticket) with
  | none => simp [hT] at h
  | some T =>
    cases hf : frames (dec S.width openings) with
    | none => simp [hT, hf] at h
    | some fs =>
      simp only [hT, hf, Option.bind_eq_bind, Option.bind_some] at h
      split at h
      · next ok => exact ⟨T, fs, rfl, rfl, ok.1, ok.2, h⟩
      · cases h

/-- **A tile's check is its equation**, of the opening read from the words sent. -/
theorem tileCheck_equation {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ o, Equation S roots salt T u o inBound := by
  unfold tileCheck at h
  cases ht : (tiles S T)[u]? with
  | none => simp [ht] at h
  | some cg =>
    obtain ⟨c, g⟩ := cg
    cases hr : roots[c.operand]? with
    | none => simp [ht, hr] at h
    | some rootB =>
      cases ho : readOpening g.rows.length g.cols.length ws with
      | none => simp [ht, hr, ho] at h
      | some o =>
        cases hp : S.product salt rootB c.shape g (o.a.map (·.1)) (o.b.map (·.1)) with
        | none => simp [ht, hr, ho, hp] at h
        | some words =>
          simp only [ht, hr, ho, hp, Option.bind_eq_bind, Option.bind_some] at h
          split at h
          · next ok =>
            simp only [Bool.and_eq_true] at ok
            exact ⟨o, c, g, rootB, words, ht, hr, ok.1.1.1, ok.1.1.2, hp, ok.1.2, ok.2, Option.some.inj h⟩
          · cases h

/-- **What an accepted run holds.** ONE execution, any prover; no assumption. The ticket is the
    prover's reply to the first challenge and the openings its reply to both; the ticket parses and
    has tickets; and every tile the sample draws satisfies its equation, at the salt of the first
    challenge and the declared roots, on an opening the prover sent. It says nothing of a tile the
    sample did not draw. -/
theorem accepted (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    ∃ ticket openings T, σ [[c1]] = some ticket ∧ σ [[c1], [c1, c2]] = some openings ∧
      ticketOf S saltBits sampleBits σ d c1 c2 = some ticket ∧
      readTicket (dec S.width ticket) = some T ∧ 0 < total S T ∧
      accepts S d c1 ticket c2 openings = true ∧
      ∀ u ∈ picks S T (unword c2), ∃ o inBound,
        Equation S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o inBound := by
  rw [verdict_eq] at ok
  by_cases h1 : c1.length = saltBits
  · cases e1 : σ [[c1]] with
    | none => simp [h1, e1] at ok
    | some ticket =>
      by_cases h2 : c2.length = sampleBits
      · cases e2 : σ [[c1], [c1, c2]] with
        | none => simp [h1, e1, h2, e2] at ok
        | some openings =>
          simp [h1, e1, h2, e2] at ok
          have yes := ok
          unfold accepts at ok
          obtain ⟨vs, hv⟩ := Option.isSome_iff_exists.mp ok
          obtain ⟨T, fs, hT, -, pos, len, all⟩ := verdicts_some hv
          refine ⟨ticket, openings, T, rfl, rfl, by simp [ticketOf_eq, h1, e1], hT, pos, yes, fun u mem => ?_⟩
          obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem mem
          have at_ : ((picks S T (unword c2))[j], fs[j]'(len ▸ lt)) ∈ (picks S T (unword c2)).zip fs := by
            refine List.mem_iff_getElem.mpr ⟨j, by simp [len, lt], ?_⟩
            simp
          obtain ⟨b, hb⟩ := mapM_mem _ _ _ all _ at_
          obtain ⟨o, eq⟩ := tileCheck_equation hb
          exact ⟨o, b, eq⟩
      · simp [h1, e1, h2] at ok
  · simp [h1] at ok

/-- Two openings of one root in one domain at one position: a value and its path each. -/
structure Pair where
  domain : List Nat
  root : Nat
  position : Nat
  value : List Nat
  path : List Nat
  value' : List Nat
  path' : List Nat
  deriving DecidableEq, Repr

/-- **A collision of the commitment**: the pair's two values differ and both open its root at its
    position in its domain. -/
def Pair.Collides (S : Scheme) (p : Pair) : Prop :=
  p.value ≠ p.value' ∧ S.opens p.domain p.root p.position p.value p.path = true ∧
    S.opens p.domain p.root p.position p.value' p.path' = true

instance (S : Scheme) (p : Pair) : Decidable (p.Collides S) := by
  unfold Pair.Collides; infer_instance

/-- The first position at which two sequences of openings of one root give different values. -/
def firstPair (domain : List Nat) (root : Nat) :
    List Nat → List (List Nat × List Nat) → List (List Nat × List Nat) → Option Pair
  | i :: is, (v, π) :: os, (v', π') :: os' =>
    if v = v' then firstPair domain root is os os' else some ⟨domain, root, i, v, π, v', π'⟩
  | _, _, _ => none

/-- The pair two openings of tile u give: the first row of A they open differently, else the first
    of B. -/
def bindPair (S : Scheme) (roots : List Nat) (salt : Nat) (T : Ticket) (u : Nat) (o o' : Opening) :
    Option Pair := do
  let (c, g) ← (tiles S T)[u]?
  let rootB ← roots[c.operand]?
  (firstPair (domainA salt c) c.rootA g.rows o.a o'.a).or (firstPair (domainB c) rootB g.cols o.b o'.b)

private theorem firstPair_none (domain : List Nat) (root : Nat) : ∀ (is : List Nat)
    (os os' : List (List Nat × List Nat)),
    opensAll S domain root is os = true → opensAll S domain root is os' = true →
    firstPair domain root is os os' = none → os.map (·.1) = os'.map (·.1)
  | [], [], [], _, _, _ => rfl
  | i :: is, (v, π) :: os, (v', π') :: os', h, h', e => by
    simp only [opensAll, Bool.and_eq_true] at h h'
    simp only [firstPair] at e
    split at e
    · simp [*, firstPair_none domain root is os os' h.2 h'.2 e]
    · cases e
  | [], _ :: _, _, h, _, _ => by simp [opensAll] at h
  | [], [], _ :: _, _, h, _ => by simp [opensAll] at h
  | _ :: _, [], _, h, _, _ => by simp [opensAll] at h
  | _ :: _, _ :: _, [], _, h, _ => by simp [opensAll] at h

private theorem firstPair_collides (domain : List Nat) (root : Nat) : ∀ (is : List Nat)
    (os os' : List (List Nat × List Nat)) (p : Pair),
    opensAll S domain root is os = true → opensAll S domain root is os' = true →
    firstPair domain root is os os' = some p → p.Collides S
  | i :: is, (v, π) :: os, (v', π') :: os', p, h, h', e => by
    simp only [opensAll, Bool.and_eq_true] at h h'
    simp only [firstPair] at e
    split at e
    · exact firstPair_collides domain root is os os' p h.2 h'.2 e
    · cases e
      exact ⟨by assumption, h.1, h'.1⟩
  | [], _, _, _, _, _, e => by simp [firstPair] at e
  | _ :: _, [], _, _, _, _, e => by simp [firstPair] at e
  | _ :: _, _ :: _, [], _, _, _, e => by simp [firstPair] at e

/-- **Two openings of one tile show the same rows, or return a collision.** ONE pair of openings
    under one ticket. Either they open the same rows of A and of B, and then the same words and the
    same verdict on the bound, or `bindPair` of the two, the first row they open differently, is a
    collision of the commitment. -/
theorem equation_binds {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {o o' : Opening}
    {b b' : Bool} (h : Equation S roots salt T u o b) (h' : Equation S roots salt T u o' b') :
    (o.a.map (·.1) = o'.a.map (·.1) ∧ o.b.map (·.1) = o'.b.map (·.1) ∧ b = b') ∨
      ∃ p, bindPair S roots salt T u o o' = some p ∧ p.Collides S := by
  obtain ⟨c, g, rootB, words, ht, hr, ha, hb, hp, -, -, hw⟩ := h
  obtain ⟨c', g', rootB', words', ht', hr', ha', hb', hp', -, -, hw'⟩ := h'
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ht.symm.trans ht'))
  cases Option.some.inj (hr.symm.trans hr')
  have pair : bindPair S roots salt T u o o' =
      (firstPair (domainA salt c) c.rootA g.rows o.a o'.a).or (firstPair (domainB c) rootB g.cols o.b o'.b) := by
    simp [bindPair, ht, hr]
  cases ea : firstPair (domainA salt c) c.rootA g.rows o.a o'.a with
  | some p => exact .inr ⟨p, by simp [pair, ea], firstPair_collides _ _ _ _ _ p ha ha' ea⟩
  | none =>
    cases eb : firstPair (domainB c) rootB g.cols o.b o'.b with
    | some p => exact .inr ⟨p, by simp [pair, ea, eb], firstPair_collides _ _ _ _ _ p hb hb' eb⟩
    | none =>
      have ea' := firstPair_none _ _ _ _ _ ha ha' ea
      have eb' := firstPair_none _ _ _ _ _ hb hb' eb
      refine .inl ⟨ea', eb', ?_⟩
      rw [ea', eb'] at hp
      cases Option.some.inj (hp.symm.trans hp')
      exact hw.symm.trans hw'

end Constructions.PearlPlus
