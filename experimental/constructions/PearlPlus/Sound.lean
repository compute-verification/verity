import security.Proofs.Protocols.Recursion
import constructions.PearlPlus.Honest
import constructions.Common.Break
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout; no
    assumption. The run in closed form, what is fixed before each challenge, the equations of the drawn
    tiles, and the one break returned, of the commitment. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity.Security

variable (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message)

theorem graph_eq (p v : Party) :
    graph S p v saltBits sampleBits =
    pouw p v (.work p) (.salt v, saltBits) (.sample v, sampleBits) (Witness.form S) (Witness.openings S)
      (test S) := rfl

/-- The library and the deployed verifier differ in the format of the messages they check.
    The delivery order, challenge lengths and behavior on abort are the same. -/
theorem run_pouw (form : Witness → Message → Option Message)
    (opening : Witness → Message → Message → Option Message) (check : List Message → Bool) :
    outcome σ "prover" (coins c1 c2) d
      (pouw "prover" "verifier" (Ask.work "prover") (.salt "verifier",saltBits)
        (.sample "verifier",sampleBits) form opening check) =
    if c1.length = saltBits then (σ [[c1]]).bind fun ticket =>
      if c2.length = sampleBits then (σ [[c1], [c1, c2]]).bind fun openings =>
        some [check [d,c1,ticket,c2,openings]] else none
    else none := by
  simp only [outcome, outcomeOf, Rounds.pouw_eq, Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldActions_action,Verity.Dataflow.foldActions_ret, Verity.Dataflow.rewire]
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
        | some openings => simp [e2]
      · simp [h2]
  · simp [h1]

/-- **The run of the graph against any prover**, in closed form: the ticket replies to the first
    challenge, the openings to both, and the verdict is the check of the five messages. A challenge of
    the wrong width or a missing reply ends the run with no verdict. -/
theorem verdict_eq : verdict S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then (σ [[c1]]).bind fun ticket =>
      if c2.length = sampleBits then (σ [[c1], [c1, c2]]).bind fun openings =>
        some [accepts S d c1 ticket c2 openings] else none
    else none := by
  rw [verdict, graph_eq, run_pouw]
  rfl

/-- The ticket of the run: the prover's first reply in the log. -/
def ticketOf : Option Message :=
  ((replies "prover" ((σ.play "prover" (coins c1 c2) (graph S "prover" "verifier" saltBits sampleBits)
    (fun _ => some d)).run []).2)[0]?).join

theorem ticketOf_eq : ticketOf S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then σ [[c1]] else none := by
  simp only [ticketOf, graph_eq, Rounds.pouw_eq, Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldActions_action,Verity.Dataflow.foldActions_ret, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Action.challenge, Action.reply, Action.reply₂, Action.test, Action.ofFn, Action.respond,
    PrivateInput.respond, coins, delivered, replies, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits
  · cases e1 : σ [[c1]] <;> by_cases h2 : c2.length = sampleBits <;> simp [h1, e1, h2]
  · simp [h1]

/-- **The ticket is fixed before the sample.** Over the runs of one prover as the two challenges vary,
    the ticket read off the run's log is fixed by the first challenge alone. -/
theorem ticket_fixed : FixedBy (fun ω : Message × Message => ω.1)
    (fun ω => ticketOf S saltBits sampleBits σ d ω.1 ω.2) := by
  intro u v same
  simp only [ticketOf_eq]
  rw [show u.1 = v.1 from same]

variable {S} {d c1 c2}

/-- A sequence of checks that all pass: each item has its result, in order. -/
theorem mapM_eq_some {α β : Type} {f : α → Option β} {l : List α} {bs : List β} :
    l.mapM f = some bs ↔ l.map f = bs.map some := by
  have : l.mapM f = (l.map f).mapM id := by rw [List.mapM_map]; rfl
  rw [this]
  exact ⟨eq_map_some, fun e => e ▸ mapM_map_some bs⟩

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

/-- **The input bits acceptance checks, for one tile.** ONE execution; no assumption. A tile's check passes
    on the opening the verifier reads from the words sent (the rows of A and of B, their paths, the leaf's
    blind and path), and that opening satisfies the tile's equation. The tile's words are recomputed from
    those rows and the salt, never read. -/
theorem tileCheck_opening {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ c g o, (tiles S T)[u]? = some (c, g) ∧ readTileOpening g.rows.length g.cols.length ws = some o ∧
      Tile.Holds S roots salt T u o inBound := by
  unfold tileCheck at h
  cases ht : (tiles S T)[u]? with
  | none => simp [ht] at h
  | some cg =>
    obtain ⟨c, g⟩ := cg
    cases hr : roots[c.operand]? with
    | none => simp [ht, hr] at h
    | some rootB =>
      cases ho : readTileOpening g.rows.length g.cols.length ws with
      | none => simp [ht, hr, ho] at h
      | some o =>
        cases hp : S.product salt rootB c.shape g (o.a.map (·.1)) (o.b.map (·.1)) with
        | none => simp [ht, hr, ho, hp] at h
        | some words =>
          simp only [ht, hr, ho, hp, Option.bind_eq_bind, Option.bind_some] at h
          split at h
          · next ok =>
            simp only [Bool.and_eq_true] at ok
            exact ⟨c, g, o, rfl, ho,
              c, g, rootB, words, ht, hr, ok.1.1.1, ok.1.1.2, hp, ok.1.2, ok.2, Option.some.inj h⟩
          · cases h

/-- **A tile's check is its equation**, of the opening read from the words sent. -/
theorem Tile.accepts_holds {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ o, Tile.Holds S roots salt T u o inBound := by
  obtain ⟨_, _, o, _, _, eq⟩ := tileCheck_opening h
  exact ⟨o, eq⟩

/-- **What an accepted run holds.** ONE execution, any prover; no assumption. Every tile the sample
    draws satisfies its equation, at the salt of the first challenge and the declared roots, on an
    opening the prover sent. It says nothing of a tile not drawn. -/
theorem accepted (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    ∃ ticket openings T, σ [[c1]] = some ticket ∧ σ [[c1], [c1, c2]] = some openings ∧
      ticketOf S saltBits sampleBits σ d c1 c2 = some ticket ∧
      readTicket (dec S.width ticket) = some T ∧ 0 < total S T ∧
      accepts S d c1 ticket c2 openings = true ∧
      ∀ u ∈ picks S T (unword c2), ∃ o inBound,
        Tile.Holds S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o inBound := by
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
          obtain ⟨b, -, hb⟩ := List.mem_map.mp (mapM_eq_some.mp all ▸ List.mem_map_of_mem at_)
          obtain ⟨o, eq⟩ := Tile.accepts_holds hb.symm
          exact ⟨o, b, eq⟩
      · simp [h1, e1, h2] at ok
  · simp [h1] at ok

/-- **The finder of a tree's break**, on two sequences of openings of one root: the first position at which
    the two values differ and both open, as a collision of the commitment, or none. -/
def findTreeBreak (S : Scheme) (domain : List Nat) (root : Nat) :
    List Nat → List (List Nat × List Nat) → List (List Nat × List Nat) → Option (Common.Opened S.opens)
  | i :: is, (v, π) :: os, (v', π') :: os' =>
    (Collision.between _ (domain, root, i) v π v' π').or (findTreeBreak S domain root is os os')
  | _, _, _ => none

/-- **The finder of a tile's break**, on two openings of tile u: the first row of A they open differently,
    else the first of B, as a collision of the commitment, or none. -/
def findBreak (S : Scheme) (roots : List Nat) (salt : Nat) (T : Ticket) (u : Nat) (o o' : TileOpening) :
    Option (Common.Opened S.opens) := do
  let (c, g) ← (tiles S T)[u]?
  let rootB ← roots[c.operand]?
  (findTreeBreak S (domainA salt c) c.rootA g.rows o.a o'.a).or (findTreeBreak S (domainB c) rootB g.cols o.b o'.b)

/-- Two sequences of openings that both open and do not show the same values make the finder return a break. -/
theorem findTreeBreak_isSome (domain : List Nat) (root : Nat) : ∀ (is : List Nat)
    (os os' : List (List Nat × List Nat)),
    opensAll S domain root is os = true → opensAll S domain root is os' = true →
    os.map (·.1) ≠ os'.map (·.1) → (findTreeBreak S domain root is os os').isSome = true
  | [], [], [], _, _, ne => absurd rfl ne
  | i :: is, (v, π) :: os, (v', π') :: os', h, h', ne => by
    simp only [opensAll, Bool.and_eq_true] at h h'
    rw [findTreeBreak, Option.isSome_or, Bool.or_eq_true]
    by_cases same : v = v'
    · exact .inr (findTreeBreak_isSome domain root is os os' h.2 h'.2 fun e => ne (by simp [same, e]))
    · exact .inl (Collision.between_isSome same h.1 h'.1)
  | [], _ :: _, _, h, _, _ => by simp [opensAll] at h
  | [], [], _ :: _, _, h, _ => by simp [opensAll] at h
  | _ :: _, [], _, h, _, _ => by simp [opensAll] at h
  | _ :: _, _ :: _, [], _, h, _ => by simp [opensAll] at h

/-- The break the finder returns is of an opening of each sequence, at the root and in the domain given. -/
theorem findTreeBreak_mem (domain : List Nat) (root : Nat) : ∀ (is : List Nat)
    (os os' : List (List Nat × List Nat)) {c : Common.Opened S.opens},
    findTreeBreak S domain root is os os' = some c →
    (∃ i ∈ is, c.commitment = (domain, root, i)) ∧ (c.left, c.leftOpening) ∈ os ∧ (c.right, c.rightOpening) ∈ os'
  | i :: is, (v, π) :: os, (v', π') :: os', c, e => by
    rcases Option.or_eq_some_iff.mp e with e | ⟨-, e⟩
    · obtain ⟨at_, rfl, rfl, rfl, rfl⟩ := Collision.between_mem e
      exact ⟨⟨i, List.mem_cons_self, at_⟩, List.mem_cons_self, List.mem_cons_self⟩
    · obtain ⟨⟨j, mj, eq⟩, l, r⟩ := findTreeBreak_mem domain root is os os' e
      exact ⟨⟨j, List.mem_cons_of_mem _ mj, eq⟩, List.mem_cons_of_mem _ l, List.mem_cons_of_mem _ r⟩
  | [], _, _, _, e => by simp [findTreeBreak] at e
  | _ :: _, [], _, _, e => by simp [findTreeBreak] at e
  | _ :: _, _ :: _, [], _, e => by simp [findTreeBreak] at e

/-- The break `findBreak` returns is of a row of each opening, under the root and in the domain of tile u's
    call: of A, or of B. -/
theorem findBreak_mem {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {o o' : TileOpening}
    {x : Common.Opened S.opens} (h : findBreak S roots salt T u o o' = some x) :
    ∃ c g rootB, (tiles S T)[u]? = some (c, g) ∧ roots[c.operand]? = some rootB ∧
      (((∃ i ∈ g.rows, x.commitment = (domainA salt c, c.rootA, i)) ∧
          (x.left, x.leftOpening) ∈ o.a ∧ (x.right, x.rightOpening) ∈ o'.a) ∨
        ((∃ i ∈ g.cols, x.commitment = (domainB c, rootB, i)) ∧
          (x.left, x.leftOpening) ∈ o.b ∧ (x.right, x.rightOpening) ∈ o'.b)) := by
  obtain ⟨⟨c, g⟩, ht, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨rootB, hr, h⟩ := Option.bind_eq_some_iff.mp h
  refine ⟨c, g, rootB, ht, hr, ?_⟩
  rcases Option.or_eq_some_iff.mp h with a | ⟨-, b⟩
  · exact .inl (findTreeBreak_mem _ _ _ _ _ a)
  · exact .inr (findTreeBreak_mem _ _ _ _ _ b)

/-- **Two openings of one tile show the same rows, or return a collision.** ONE pair of openings
    under one ticket. Either they open the same rows of A and of B, and then the same words and the
    same verdict on the bound, or the finder `findBreak` returns the first row they open differently, a
    collision of the commitment. -/
theorem holds_binds {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {o o' : TileOpening}
    {b b' : Bool} (h : Tile.Holds S roots salt T u o b) (h' : Tile.Holds S roots salt T u o' b') :
    (o.a.map (·.1) = o'.a.map (·.1) ∧ o.b.map (·.1) = o'.b.map (·.1) ∧ b = b') ∨
      (findBreak S roots salt T u o o').isSome = true := by
  obtain ⟨c, g, rootB, words, ht, hr, ha, hb, hp, -, -, hw⟩ := h
  obtain ⟨c', g', rootB', words', ht', hr', ha', hb', hp', -, -, hw'⟩ := h'
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (ht.symm.trans ht'))
  cases Option.some.inj (hr.symm.trans hr')
  have pair : findBreak S roots salt T u o o' =
      (findTreeBreak S (domainA salt c) c.rootA g.rows o.a o'.a).or (findTreeBreak S (domainB c) rootB g.cols o.b o'.b) := by
    simp [findBreak, ht, hr]
  rw [pair, Option.isSome_or, Bool.or_eq_true]
  by_cases ea : o.a.map (·.1) = o'.a.map (·.1)
  · by_cases eb : o.b.map (·.1) = o'.b.map (·.1)
    · refine .inl ⟨ea, eb, ?_⟩
      rw [ea, eb] at hp
      cases Option.some.inj (hp.symm.trans hp')
      exact hw.symm.trans hw'
    · exact .inr (.inr (findTreeBreak_isSome _ _ _ _ _ hb hb' eb))
  · exact .inr (.inl (findTreeBreak_isSome _ _ _ _ _ ha ha' ea))

end Constructions.PearlPlus
