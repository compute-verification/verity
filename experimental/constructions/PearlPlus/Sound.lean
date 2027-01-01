module

public import security.Proofs.Protocols.Recursion
public import security.Proofs.Rendezvous
public import constructions.PearlPlus.Exchange
public import constructions.Common.Break
public import constructions.Common.Chain
public import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution. ONE execution throughout; no
    assumption. The run in closed form, what is fixed before each challenge, the equations of the drawn
    tiles, and the one break returned, of the commitment. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity.Security

section
open Verity Verity.Dataflow
variable (a b : Nat) (σ : Strategy) (check : List Message → Bool) (d c s : Message)
variable {X : Type} (witness : Ask "prover" X) (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
local notation "exchange" => ticketAndOpening (k := 2) "prover" "verifier" witness
    (Ask.salt "verifier", a) (Ask.sample "verifier", b) form opening

open Projection Endpoint
set_option maxRecDepth 4096 in
set_option maxHeartbeats 900000 in
theorem schedule : plan (evaluate σ) (fun _ => false) exchange
    (fun _ => "verifier") (some ∘ #v[d,c,s].get) (some fun _ => "verifier") =
    let first := Message.sized a c
    let next := Message.sized b s
    [⟨"verifier","prover",first⟩, ⟨"prover","verifier",respond σ [first]⟩,
     ⟨"verifier","prover",next⟩, ⟨"prover","verifier",respond σ [first,next]⟩] := by
  with_unfolding_all rfl

set_option maxRecDepth 4096 in
private theorem output :
    (exchange).run (m := Id) (evaluate σ)
      (fun _ => false) (some ∘ #v[d,c,s].get) =
    let first := Message.sized a c
    let next := Message.sized b s
    let t := respond σ [first]
    let o := respond σ [first,next]
    #v[some d, first, t, next, o].get := by
  funext i
  repeat' first | rfl | exact Fin.elim0 i | (refine Fin.cases ?_ (fun i => ?_) i; · with_unfolding_all rfl)

theorem run_eq : (run exchange σ check d c s).2 =
    (if c.length = a then (σ [[c]]).bind fun t =>
      if s.length = b then (σ [[c],[c,s]]).bind fun o =>
        some [check [d,c,t,s,o]] else none
    else none) ∧
    (run exchange σ check d c s).1 =
      [("verifier", Message.sized a c), ("prover", σ [[c]]),
       ("verifier", Message.sized b s), ("prover", σ [[c],[c,s]])].takeWhile (·.2.isSome) := by
  unfold run
  erw [runPair_eq, schedule, output]
  · have one (x : Option Message) : respond σ [x] = x.bind (fun u => σ [[u]]) := by
      cases x <;> rfl
    have two (x y : Option Message) :
        respond σ [x,y] = (x.bind fun u => y.bind fun v => σ [[u],[u,v]]) := by
      cases x <;> cases y <;> rfl
    by_cases hc : c.length = a <;> cases ht : σ [[c]] <;> by_cases hs : s.length = b <;>
      simp [Endpoint.delivered, Message.sized, one, two, hc, ht, hs]
    rcases Option.eq_none_or_eq_some (σ [[c],[c,s]]) with h|⟨_,h⟩ <;> simp only [h] <;> exact ⟨rfl,rfl⟩
  · with_unfolding_all rfl
  · rw [schedule]
    simp

end

variable (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d c1 c2 : Message)

/-- The final verifier turn is a local test. Only successfully sent messages
    from the preceding turns cross the party boundary. -/
def transcript (log : Log) : List (Party × Option Message) :=
  log.dropLast.filterMap fun
    | .turn _ q _ (some y) => some (q,some y)
    | _ => none

/-- The deployed graph and the projected endpoints agree on the verdict,
    first reply and entire delivered prefix, even when either side stops. -/
theorem projected_eq {X : Type} (witness : Ask "prover" X) (commit : X → Message → Option Message)
    (open_ : X → Message → Message → Option Message) (check : List Message → Bool) :
    let g := Rounds.liveTicketAndOpening "prover" "verifier" witness (.salt "verifier", saltBits) (.sample "verifier", sampleBits)
      commit open_ check
    let projected := run (ticketAndOpening "prover" "verifier" witness
      (.salt "verifier", saltBits) (.sample "verifier", sampleBits) commit open_) σ check d c1 c2
    outcome σ "prover" (coins c1 c2) d g = projected.2 ∧
      (σ.answers "prover" (coins c1 c2) g fun _ => some d).reply 0 =
        (projected.1[1]?.bind Prod.snd) ∧
      transcript ((σ.play "prover" (coins c1 c2) g fun _ => some d).run []).2 = projected.1 := by
  dsimp only
  have h := run_eq saltBits sampleBits σ check d c1 c2 witness commit open_
  rw [h.1,h.2]
  simp only [Strategy.answers, Answers.ofLog, outcome, outcomeOf, Strategy.play, interactFlow,
    Rounds.liveTicketAndOpening, Protocol.live, ticketAndOpening, Send.placed, Send.placedWithInput,
    Verity.Dataflow.place, Verity.Dataflow.Program.filterMapAnnotations, Verity.Dataflow.Program.expand,
    Verity.Dataflow.Program.withInput, Verity.Dataflow.Program.implement,
    Verity.Dataflow.Program.mapActions, Send.prover, Send.verifier, Send.native, Send.lower, Local.issue,
    Verity.Dataflow.Program.comp, Verity.Dataflow.Program.seq,
    Verity.Dataflow.Program.foldActions, Verity.Dataflow.Program.runWith,
    Verity.Dataflow.Program.dispatch]
  simp +decide [transcript, List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Message.sized, Local.test, Local.ofFn, Local.respond,
    PrivateInput.respond, coins, delivered, replies, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits <;> cases e1 : σ [[c1]] <;> by_cases h2 : c2.length = sampleBits <;>
    simp [h1, e1, h2]
  cases e2 : σ [[c1], [c1, c2]] <;> simp

theorem verdict_eq : verdict S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then (σ [[c1]]).bind fun ticket =>
      if c2.length = sampleBits then (σ [[c1], [c1, c2]]).bind fun openings =>
        some [accepts S d c1 ticket c2 openings] else none
    else none := (run_eq saltBits sampleBits σ (test S) d c1 c2 (.work _) (Witness.form S) (Witness.openings S)).1

theorem ticketOf_eq : ticketOf S saltBits sampleBits σ d c1 c2 =
    if c1.length = saltBits then σ [[c1]] else none := by
  unfold ticketOf program
  rw [(run_eq saltBits sampleBits σ (test S) d c1 c2 (.work _) (Witness.form S) (Witness.openings S)).2]
  by_cases h : c1.length = saltBits <;> cases σ [[c1]] <;> simp [Message.sized,h]

/-- For any prover, the first challenge fixes the ticket. -/
theorem ticket_fixed : Verity.Determines (fun ω : Message × Message => ω.1)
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
  simp only [verdicts, checks, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨T, hT, fs, hf, h⟩ := h
  split at h
  · next ok => exact ⟨T, fs, hT, hf, ok.1, ok.2, h⟩
  · cases h

/-- **The input bits acceptance checks, for one tile.** ONE execution; no assumption. A tile's check passes
    on the opening the verifier reads from the words sent (the rows of A and of B, their paths, the leaf's
    blind and path), and that opening satisfies the tile's equation. The tile's words are recomputed from
    those rows and the salt, never read. -/
theorem tileCheck_opening {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ c g o, (tiles S T)[u]? = some (c, g) ∧ readTileOpening g.rows.length g.cols.length ws = some o ∧
      Tile.Holds S roots salt T u o inBound := by
  simp only [tileCheck, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨⟨c, g⟩, ht, rootB, hr, o, ho, words, hp, h⟩ := h
  split at h
  · next ok =>
    simp only [Bool.and_eq_true] at ok
    exact ⟨c, g, o, ht, ho, c, g, rootB, words, ht, hr, ok.1.1.1, ok.1.1.2, hp, ok.1.2, ok.2, Option.some.inj h⟩
  · cases h

/-- **A tile's check is its equation**, of the opening read from the words sent. -/
theorem Tile.accepts_holds {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ o, Tile.Holds S roots salt T u o inBound :=
  have ⟨_, _, o, _, _, holds⟩ := tileCheck_opening h
  ⟨o, holds⟩

/-- Where every pair of an item and its partner passes, the pair at position j does. -/
theorem mapM_zip_at {α β γ : Type} {f : α × β → Option γ} {us : List α} {fs : List β} {vs : List γ}
    (len : fs.length = us.length) (all : (us.zip fs).mapM f = some vs) {j : Nat} (lt : j < us.length) :
    ∃ b, f (us[j], fs[j]'(len ▸ lt)) = some b := by
  have at_ : (us[j], fs[j]'(len ▸ lt)) ∈ us.zip fs := List.mem_iff_getElem.mpr ⟨j, by simp [len, lt], by simp⟩
  obtain ⟨b, -, hb⟩ := List.mem_map.mp (mapM_eq_some.mp all ▸ List.mem_map_of_mem at_)
  exact ⟨b, hb.symm⟩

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
  split at ok
  case isFalse => cases ok
  obtain ⟨ticket, e1, ok⟩ := Option.bind_eq_some_iff.mp ok
  split at ok
  case isFalse => cases ok
  obtain ⟨openings, e2, ok⟩ := Option.bind_eq_some_iff.mp ok
  have yes : accepts S d c1 ticket c2 openings = true := by simpa using ok
  obtain ⟨vs, hv⟩ := Option.isSome_iff_exists.mp yes
  obtain ⟨T, fs, hT, -, pos, len, all⟩ := verdicts_some hv
  refine ⟨ticket, openings, T, e1, e2, by simp [ticketOf_eq, *], hT, pos, yes, fun u mem => ?_⟩
  obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem mem
  obtain ⟨b, hb⟩ := mapM_zip_at len all lt
  obtain ⟨o, eq⟩ := Tile.accepts_holds hb
  exact ⟨o, b, eq⟩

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
  · grind [findTreeBreak_isSome]
  · exact .inr (.inl (findTreeBreak_isSome _ _ _ _ _ ha ha' ea))

end Constructions.PearlPlus
