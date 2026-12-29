import constructions.PearlPlus.Sound
import security.Proofs.Complexity.Subtract

/-! The handoff to Core in its form. First, ONE execution: the input bits acceptance checks are the opened rows
    of each drawn tile, on which the tile's equation holds (`tileCheck_opening`, `opened_equation`). Then, over a
    family of accepted runs of one prover, those bits sit on fixed wires of the prover's trace, for each tile
    first drawn at one same draw in every run (`matches_operands`), and Core's `Complexity.subtract` takes that
    match (`saving_operands`). The tile's own words are not covered: a recomputed product or an authenticated
    digest alone gives no fixed product wire. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity

/-- A bit of an opening: the side (false: a row of A; true: a row of B), the row, the word, the bit. -/
abbrev Position := Bool × Nat × Nat × Nat

/-- The opening the verifier reads at draw j, of the tile the sample draws there. -/
def openingAt (S : Scheme) (T : Ticket) (source : Nat) (fs : List (List Nat)) (j : Nat) : Option TileOpening := do
  let u ← (picks S T source)[j]?
  let (_, g) ← (tiles S T)[u]?
  let ws ← fs[j]?
  readTileOpening g.rows.length g.cols.length ws

/-- The bit the verifier reads at draw j and a position, on a run's ticket, second challenge and openings;
    false where the messages hold none. -/
def sent (S : Scheme) (ticket c2 openings : Message) (s : Nat × Position) : Bool :=
  ((((readTicket (dec S.width ticket)).bind fun T => (frames (dec S.width openings)).bind fun fs =>
    (openingAt S T (unword c2) fs s.1).bind fun o =>
      ((if s.2.1 then o.b else o.a)[s.2.2.1]?).bind fun row => row.1[s.2.2.2.1]?)).map
    (·.testBit s.2.2.2.2)).getD false

/-- The tiles the sample draws, in order, on a run's ticket and second challenge. -/
def draws (S : Scheme) (ticket c2 : Message) : List Nat :=
  ((readTicket (dec S.width ticket)).map fun T => picks S T (unword c2)).getD []

/-- **The designated values**: bit p.2 of the opened rows of tile p.1, as the verifier reads them at the
    tile's first draw. They are the rows the verifier recomputes the tile from (`matches_operands`). -/
def operands (S : Scheme) (ticket c2 openings : Message) (p : Nat × Position) : Bool :=
  sent S ticket c2 openings ((draws S ticket c2).idxOf p.1, p.2)

/-- The run's ticket and openings: the prover's two replies. -/
def ticketMsg (σ : Strategy) (c1 : Message) : Message := (σ [[c1]]).getD []
def openingsMsg (σ : Strategy) (c1 c2 : Message) : Message := (σ [[c1], [c1, c2]]).getD []

variable {S : Scheme}

/-- **The input bits acceptance checks, for one tile.** ONE execution; no assumption. A tile's check passes
    on the opening the verifier reads from the words sent (the rows of A and of B, their paths, the leaf's
    blind and path), and that opening satisfies the tile's equation. The tile's words are recomputed from
    those rows and the salt, never read. -/
theorem tileCheck_opening {roots : List Nat} {salt : Nat} {T : Ticket} {u : Nat} {ws : List Nat}
    {inBound : Bool} (h : tileCheck S roots salt T u ws = some inBound) :
    ∃ c g o, (tiles S T)[u]? = some (c, g) ∧ readTileOpening g.rows.length g.cols.length ws = some o ∧
      Equation S roots salt T u o inBound := by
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

/-- **The input bits acceptance checks: every drawn tile's opening, as `operands` reads it, satisfies its
    equation.** ONE execution, any prover; no assumption. The opening at the tile's first draw is the one the verifier read, and the tile's
    equation holds on it at the run's salt and declared roots. -/
theorem opened_equation {saltBits sampleBits : Nat} {σ : Strategy} {d c1 c2 : Message}
    (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    ∀ u ∈ draws S (ticketMsg σ c1) c2, ∃ T fs o inBound,
      readTicket (dec S.width (ticketMsg σ c1)) = some T ∧ frames (dec S.width (openingsMsg σ c1 c2)) = some fs ∧
      openingAt S T (unword c2) fs ((draws S (ticketMsg σ c1) c2).idxOf u) = some o ∧
      Equation S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o inBound := by
  obtain ⟨ticket, openings, T, e1, e2, -, hT, -, yes, -⟩ := accepted saltBits sampleBits σ ok
  have tm : ticketMsg σ c1 = ticket := by simp [ticketMsg, e1]
  have om : openingsMsg σ c1 c2 = openings := by simp [openingsMsg, e2]
  obtain ⟨vs, hv⟩ := Option.isSome_iff_exists.mp yes
  obtain ⟨T', fs, hT', hf, -, len, all⟩ := verdicts_some hv
  cases hT.symm.trans hT'
  have dr : draws S ticket c2 = picks S T (unword c2) := by simp [draws, hT]
  intro u mem
  rw [tm, dr] at mem
  have lt := List.idxOf_lt_length_of_mem mem
  have at_ : ((picks S T (unword c2))[(picks S T (unword c2)).idxOf u]'lt,
      fs[(picks S T (unword c2)).idxOf u]'(len ▸ lt)) ∈ (picks S T (unword c2)).zip fs :=
    List.mem_iff_getElem.mpr ⟨(picks S T (unword c2)).idxOf u, by simp [len, lt], by simp⟩
  obtain ⟨b, -, hb⟩ := List.mem_map.mp (mapM_eq_some.mp all ▸ List.mem_map_of_mem at_)
  rw [List.getElem_idxOf lt] at hb
  obtain ⟨c, g, o, ht, ho, eq⟩ := tileCheck_opening hb.symm
  refine ⟨T, fs, o, b, by rw [tm]; exact hT, by rw [om]; exact hf, ?_, eq⟩
  rw [tm, dr]
  simp [openingAt, List.getElem?_eq_getElem lt, List.getElem_idxOf lt, ht,
    List.getElem?_eq_getElem (len ▸ lt : _ < fs.length), ho]

/-- The tiles whose operand bits are matched: bit p.2 of tile p.1, where some slot of the wire is draw j at
    p.2 and, in every run of E, tile p.1 is drawn and first drawn at j. The sample may vary across E; what is
    fixed is the slot mapping, tile p.1 to draw j. A fixed sample is one way to fix it. -/
def Selected {W I : Type} (E : W → Prop) (draw : W → List Nat) (slot : I → Nat × Position)
    (p : Nat × Position) : Prop :=
  ∃ i j, slot i = (j, p.2) ∧ ∀ w, E w → p.1 ∈ draw w ∧ (draw w).idxOf p.1 = j

/-- **The handoff in Core's form.** A FAMILY of executions E of one prover σ; Core's `Matches` fixes one
    source per selected bit across the whole of E.
    * What varies across E: the first challenge and with it the salt; the declaration; the second challenge
      and the sample, subject to `Selected` (each selected tile first drawn at one same draw in every run).
    * Which runs are in E: accepted ones (`passes`; kind: no assumption, it chooses the runs). Refused and
      failed runs are outside E, and the theorem makes no probability claim: the runs left out are counted
      by `headline`, not here.
    * Why the source is fixed: `wire`, each slot used (a bit the verifier reads at a draw and a position)
      read from one gate of the prover's trace τ throughout E (Core's `Materialized`, in the shape of
      `match_inputs`). Kind: restriction on what the prover computes. Open check: it fails for a prover
      whose wiring depends on the execution path, for instance on the salt or the sample; nothing here
      establishes it of any prover.
    Conclusion: Core's `Matches` for the bits of each tile's opened rows, for every `Selected` bit; and at
    every run of E, those bits are the rows of an opening of the tile on which its equation holds. -/
theorem matches_operands {W G I : Type} {E : W → Prop} {τ : W → G → Bool} {eligible : G → Prop}
    {saltBits sampleBits : Nat} (σ : Strategy) (d c1 c2 : W → Message)
    (passes : ∀ w, E w → verdict S saltBits sampleBits σ (d w) (c1 w) (c2 w) = some [true])
    (slot : I → Nat × Position) (source : I → Option G) (inside : ∀ i g, source i = some g → eligible g)
    (nonempty : ∃ w, E w)
    (wire : ∀ w, E w →
      Materialized (τ w) (fun i => sent S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w)) (slot i)) source) :
    Matches E τ (fun w => operands S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w))) eligible
        (Selected E (fun w => draws S (ticketMsg σ (c1 w)) (c2 w)) slot) ∧
      ∀ w, E w → ∀ u ∈ draws S (ticketMsg σ (c1 w)) (c2 w), ∃ T fs o inBound,
        readTicket (dec S.width (ticketMsg σ (c1 w))) = some T ∧
        frames (dec S.width (openingsMsg σ (c1 w) (c2 w))) = some fs ∧
        openingAt S T (unword (c2 w)) fs ((draws S (ticketMsg σ (c1 w)) (c2 w)).idxOf u) = some o ∧
        Equation S (dec S.width (d w)) (S.salt (unword (c1 w)) (dec S.width (d w))) T u o inBound := by
  refine ⟨fun p ⟨i, j, hs, hd⟩ => ?_, fun w hw => opened_equation (passes w hw)⟩
  obtain ⟨g, el, same⟩ := match_inputs inside nonempty wire i trivial
  refine ⟨g, el, fun w hw => (same w hw).trans ?_⟩
  simp only [operands, hs, (hd w hw).2]

/-- **The handoff, applied**: the matched operand bits fed to Core's `Complexity.subtract`, whose other
    hypotheses (`run`, `different`, `novel`) are taken verbatim. A FAMILY of executions E. The trace is the
    run's outputs Z, and every gate is eligible. The saving holds for this one family: savings for different
    families must not be added. -/
theorem saving_operands {Op : Nat → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {W I K O : Type}
    {E : W → Prop} {X : W → K → Bool} {Z : W → O → Bool} {g k saltBits sampleBits : Nat}
    (σ : Strategy) (d c1 c2 : W → Message)
    (passes : ∀ w, E w → verdict S saltBits sampleBits σ (d w) (c1 w) (c2 w) = some [true])
    (slot : I → Nat × Position) (source : I → Option O) (nonempty : ∃ w, E w)
    (wire : ∀ w, E w →
      Materialized (Z w) (fun i => sent S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w)) (slot i)) source)
    (run : X ⟶[eval, E, g, k] Z) (positions : List (Nat × Position))
    (used : ∀ p ∈ positions, Selected E (fun w => draws S (ticketMsg σ (c1 w)) (c2 w)) slot p)
    (different : DistinctOn E (fun w => operands S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w)))
      positions)
    (novel : ∀ p ∈ positions, ¬∃ i, ∀ w, E w →
      X w i = operands S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w)) p) :
    ∃ u b, u ≤ g ∧ b ≤ k ∧ u + b + positions.length ≤ g + k ∧
      Complexity.joint X (fun w => operands S (ticketMsg σ (c1 w)) (c2 w) (openingsMsg σ (c1 w) (c2 w)))
        ⟶[eval, E, u, b] Z :=
  Complexity.subtract run positions
    (fun p mem => (matches_operands σ d c1 c2 passes slot source (fun _ _ _ => trivial) nonempty wire).1 p
      (used p mem)) different novel

namespace Toy

/-- The runs of the instance: the first challenges 2024 and 5, the second challenge 6. -/
def runs : Bool → Message := fun w => if w then word 32 2024 else word 32 5

/-- Every slot of the first draw, of each side, row and word of the toy tile, and its first bit. -/
def slots : List (Nat × Position) :=
  (List.range 2).flatMap fun r => (List.range 4).flatMap fun e => [(0, (false, r, e, 0)), (0, (true, r, e, 0))]

theorem passes : ∀ w, verdict scheme 32 32 (honest scheme work) d (runs w) c2 = some [true] := by
  intro w
  rw [verdict_eq]
  cases w <;> decide +kernel

theorem drawn : ∀ w, draws scheme (ticketMsg (honest scheme work) (runs w)) c2 = [3, 3, 4] := by
  intro w; cases w <;> decide +kernel

/-- **The handoff is not vacuous.** A FAMILY of two executions of the honest prover, the first challenge
    and with it the salt varying, the sample's source fixed. Both are accepted (`passes`, by evaluation); the
    trace is the bits the verifier reads at the slots of the first draw, so `wire` holds with each slot its
    own gate; tile 3 is drawn first at draw 0 in both runs (`drawn`), so its bits are `Selected`. -/
theorem instance_matches :
    Matches (fun _ : Bool => True)
        (fun w (i : Fin slots.length) =>
          sent scheme (ticketMsg (honest scheme work) (runs w)) c2 (openingsMsg (honest scheme work) (runs w) c2)
            (slots.get i))
        (fun w => operands scheme (ticketMsg (honest scheme work) (runs w)) c2 (openingsMsg (honest scheme work) (runs w) c2))
        (fun _ => True)
        (Selected (fun _ => True) (fun w => draws scheme (ticketMsg (honest scheme work) (runs w)) c2) slots.get) ∧
      Selected (fun _ => True) (fun w => draws scheme (ticketMsg (honest scheme work) (runs w)) c2) slots.get
        (3, (false, 0, 0, 0)) :=
  ⟨(matches_operands (honest scheme work) (fun _ => d) runs (fun _ => c2) (fun w _ => passes w) slots.get
      (fun i => some i) (fun _ _ _ => trivial) ⟨true, trivial⟩ (fun _ _ _ => rfl)).1,
    ⟨⟨0, by decide⟩, 0, rfl, fun w _ => by simp only [drawn w]; decide⟩⟩

end Toy
end Constructions.PearlPlus
