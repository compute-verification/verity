module

public import constructions.PearlPlus.Sound
public import security.Proofs.Complexity.Subtract

/-! The handoff to Core in its form. First, ONE execution: the input bits acceptance checks are the opened rows
    of each drawn tile, on which the tile's equation holds (`tileCheck_opening`, `opened_holds`). Then, over a
    family of accepted runs of one prover, those bits sit on fixed wires of the prover's trace, for each tile
    first drawn at one same draw in every run (`matches_operands`), and Core's `Complexity.subtract` takes that
    match (`saving_operands`). The tile's own words are not covered: a recomputed product or an authenticated
    digest alone gives no fixed product wire. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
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

-- Match each draw with its own rows and work flag, even for repeated indices.
private def EveryDraw (S : Scheme) (P : Strategy) (d challenge sample : Message)
    (R : Ticket → Nat → Call → Tile → TileOpening → Bool → Prop) : Prop :=
  let ticket := ticketMsg P challenge
  let rows := openingsMsg P challenge sample
  ∃ t fs flags,
    readTicket (dec S.width ticket) = some t ∧
    frames (dec S.width rows) = some fs ∧
    verdicts S d challenge ticket sample rows = some flags ∧
    let selected := picks S t (unword sample)
    fs.length = selected.length ∧
    ∀ (j : Nat) i words, (selected.zip fs)[j]? = some (i, words) →
      ∃ call tile o flag, (tiles S t)[i]? = some (call, tile) ∧
        readTileOpening tile.rows.length tile.cols.length words = some o ∧
        flags[j]? = some flag ∧ R t i call tile o flag

/-- Each sampled product has its own operands and bound flag. The commitment
    check covers the two input paths and the path for the proposed digest. -/
def EverySampledProduct (S : Scheme) (P : Strategy) (d challenge sample : Message)
    (R : Nat → Operands → (Nat → Prop) → Bool → Prop) : Prop :=
  let roots := dec S.width d
  let c := S.salt (unword challenge) roots
  EveryDraw S P d challenge sample fun t i call tile o flag =>
    ∃ root, roots[call.operand]? = some root ∧
      let x : Operands := ⟨root, call.shape, tile, o.a.map Prod.fst, o.b.map Prod.fst⟩
      let committed := fun h =>
        opensAll S (domainA c call) call.rootA tile.rows o.a = true ∧
        opensAll S (domainB call) root tile.cols o.b = true ∧
        S.opens (domainT c (tiles S t).length roots) t.root i (h :: o.blind) o.path = true
      R c x committed flag

private theorem checkedDraws {a b : Nat} {P : Strategy} {d challenge sample : Message}
    (ok : verdict S a b P d challenge sample = some [true]) :
    let roots := dec S.width d
    let c := S.salt (unword challenge) roots
    EveryDraw S P d challenge sample fun t i _ _ o flag => Tile.Holds S roots c t i o flag := by
  obtain ⟨ticket, rows, _, ht, hr, _, _, _, yes, _⟩ :=
    accepted a b P ok
  obtain ⟨flags, hf⟩ := Option.isSome_iff_exists.mp yes
  obtain ⟨t, fs, pt, pr, _, len, checks⟩ := verdicts_some hf
  simp only [EveryDraw, ticketMsg, openingsMsg, ht, hr, Option.getD_some]
  refine ⟨t, fs, flags, pt, pr, hf, len, ?_⟩
  intro j i words atDraw
  have atCheck := congrArg (fun l => l[j]?) (mapM_eq_some.mp checks)
  simp only [List.getElem?_map, atDraw, Option.map_some] at atCheck
  obtain ⟨flag, atFlag, checked⟩ := Option.map_eq_some_iff.mp atCheck.symm
  obtain ⟨call, tile, o, loc, parse, holds⟩ := tileCheck_opening checked.symm
  exact ⟨call, tile, o, flag, loc, parse, atFlag, holds⟩

/-- A local fact about a recomputed product applies at every draw in an accepted run. -/
theorem EverySampledProduct.of_verdict {challengeBits sampleBits : Nat} {P : Strategy}
    {d challenge sample : Message} {R : Nat → Operands → (Nat → Prop) → Bool → Prop}
    (ok : verdict S challengeBits sampleBits P d challenge sample = some [true])
    (localClaim : ∀ c (x : Operands) T (committed : Nat → Prop),
      S.product c x = some T →
      committed (S.digest T) → S.rule x.shape x.tile T = true →
      R c x committed (S.within x.shape x.tile T)) :
    EverySampledProduct S P d challenge sample R := by
  obtain ⟨t, fs, flags, pt, pr, hf, len, checked⟩ := checkedDraws ok
  refine ⟨t, fs, flags, pt, pr, hf, len, ?_⟩
  intro j i words atDraw
  obtain ⟨call, tile, o, flag, loc, parse, atFlag, holds⟩ := checked j i words atDraw
  obtain ⟨call', tile', root, T, loc', atRoot, left, right, prod, digest, rule, bound⟩ := holds
  cases Option.some.inj (loc.symm.trans loc')
  refine ⟨call, tile, o, flag, loc, parse, atFlag, root, atRoot, ?_⟩
  subst flag
  exact localClaim _ _ T _ prod ⟨left, right, digest⟩ rule

/-- **The input bits acceptance checks: every drawn tile's opening, as `operands` reads it, satisfies its
    equation.** ONE execution, any prover; no assumption. The opening at the tile's first draw is the one the verifier read, and the tile's
    equation holds on it at the run's salt and declared roots. -/
theorem opened_holds {saltBits sampleBits : Nat} {σ : Strategy} {d c1 c2 : Message}
    (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    ∀ u ∈ draws S (ticketMsg σ c1) c2, ∃ T fs o inBound,
      readTicket (dec S.width (ticketMsg σ c1)) = some T ∧ frames (dec S.width (openingsMsg σ c1 c2)) = some fs ∧
      openingAt S T (unword c2) fs ((draws S (ticketMsg σ c1) c2).idxOf u) = some o ∧
      Tile.Holds S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o inBound := by
  obtain ⟨T, fs, _, hT, hf, _, len, checked⟩ := checkedDraws ok
  have dr : draws S (ticketMsg σ c1) c2 = picks S T (unword c2) := by simp [draws, hT]
  rw [dr]
  intro u mem
  let selected := picks S T (unword c2)
  have lt := List.idxOf_lt_length_of_mem mem
  have le : selected.idxOf u < fs.length := len ▸ lt
  have atDraw : (selected.zip fs)[selected.idxOf u]? = some (u, fs[selected.idxOf u]) := by
    rw [List.getElem?_eq_getElem (by simp only [List.length_zip, Nat.lt_min]; exact ⟨lt,le⟩),
      List.getElem_zip, List.getElem_idxOf lt]
  obtain ⟨_, _, o, flag, loc, parse, _, holds⟩ := checked _ _ _ atDraw
  refine ⟨T, fs, o, flag, hT, hf, ?_, holds⟩
  simp [openingAt, List.getElem?_eq_getElem lt, List.getElem_idxOf lt, loc,
    List.getElem?_eq_getElem le, parse, selected]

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
        Tile.Holds S (dec S.width (d w)) (S.salt (unword (c1 w)) (dec S.width (d w))) T u o inBound := by
  refine ⟨fun p ⟨i, j, hs, hd⟩ => ?_, fun w hw => opened_holds (passes w hw)⟩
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
