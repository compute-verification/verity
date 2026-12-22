import security.Proofs.Protocols.Receipt
import security.Proofs.Accounting.Tradeoff

/-! From accepted passes to traffic on one placed circuit.

    | Kind | Statement | Assumptions it uses |
    |---|---|---|
    | Materialization | `receipt_gates`: the receipt's bits sit at fixed gates of the chip's block | the receipt is located at fixed sources (from `receipts_share_circuit`: one branch-free prover program, one receive and send pattern) and those sources lie in the block (placement) |
    | Materialization | `Committed.located`: the opened value sits at fixed wires entering the chip's block | `Committed`: Core's `Produced` on every run, Core's `Binding`, the reference opening passes, Core's verdict accepted the opening |
    | Functional correspondence | the opened value is the declared store at the sampled position | inside `Committed.located`: `Binding a.opens` and the reference-opening field |
    | Complexity | `accepted_deadline`, `openings_deadline`: the window's work and traffic recover the opened values | `Committed` for each opening and `Chip` |
    | Complexity | `accepted_bandwidth`, `openings_bandwidth`: k below the link's capacity over the window | the above and the regeneration premise at budget k |
    | Complexity | `regeneration_width`: k below the opened width | none |
    | Complexity | `seeds_required`, `pass_requires`: the receipts' joint information is resident, arrives or is fresh | `Seeded`, `Commits`, acceptance at every listed position |
    | Complexity | `window_traffic`: traffic at most the measured window times the link rate | `Timed`, the attester's clock covers the window, a single link | -/
set_option autoImplicit false
namespace Verity.PoUB
open Accounting Properties Properties.PoUB
open Rounds (Inputs Protocol)

variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  (q : Pebbling p) (chips : L → Prop) (ticks : Std.Rco Nat)
  (eval : ∀ {k}, Op k → Bits k → Bool)

/-- The hardware premises of the counting route, for stores w and seeds
    i on one placed circuit. -/
structure Seeded {W : Type} {m c : Nat} (x : W → Fin (m+1) → C.Trace) (side : W → Bits c) :
    Prop where
  /-- One copy schedule, legal in Core's hardware model, serves every
      store and seed: no schedule choice carries information. -/
  legal : q.Legal
  /-- The seed is released when the window opens. Inputs that entered
      before it are the same for every seed. -/
  past : ∀ w g, C.computed g = false → p.tick g < ticks.lower → ∀ i, x w i g = x w 0 g
  /-- Inputs first available on the chips during the window are fixed by
      the seed and c further bits. -/
  fresh : ∀ u v, side u = side v → ∀ i g, p.supplied chips ticks g → x u i g = x v i g

variable {q chips ticks}

/-- Vary the store, and for each store the seed. If the receipt for each
    seed is read off the chips' block and the receipts jointly take 2^M
    values, those M bits are resident at the start, arrive, or are fresh
    local inputs. A delivery produced after the seed's release is charged
    once per further seed. -/
theorem seeds_required {W : Type} {m c M : Nat} {x : W → Fin (m+1) → C.Trace}
    {side : W → Bits c} (hardware : Seeded q chips ticks x side)
    (publish : Fin (m+1) → ({g // p.block chips ticks g} → Bool) → Rounds.Message)
    (table : W → Fin (m+1) → Rounds.Message)
    (emitted : ∀ w i,
      table w i = publish i (C.values (p.block chips ticks) (C.evaluate eval (x w i))))
    (many : ∀ {N}, possibilities (fun _ => True) table N → 2^M ≤ N) :
    M ≤ (q.resident chips ticks.lower).length + q.delivered chips ticks +
      (q.later chips ticks).length*m + c := by
  have cap := q.probes chips ticks (m := m) hardware.legal eval x (fun _ => True) side
    (fun w _ => hardware.past w) (fun u v _ _ => hardware.fresh u v)
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    (many (cap.map (fun v i => publish i (v i)) (fun w _ => funext (emitted w))))

variable {I : Inputs} {n : Nat} {X Y Z : Type} {a : Pass I X Y Z} {g : Protocol I}
  {slot : Nat → Nat}

/-- The same bound from Core's verdict. For every store, seed and listed
    position some run of Core's runtime accepts the pass, against any
    prover replies, with the receipt in its history read off the chips'
    block. The executable check commits the receipt to the store's table. -/
theorem pass_requires {W : Type} {m c M : Nat} {x : W → Fin (m+1) → C.Trace}
    {side : W → Bits c} (hardware : Seeded q chips ticks x side)
    (publish : Fin (m+1) → ({g // p.block chips ticks g} → Bool) → Rounds.Message)
    (placed : a.Placed g slot) (attester : a.attester ≠ a.prover)
    (verifier : a.verifier ≠ a.prover)
    (store : W → Rounds.Message) (seed : Fin (m+1) → Rounds.Message)
    (positions : List Rounds.Message)
    (table : Rounds.Message → Rounds.Message → Rounds.Message)
    (commits : a.Commits positions table)
    (accepted : ∀ w i, ∀ position ∈ positions, ∃ (t : RunInputs I n) (h : Rounds.History),
      a.Accepts g slot t h ∧ ∃ o, Pass.read slot h = some ⟨⟨store w,seed i,
        publish i (C.values (p.block chips ticks) (C.evaluate eval (x w i))),position⟩,o⟩)
    (many : ∀ {N}, possibilities (fun _ => True) (fun w i => table (store w) (seed i)) N →
      2^M ≤ N) :
    M ≤ (q.resident chips ticks.lower).length + q.delivered chips ticks +
      (q.later chips ticks).length*m + c := by
  apply seeds_required eval hardware publish _ _ many
  intro w i
  refine (commits _ _ _ fun position listed => ?_).symm
  obtain ⟨t,h,yes,o,read⟩ := accepted w i position listed
  obtain ⟨x',_,_,run⟩ := accepted_pass placed attester verifier yes
  have same : x' = _ := Option.some.inj (run.read.symm.trans read)
  subst same
  exact ⟨o,run.opened⟩

/-- The measured window. On one accepted run the check bounds the
    attester's reading. If that reading covers the ticks the placement
    assigns to the window, the single link into the chips carried at
    most `limit` ticks of traffic. -/
theorem window_traffic {t : RunInputs I n} {h : Rounds.History} {o : Opened} {y : Y} {z : Z}
    {elapsed : Z → Nat} {limit : Nat} {space : L → Nat} {rate : L → L → Nat} {src dst : L}
    (run : a.Run slot t h o y z) (timed : a.Timed elapsed limit)
    (clock : ticks.upper - ticks.lower ≤ elapsed z)
    (fits : q.Fits space rate) (cut : Mediated chips rate src dst) :
    q.delivered chips ticks ≤ limit * rate src dst :=
  Nat.le_trans (q.link_limit chips ticks fits cut)
    (Nat.mul_le_mul_right _ (Nat.le_trans clock (timed z _ run.check)))

variable (q ticks) in
/-- The hardware premises of the work route: one receiving chip b fed by
    the single link from a, on a family E of runs of one placed circuit. -/
structure Chip {W K : Type} (a b : L) (operations space : L → Nat) (rate : L → L → Nat)
    (x : W → C.Trace) (E : W → Prop) (A : W → K → Bool) : Prop where
  /-- The schedule is legal and within the per-tick operation, storage
      and link limits of Core's hardware model. -/
  feasible : q.feasible operations space rate
  /-- Every route into the chip with positive capacity is the link a → b. -/
  cut : Mediated (· = b) rate a b
  /-- A lists, at wires fixed across E, everything the chip holds when the
      window opens and every input that first appears on it afterwards. -/
  localWire : ∀ g, g ∈ q.resident (· = b) ticks.lower ∨ p.supplied (· = b) ticks g →
    ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g

variable (p ticks) in
/-- What the pass commits to on the actual circuit, for one position
    across a family E of accepted runs. -/
structure Committed {W J : Type} {o width : Nat} (b : L) (x : W → C.Trace) (E : W → Prop)
    (a : Pass I X Y Z) (slot : Nat → Nat) (n : Nat) (commit : (J → Bool) → Bits o)
    (pick : Fin width → J) (store : W → J → Bool) (value : W → Bits width) : Prop where
  /-- The executable check is binding in Core's sense. A run that carries
      a collision is outside E. -/
  binding : Commitment.Binding a.opens
  /-- The receipt was computed in the chip's block during the window from
      the store's bits, which enter that block at wires fixed across E.
      Core's `Realizes.materialized` gives the receipt's gates in C_P. That
      they ran on this chip in this window is a placement premise. The
      reference opening of the true store passes the check, and Core's
      verdict accepted this receipt with this opened value. -/
  produced : ∃ (src : J → Option C.Gate) (out : Fin o → C.Gate) (receipt : W → Bits o)
      (statement seed : W → Rounds.Message) (position : Rounds.Message),
    (∀ w, E w → Commitment.Produced C (p.block (· = b) ticks) src out commit
      (C.evaluate eval (x w)) (store w) (receipt w)) ∧
    (∀ w, E w → a.opens ⟨statement w,seed w,List.ofFn (commit (store w)),position⟩
      (List.ofFn (store w ∘ pick))) ∧
    (∀ w, E w → ∃ (t : RunInputs I n) (h : Rounds.History) (y : Y) (z : Z), a.Run slot t h
      ⟨⟨statement w,seed w,List.ofFn (receipt w),position⟩,List.ofFn (value w)⟩ y z)

/-- The opened value of the accepted runs sits at wires fixed across E
    that enter the chip's block, and it is the declared store's. -/
theorem Committed.located {W J : Type} {o width : Nat} {b : L} {x : W → C.Trace}
    {E : W → Prop} {commit : (J → Bool) → Bits o} {pick : Fin width → J}
    {store : W → J → Bool} {value : W → Bits width} (nonempty : ∃ w, E w)
    (committed : Committed p ticks eval b x E a slot n commit pick store value) :
    Matches E (fun w => C.evaluate eval (x w)) value
      (fun g => p.block (· = b) ticks g ∨ C.enters (p.block (· = b) ticks) g) (fun _ => True) := by
  obtain ⟨source,out,receipt,statement,seed,position,seen,honest,accepted⟩ := committed.produced
  obtain ⟨w₀,h₀⟩ := nonempty
  refine match_inputs (source := source ∘ pick) (fun i g at' => .inr ((seen w₀ h₀).1 _ g at'))
    ⟨w₀,h₀⟩ fun w hw => ?_
  obtain ⟨_,_,_,_,run⟩ := accepted w hw
  exact (seen w hw).opening pick
    (opens := fun r v => a.opens ⟨statement w,seed w,List.ofFn r,position⟩ (List.ofFn v))
    (fun _ _ _ l r => funext fun i => by
      simpa using congrArg (fun bits : List Bool => bits[i.val]?) (committed.binding _ _ _ l r))
    (honest w hw) run.opened

/-- Several located openings against one deadline. The window's work and
    its traffic on the single link recover all of them from the local
    wires, so the certified traffic can grow with the number of openings. -/
theorem openings_deadline {W K J : Type} [Nonempty K] {o width count : Nat} {src b : L}
    {operations space : L → Nat} {rate : L → L → Nat} {x : W → C.Trace} {E : W → Prop}
    {A : W → K → Bool} {commit : (J → Bool) → Bits o} {pick : Fin count → Fin width → J}
    {store : W → J → Bool} {value : Fin count → W → Bits width}
    (chip : Chip q ticks eval src b operations space rate x E A) (nonempty : ∃ w, E w)
    (committed : ∀ i, Committed p ticks eval b x E a slot n commit (pick i) store (value i)) :
    A ⟶[eval, E, (ticks.upper - ticks.lower) * operations b,
      (ticks.upper - ticks.lower) * rate src b]
      (fun w (i : Fin count × Fin width) => value i.1 w i.2) :=
  q.deadline ticks chip.feasible chip.cut x chip.localWire
    fun i _ => (committed i.1).located eval nonempty i.2 trivial

/-- If no circuit within the window's work regenerates the opened values
    from the local wires and k further bits, the link's capacity over the
    window exceeds k. -/
theorem openings_bandwidth {W K J : Type} [Nonempty K] {o width count k : Nat} {src b : L}
    {operations space : L → Nat} {rate : L → L → Nat} {x : W → C.Trace} {E : W → Prop}
    {A : W → K → Bool} {commit : (J → Bool) → Bits o} {pick : Fin count → Fin width → J}
    {store : W → J → Bool} {value : Fin count → W → Bits width}
    (chip : Chip q ticks eval src b operations space rate x E A) (nonempty : ∃ w, E w)
    (committed : ∀ i, Committed p ticks eval b x E a slot n commit (pick i) store (value i))
    (regeneration : A ↛[eval, E, (ticks.upper - ticks.lower) * operations b, k]
      (fun w (i : Fin count × Fin width) => value i.1 w i.2)) :
    k < (ticks.upper - ticks.lower) * rate src b :=
  Nat.lt_of_not_ge fun enough => regeneration
    (Complexity.relax eval E (openings_deadline eval chip nonempty committed)
      (Nat.le_refl _) enough)

/-- One opening. -/
theorem accepted_deadline {W K J : Type} [Nonempty K] {o width : Nat} {src b : L}
    {operations space : L → Nat} {rate : L → L → Nat} {x : W → C.Trace} {E : W → Prop}
    {A : W → K → Bool} {commit : (J → Bool) → Bits o} {pick : Fin width → J}
    {store : W → J → Bool} {value : W → Bits width}
    (chip : Chip q ticks eval src b operations space rate x E A) (nonempty : ∃ w, E w)
    (committed : Committed p ticks eval b x E a slot n commit pick store value) :
    A ⟶[eval, E, (ticks.upper - ticks.lower) * operations b,
      (ticks.upper - ticks.lower) * rate src b] value :=
  q.deadline ticks chip.feasible chip.cut x chip.localWire (committed.located eval nonempty)

/-- The bandwidth conclusion. If no circuit within the window's work
    regenerates the opened value from the local wires and k further bits,
    the link's capacity over the window exceeds k. -/
theorem accepted_bandwidth {W K J : Type} [Nonempty K] {o width k : Nat} {src b : L}
    {operations space : L → Nat} {rate : L → L → Nat} {x : W → C.Trace} {E : W → Prop}
    {A : W → K → Bool} {commit : (J → Bool) → Bits o} {pick : Fin width → J}
    {store : W → J → Bool} {value : W → Bits width}
    (chip : Chip q ticks eval src b operations space rate x E A) (nonempty : ∃ w, E w)
    (committed : Committed p ticks eval b x E a slot n commit pick store value)
    (regeneration : A ↛[eval, E, (ticks.upper - ticks.lower) * operations b, k] value) :
    k < (ticks.upper - ticks.lower) * rate src b :=
  Nat.lt_of_not_ge fun enough => regeneration
    (Complexity.relax eval E (accepted_deadline eval chip nonempty committed)
      (Nat.le_refl _) enough)

/-- The third conjunct of Core's `Produced`. A receipt located at fixed
    sources that lie in the block is carried by fixed gates of the block. -/
theorem receipt_gates {Op : Nat → Type} {C : CircuitDescription Op} {W : Type} {width : Nat}
    {S : C.Gate → Prop} {τ : W → C.Trace} {bits : W → Bits width}
    {source : Fin width → Option C.Gate} (w₀ : W)
    (located : ∀ w, Materialized (τ w) (bits w) source)
    (inside : ∀ j g, source j = some g → S g) :
    ∃ out : Fin width → C.Gate, ∀ w j, S (out j) ∧ τ w (out j) = bits w j := by
  have gate (j : Fin width) : ∃ g, source j = some g := by
    have at' := located w₀ j
    cases h : source j with
    | none => simp [h] at at'
    | some g => exact ⟨g,rfl⟩
  refine ⟨fun j => (gate j).choose,fun w j => ⟨inside j _ (gate j).choose_spec,?_⟩⟩
  have at' := located w j
  rw [(gate j).choose_spec] at at'
  exact Option.some.inj at'

/-- The work route saturates. Sending the opened value itself always
    suffices, so a regeneration premise can only hold below its width:
    the certified traffic never exceeds the bits one opening shows,
    however large the declared store. -/
theorem regeneration_width {Op : Nat → Type} {W K : Type} {width c k : Nat}
    {eval : ∀ {n}, Op n → Bits n → Bool} {E : W → Prop} {A : W → K → Bool}
    {value : W → Bits width} (regeneration : A ↛[eval, E, c, k] value) : k < width :=
  Nat.lt_of_not_ge fun enough => regeneration
    (Complexity.relax eval E (Complexity.raw eval E A value c) (Nat.le_refl _) enough)

end Verity.PoUB
