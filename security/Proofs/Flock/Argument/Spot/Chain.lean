import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Fintype.BigOperators
import Proofs.Flock.Argument.Spot.Claim
import evidence.Constructions.Flock.Reading

/-!
# The claim link for Flock: a witness of Flock's table statement gives Core's claim of the request

Core's circuit `D` is the chain of pairs of instances of Flock's netlist (`Chain.circuit`), with one path per child:
path `[i, k]` is instance `2i + k`, its operations the instance's constant and rows and its outputs the instance's
output row. `eval` is `Op.eval`. A key is one bit of one row commitment (`BitKey 1024`) and `opens` is the opening
relation of Flock's row commitment, bit by bit. A request resolves to its child's path and, for each gate, the bit of
the first of the child's three committed rows that lists it.

Everything here is about ONE request and ONE witness.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security Verity.Properties
open Rounds (Message)

/-! ## The whole opening relation is not binding -/

/-- **The opening relation of Flock's row commitment is not binding.** Two different tuples of 1025 bits have one
commitment under one salt, since a commitment is 1024 bits. So Core's `Commitment.Binding` holds of no `opens` that
contains every opening; `Chosen` is the binding relation, and `local_or_collision` what a witness then gives. -/
theorem not_binding : ¬Commitment.Binding (Opens rowCommitment) := by
  intro binding
  obtain ⟨x, y, ne, same⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun v : Bits 1025 => rowCommitment 0 v (fun _ => false)) (by
      show Fintype.card (Fin 1024 → Bool) < Fintype.card (Fin 1025 → Bool)
      rw [Fintype.card_fun, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin, Fintype.card_fin]
      exact Nat.pow_lt_pow_right (by decide) (by decide))
  obtain ⟨j, differ⟩ := Function.ne_iff.mp ne
  exact differ (binding ⟨0, rowCommitment 0 x (fun _ => false), 1025, j.val⟩ (x j) (y j)
    ⟨x, _, rfl, j.isLt, rfl⟩ ⟨y, _, same.symm, j.isLt, rfl⟩)

/-! ## The chain as one of Core's circuit descriptions -/

variable (c : Chain)

/-- The positions of an instance that compute: its constant, then every row. -/
def computing : List ℕ := 0 :: List.range' (c.wiring.inputs + 1) (c.wiring.units * c.wiring.rows)

/-- **Core's circuit: the chain, with one path per child.** Path `[i, k]` selects instance `2i + k`: its operations
are its constant and its rows, and its outputs its output row. -/
def described (blocks : ℕ) : CircuitDescription Op :=
  { size := 2 * blocks * c.wiring.stride
    gate := (c.circuit (2 * blocks)).gate
    outputCount := 0
    output := Fin.elim0
    parts := .group fun i : Fin blocks => .group fun k : Fin 2 =>
      .leaf (c.gates (2 * blocks) (2 * i.val + k.val) (computing c))
        (c.gates (2 * blocks) (2 * i.val + k.val) c.out.toList) }

/-- What the link reads of a chain whose instances commit their first port, the row `r₁` and their output: the
chain is well formed, `r₁` is positions of an instance, the output is rows, and every input position past the first
port is in `r₁`. -/
structure Fit (r₁ : List ℕ) : Prop where
  formed : c.wellFormed = true
  small : ∀ p ∈ r₁, p < c.wiring.stride
  rows : ∀ p ∈ c.out.toList, c.wiring.inputs < p
  covered : ∀ p, c.first < p → p ≤ c.wiring.inputs → p ∈ r₁

variable {c}

theorem mem_computing {p : ℕ} : p ∈ computing c ↔ p = 0 ∨ (c.wiring.inputs < p ∧ p < c.wiring.stride) := by
  simp only [computing, List.mem_cons, List.mem_range'_1, Wiring.stride]
  omega

theorem first_le (ok : c.wellFormed = true) : c.first ≤ c.wiring.inputs := by
  simp only [Chain.wellFormed, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ok.1.1.2

theorem out_small (ok : c.wellFormed = true) : ∀ p ∈ c.out.toList, p < c.wiring.stride := by
  simp only [Chain.wellFormed, Bool.and_eq_true] at ok
  intro p mem
  obtain ⟨q, hq, rfl⟩ := List.getElem_of_mem mem
  have := Array.all_eq_true.mp ok.2 q (by simpa using hq)
  simpa using this

/-- A computing position is the instance's own: the chain borrows none. -/
theorem free_computing (ok : c.wellFormed = true) (h : ℕ) {p : ℕ} (mem : p ∈ computing c) :
    c.borrowed h p = false := by
  have le := first_le ok
  rcases mem_computing.mp mem with rfl | ⟨past, -⟩
  · simp [Chain.borrowed]
  · simp only [Chain.borrowed, Bool.and_eq_false_iff, decide_eq_false_iff_not]
    omega

theorem place_computing (ok : c.wellFormed = true) (h : ℕ) {p : ℕ} (mem : p ∈ computing c) :
    c.place h p = h * c.wiring.stride + p := by
  simp [Chain.place, free_computing ok h mem]

/-- What `computed`, `sources` and `correctAt` read of a circuit: its gate alone. -/
def isApply {n : ℕ} : Gate Op n → Bool
  | .input => false
  | .apply .. => true

def sourcesOf {size n : ℕ} (le : n ≤ size) : Gate Op n → List (Fin size)
  | .input => []
  | .apply _ src => List.ofFn fun i => (src i).castLE le

def correctOf {size n : ℕ} (le : n ≤ size) (τ : Fin size → Bool) (v : Bool) : Gate Op n → Prop
  | .input => True
  | .apply op src => v = Op.eval op fun i => τ ((src i).castLE le)

theorem computed_eq (D : CircuitDescription Op) (g : D.Gate) : D.computed g = isApply (D.gate g) := by
  unfold CircuitDescription.computed isApply
  cases D.gate g <;> rfl

theorem sources_eq (D : CircuitDescription Op) (g : D.Gate) :
    D.sources g = sourcesOf (Nat.le_of_lt g.isLt) (D.gate g) := by
  unfold CircuitDescription.sources sourcesOf
  cases D.gate g <;> rfl

theorem correct_eq (D : CircuitDescription Op) (τ : D.Trace) (g : D.Gate) :
    D.correctAt Op.eval τ g = correctOf (Nat.le_of_lt g.isLt) τ (τ g) (D.gate g) := by
  unfold CircuitDescription.correctAt correctOf
  cases D.gate g <;> rfl

theorem described_computed {blocks : ℕ} (g : (c.circuit (2 * blocks)).Gate) :
    (described c blocks).computed g = (c.circuit (2 * blocks)).computed g :=
  (computed_eq (described c blocks) g).trans (computed_eq (c.circuit (2 * blocks)) g).symm

theorem described_sources {blocks : ℕ} (g : (c.circuit (2 * blocks)).Gate) :
    (described c blocks).sources g = (c.circuit (2 * blocks)).sources g :=
  (sources_eq (described c blocks) g).trans (sources_eq (c.circuit (2 * blocks)) g).symm

theorem described_correct {blocks : ℕ} (τ : (c.circuit (2 * blocks)).Trace) (g : (c.circuit (2 * blocks)).Gate) :
    (described c blocks).correctAt Op.eval τ g = (c.circuit (2 * blocks)).correctAt Op.eval τ g :=
  (correct_eq (described c blocks) τ g).trans (correct_eq (c.circuit (2 * blocks)) τ g).symm

theorem div_mod (h : ℕ) {p g : ℕ} (at_ : g = h * c.wiring.stride + p) (lt : p < c.wiring.stride) :
    g / c.wiring.stride = h ∧ g % c.wiring.stride = p := by
  have pos := c.stride_pos
  subst at_
  exact ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt lt, Nat.zero_add],
    by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt]⟩

theorem mem_gates (ok : c.wellFormed = true) {n h : ℕ} (lt : h < n) {r : List ℕ}
    (small : ∀ p ∈ r, p < c.wiring.stride) (g : (c.circuit n).Gate) :
    g ∈ c.gates n h r ↔ g.val ∈ r.map (c.place h) := by
  rw [← Chain.gates_val ok lt small, List.mem_map_of_injective Fin.val_injective]

/-- The sources of a row, as gates of the chain: the positions its two parities read, placed in its instance. -/
theorem row_reads (ok : c.wellFormed = true) {n : ℕ} (g : (c.circuit n).Gate)
    (past : c.wiring.inputs < g.val % c.wiring.stride) :
    (c.circuit n).computed g = true ∧ ((c.circuit n).sources g).map Fin.val =
      ((c.wiring.at_ (g.val % c.wiring.stride)).1 ++ (c.wiring.at_ (g.val % c.wiring.stride)).2).map
        (c.place (g.val / c.wiring.stride)) := by
  have pos := c.stride_pos
  have inside : g.val % c.wiring.stride < c.wiring.stride := Nat.mod_lt _ pos
  have whole : g.val / c.wiring.stride * c.wiring.stride + g.val % c.wiring.stride = g.val := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
  have before := Chain.earlier ok past inside
  have guard : ∀ s ∈ (c.wiring.at_ (g.val % c.wiring.stride)).1.map (c.place (g.val / c.wiring.stride)) ++
      (c.wiring.at_ (g.val % c.wiring.stride)).2.map (c.place (g.val / c.wiring.stride)), s < g.val := by
    intro s mem
    rw [← List.map_append] at mem
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_eq (Chain.place_lt ok _ (before p hp)) whole
  have gate : (c.circuit n).gate g = Verity.Flock.Argument.apply g.val
      ((c.wiring.at_ (g.val % c.wiring.stride)).1.map (c.place (g.val / c.wiring.stride)))
      ((c.wiring.at_ (g.val % c.wiring.stride)).2.map (c.place (g.val / c.wiring.stride))) := by
    show c.wiring.gate _ _ _ = _
    unfold Wiring.gate
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  unfold CircuitDescription.computed CircuitDescription.sources
  rw [gate]
  unfold Verity.Flock.Argument.apply
  rw [dite_eq_left guard]
  refine ⟨rfl, ?_⟩
  rw [List.map_append]
  apply List.ext_getElem (by simp)
  intro j h₁ h₂
  simp

theorem constant_reads {n : ℕ} (g : (c.circuit n).Gate) (zero : g.val % c.wiring.stride = 0) :
    (c.circuit n).computed g = true ∧ (c.circuit n).sources g = [] := by
  have gate : (c.circuit n).gate g = .apply .one Fin.elim0 := by
    show c.wiring.gate _ _ _ = _
    unfold Wiring.gate
    rw [ite_eq_left zero]
  unfold CircuitDescription.computed CircuitDescription.sources
  rw [gate]
  exact ⟨rfl, rfl⟩

theorem not_outside {α : Type} [BEq α] (l : List α) (g : α) (yes : l.contains g = true)
    (out : (!l.contains g) = true) : False := by
  rw [yes] at out
  exact Bool.noConfusion out

theorem computing_small : ∀ p ∈ computing c, p < c.wiring.stride := fun p mem => by
  have := c.stride_pos
  rcases mem_computing.mp mem with rfl | ⟨-, lt⟩ <;> omega

/-! ## A child's path -/

section Child

variable {r₁ : List ℕ} {blocks : ℕ} (fit : Fit c r₁) (i : Fin blocks) (k : Fin 2)
include fit

/-- A gate of the child's operations is a computing position of its instance. -/
theorem at_computing {g : (c.circuit (2 * blocks)).Gate}
    (mem : g ∈ c.gates (2 * blocks) (2 * i.val + k.val) (computing c)) :
    ∃ p ∈ computing c, g.val / c.wiring.stride = 2 * i.val + k.val ∧ g.val % c.wiring.stride = p := by
  obtain ⟨p, hp, at_⟩ := List.mem_map.mp
    ((mem_gates fit.formed (by omega) computing_small g).mp mem)
  rw [place_computing fit.formed _ hp] at at_
  exact ⟨p, hp, div_mod _ at_.symm (computing_small p hp)⟩

/-- **The child's path is one of Core's queries.** -/
theorem query_child : (described c blocks).query [i.val, k.val] = some
    ⟨(c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).contains,
      ((c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).flatMap (described c blocks).sources).filter
        (!(c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).contains ·),
      c.gates (2 * blocks) (2 * i.val + k.val) c.out.toList⟩ := by
  have lt : 2 * i.val + k.val < 2 * blocks := by omega
  have located : (described c blocks).locate [i.val, k.val] = some
      (c.gates (2 * blocks) (2 * i.val + k.val) (computing c), c.gates (2 * blocks) (2 * i.val + k.val) c.out.toList) := by
    simp [CircuitDescription.locate, described, Subcircuits.find, i.isLt, k.isLt]
    rfl
  have nodup : (c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).Nodup := by
    apply List.Nodup.of_map Fin.val
    rw [Chain.gates_val fit.formed lt computing_small]
    have plain : (computing c).map (c.place (2 * i.val + k.val)) =
        (computing c).map ((2 * i.val + k.val) * c.wiring.stride + ·) :=
      List.map_congr_left fun p mem => place_computing fit.formed _ mem
    rw [plain]
    refine List.Nodup.map (fun a b e => Nat.add_left_cancel e) ?_
    unfold computing
    exact List.nodup_cons.mpr ⟨by simp [List.mem_range'_1], List.nodup_range'⟩
  have computed : (c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).all (described c blocks).computed = true := by
    refine List.all_eq_true.mpr fun g mem => ?_
    obtain ⟨p, hp, -, hm⟩ := at_computing fit i k mem
    rcases mem_computing.mp hp with rfl | ⟨past, -⟩
    · exact (described_computed g).trans (constant_reads g hm).1
    · exact (described_computed g).trans (row_reads fit.formed g (hm ▸ past)).1
  have outs : (c.gates (2 * blocks) (2 * i.val + k.val) c.out.toList).all
      (c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).contains = true := by
    refine List.all_eq_true.mpr fun g mem => ?_
    obtain ⟨p, hp, at_⟩ := List.mem_map.mp ((mem_gates fit.formed lt (out_small fit.formed) g).mp mem)
    rw [List.contains_iff_mem]
    exact (mem_gates fit.formed lt computing_small g).mpr
      (List.mem_map.mpr ⟨p, mem_computing.mpr (.inr ⟨fit.rows p hp, out_small fit.formed p hp⟩), at_⟩)
  unfold CircuitDescription.query
  rw [located]
  exact ite_eq_left (And.intro nodup (And.intro computed outs))

/-- The layout of the chain whose instances commit their first port, the row `r₁` and their output. -/
abbrev rowsLayout (c : Chain) (r₁ : List ℕ) (blocks : ℕ) : Sampled.PortLayout (c.circuit (2 * blocks)) :=
  c.layout [(List.range c.first).map (· + 1), r₁, c.out.toList] blocks

/-- The commitments of an instance's three rows, as the commitments of the two stages its child reads them from. -/
def stageOne (cs : ℕ → Bits 1024) : Fin blocks → ℕ → Bits 1024 :=
  fun _ q => if q = 0 then cs 0 else if q = 3 then cs 2 else cs 1

def stageTwo (k : Fin 2) (cs : ℕ → Bits 1024) : ℕ → Bits 1024 := fun _ => if k.val = 0 then cs 2 else cs 0

omit fit in
theorem table_rows (cs : ℕ → Bits 1024) :
    c.table r₁ i k (stageOne cs) (stageTwo k cs) =
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)] := by
  unfold Chain.table stageOne stageTwo
  split <;> simp_all

/-- **The statement of a child over Core's circuit**: the chain's statement of child `k` of block `i`, whose three
ports carry the commitments `cs` of the instance's rows. -/
def childStatement (c : Chain) (r₁ : List ℕ) {blocks : ℕ} (i : Fin blocks) (k : Fin 2) (cs : ℕ → Bits 1024) :
    CircuitStatement (described c blocks) rowCommitment :=
  ⟨(rowsLayout c r₁ blocks).child i k, (rowsLayout c r₁ blocks).ports (stageOne cs) (stageTwo k cs) i k⟩

/-- A position of one of the three rows, placed in the child's instance, is a gate some port of the child lists. -/
theorem listed (cs : ℕ → Bits 1024) {row : List ℕ}
    (is : row ∈ [(List.range c.first).map (· + 1), r₁, c.out.toList]) {q : ℕ} (hq : q ∈ row)
    {g : (c.circuit (2 * blocks)).Gate} (at_ : g.val = c.place (2 * i.val + k.val) q) :
    ∃ e ∈ (childStatement c r₁ i k cs).ports, g ∈ e.1.gates := by
  have ports := Chain.layout_ports fit.formed fit.small i k (stageOne cs) (stageTwo k cs)
  rw [table_rows] at ports
  obtain ⟨commitment, entry⟩ : ∃ z, (row, z) ∈
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)] := by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at is
    rcases is with rfl | rfl | rfl
    · exact ⟨cs 0, by simp⟩
    · exact ⟨cs 1, by simp⟩
    · exact ⟨cs 2, by simp⟩
  have placed := List.mem_map_of_mem (f := fun e : List ℕ × Bits 1024 =>
    (e.1.map (c.place (2 * i.val + k.val)), e.2)) entry
  rw [← ports] at placed
  obtain ⟨e, mem, eq⟩ := List.mem_map.mp placed
  have vals : e.1.gates.map Fin.val = row.map (c.place (2 * i.val + k.val)) := (Prod.mk.inj eq).1
  have inside : g.val ∈ e.1.gates.map Fin.val := by
    rw [vals]
    exact List.mem_map.mpr ⟨q, hq, at_.symm⟩
  exact ⟨e, mem, (List.mem_map_of_injective Fin.val_injective).mp inside⟩

/-- **The child's path fits its statement**: the statement claims every gate of the path, and its ports list every
input and output of the path. -/
theorem child_fits (cs : ℕ → Bits 1024) : ∃ leaf, (described c blocks).query [i.val, k.val] = some leaf ∧
    (∀ g, leaf.contains g = true → (childStatement c r₁ i k cs).inside g) ∧
    ∀ g ∈ leaf.inputs ++ leaf.outputs,
      Keyed (childStatement c r₁ i k cs) (keyOfPorts (childStatement c r₁ i k cs).ports) g := by
  have lt : 2 * i.val + k.val < 2 * blocks := by omega
  refine ⟨_, query_child fit i k, fun g inside => ?_, fun g mem => keyed_of_mem _ ?_⟩
  · obtain ⟨p, hp, hd, hm⟩ := at_computing fit i k (List.contains_iff_mem.mp inside)
    have free := free_computing fit.formed (2 * i.val + k.val) hp
    show c.owner blocks g.val = some ⟨i, k⟩
    unfold Chain.owner
    simp only [hd, hm, free, Bool.false_eq_true, ↓reduceIte]
    rw [dite_eq_left (by omega)]
    congr 2
    · exact Fin.ext (by show (2 * i.val + k.val) / 2 = i.val; omega)
    · exact Fin.ext (by show (2 * i.val + k.val) % 2 = k.val; omega)
  · rcases List.mem_append.mp mem with input | output
    · obtain ⟨reads, outside⟩ := List.mem_filter.mp input
      obtain ⟨x, hx, source⟩ := List.mem_flatMap.mp reads
      obtain ⟨p, hp, hd, hm⟩ := at_computing fit i k hx
      have source : g ∈ (c.circuit (2 * blocks)).sources x :=
        Eq.mp (congrArg (fun l => g ∈ l) (described_sources x)) source
      rcases mem_computing.mp hp with rfl | ⟨past, small⟩
      · rw [(constant_reads x hm).2] at source
        exact nomatch source
      · have vals := (row_reads fit.formed x (hm ▸ past)).2
        rw [hd, hm] at vals
        obtain ⟨q, hq, at_⟩ := List.mem_map.mp (vals ▸ List.mem_map_of_mem (f := Fin.val) source)
        have before := Chain.earlier fit.formed past small q hq
        have raw : ¬q ∈ computing c := fun own => by
          have : g ∈ c.gates (2 * blocks) (2 * i.val + k.val) (computing c) :=
            (mem_gates fit.formed lt computing_small g).mpr (List.mem_map.mpr ⟨q, own, at_⟩)
          have yes : (c.gates (2 * blocks) (2 * i.val + k.val) (computing c)).contains
              (g : (c.circuit (2 * blocks)).Gate) = true := List.contains_iff_mem.mpr this
          exact not_outside _ _ yes outside
        have range : 0 < q ∧ q ≤ c.wiring.inputs := by
          have := mt mem_computing.mpr raw
          omega
        by_cases low : q ≤ c.first
        · exact listed fit i k cs (row := (List.range c.first).map (· + 1)) (by simp)
            (List.mem_map.mpr ⟨q - 1, List.mem_range.mpr (by omega), by omega⟩) at_.symm
        · exact listed fit i k cs (row := r₁) (by simp) (fit.covered q (by omega) range.2) at_.symm
    · obtain ⟨q, hq, at_⟩ := List.mem_map.mp ((mem_gates fit.formed lt (out_small fit.formed) g).mp output)
      exact listed fit i k cs (row := c.out.toList) (by simp) hq at_.symm

end Child

/-! ## A request -/

/-- **What a request means in Core's terms.** A request that parses to a child and the commitments of its instance's
three rows resolves to the child's path and, for each gate, its bit of the first of those rows that lists it. -/
def resolve (c : Chain) (r₁ : List ℕ) (blocks : ℕ)
    (parse : Message → Option (Fin blocks × Fin 2 × (ℕ → Bits 1024))) (q : Message) :
    Option (Statement (described c blocks) (BitKey 1024)) :=
  (parse q).map fun x => ([x.1.val, x.2.1.val], keyOfPorts (childStatement c r₁ x.1 x.2.1 x.2.2).ports)

variable {r₁ : List ℕ} {blocks : ℕ}

/-- A witness of Flock's statement of instance `2i + k` among independent instances, as a witness of the child's
statement over Core's circuit: its trace read in the chain, with the same salts. -/
theorem child_of_plain (fit : Fit c r₁) (i : Fin blocks) (k : Fin 2) (cs : ℕ → Bits 1024)
    (sp : CircuitStatement (c.wiring.circuit (2 * blocks)) rowCommitment)
    (claims : ∀ g : (c.wiring.circuit (2 * blocks)).Gate, g.val / c.wiring.stride = 2 * i.val + k.val → sp.inside g)
    (plain : sp.ports.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)].map
        fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2))
    (w : sp.Witness) (sound : sp.Holds Op.eval w) :
    ∃ w' : (childStatement c r₁ i k cs).Witness, (childStatement c r₁ i k cs).Holds Op.eval w' := by
  obtain ⟨length, holds⟩ := Chain.child_holds fit.formed fit.small i k (stageOne cs) (stageTwo k cs) sp claims
    (by rw [table_rows]; exact plain) w sound
  exact ⟨⟨c.lift w.trace (2 * i.val + k.val), fun q => w.blind (q.cast length)⟩,
    fun g own => (described_correct _ g).mpr (holds.1 g own), holds.2⟩

/-- **The claim link for Flock, with every opening.** Let the request parse to child `k` of block `i` and the
commitments `cs`, and let `sp` be a statement about instance `2i + k` among independent instances that claims that
instance's gates and lists its three rows under `cs`. If `sp` has a witness, Core's claim of the request holds, over
the chain, with `opens` the opening relation of Flock's row commitment. -/
theorem local_child (fit : Fit c r₁) (parse : Message → Option (Fin blocks × Fin 2 × (ℕ → Bits 1024)))
    {q : Message} {i : Fin blocks} {k : Fin 2} {cs : ℕ → Bits 1024} (parsed : parse q = some (i, k, cs))
    (sp : CircuitStatement (c.wiring.circuit (2 * blocks)) rowCommitment)
    (claims : ∀ g : (c.wiring.circuit (2 * blocks)).Gate, g.val / c.wiring.stride = 2 * i.val + k.val → sp.inside g)
    (plain : sp.ports.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)].map
        fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2))
    (witnessed : ∃ w : sp.Witness, sp.Holds Op.eval w) :
    Local (described c blocks) Op.eval (Opens rowCommitment) (resolve c r₁ blocks parse) q := by
  obtain ⟨w, sound⟩ := witnessed
  obtain ⟨w', holds⟩ := child_of_plain fit i k cs sp claims plain w sound
  obtain ⟨leaf, found, claimed, keyed⟩ := child_fits fit i k cs
  exact local_of_holds Op.eval _ (childStatement c r₁ i k cs) (by simp [resolve, parsed]) found claimed keyed w' holds

/-- **The claim link for Flock, with one opening per commitment.** As `local_child` with the binding relation
`Chosen`: if `sp` has a witness, Core's claim of the request holds or Flock's row commitment has a collision, which
the witness and the kept opening are. -/
theorem local_child_or_collision (fit : Fit c r₁)
    (parse : Message → Option (Fin blocks × Fin 2 × (ℕ → Bits 1024)))
    {q : Message} {i : Fin blocks} {k : Fin 2} {cs : ℕ → Bits 1024} (parsed : parse q = some (i, k, cs))
    (sp : CircuitStatement (c.wiring.circuit (2 * blocks)) rowCommitment)
    (claims : ∀ g : (c.wiring.circuit (2 * blocks)).Gate, g.val / c.wiring.stride = 2 * i.val + k.val → sp.inside g)
    (plain : sp.ports.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)].map
        fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2))
    (witnessed : ∃ w : sp.Witness, sp.Holds Op.eval w) :
    Local (described c blocks) Op.eval (Chosen rowCommitment) (resolve c r₁ blocks parse) q ∨
      Nonempty (Collision rowCommitment) := by
  obtain ⟨w, sound⟩ := witnessed
  obtain ⟨w', holds⟩ := child_of_plain fit i k cs sp claims plain w sound
  obtain ⟨leaf, found, claimed, keyed⟩ := child_fits fit i k cs
  exact local_or_collision Op.eval _ (childStatement c r₁ i k cs) (by simp [resolve, parsed]) found claimed keyed
    w' holds

/-! ## Flock's table -/

/-- **The claim link at Flock's table of a request.** `tb` is the table Flock's verifier reads for the request and
`l` its ports. Let the table have the chain's netlist and population, claim instance `2i + k` alone, and list the
chain's three rows, under the commitments `cs` the request parses to. Then a request whose statement
`tb.statement l` has a witness is true in Core's sense: the contrapositive is what `rare_plain` and `rare_masked`
ask of a false request. -/
theorem local_table (fit : Fit c r₁) (parse : Message → Option (Fin blocks × Fin 2 × (ℕ → Bits 1024)))
    {q : Message} {i : Fin blocks} {k : Fin 2} {cs : ℕ → Bits 1024} (parsed : parse q = some (i, k, cs))
    (tb : Table) (l : Ports tb.circuit.Gate 1024) (wiring : tb.wiring = c.wiring)
    (population : tb.population = 2 * blocks) (ids : tb.ids = [2 * i.val + k.val]) (ports : tb.ports = .ok l)
    (rows : tb.rows.map (·.gates) = [(List.range c.first).map (· + 1), r₁, c.out.toList])
    (digests : ∀ p < 3, rowBits 1024 (tb.commitments.getD p .empty) = cs p)
    (witnessed : ∃ w, (tb.statement l).Holds Op.eval w) :
    Local (described c blocks) Op.eval (Opens rowCommitment) (resolve c r₁ blocks parse) q ∧
      (Local (described c blocks) Op.eval (Chosen rowCommitment) (resolve c r₁ blocks parse) q ∨
        Nonempty (Collision rowCommitment)) := by
  have three : tb.rows.length = 3 := by simpa using congrArg List.length rows
  have placed := Table.ports_placed ids three ports
  obtain ⟨wiring', rows', population', ids', commitments⟩ := tb
  simp only at wiring population ids rows digests placed
  subst wiring population ids
  have plain : l.map (fun e => (e.1.gates.map Fin.val, e.2)) =
      [((List.range c.first).map (· + 1), cs 0), (r₁, cs 1), (c.out.toList, cs 2)].map
        fun e => (e.1.map (c.wiring.place (2 * i.val + k.val)), e.2) := by
    rw [placed]
    rcases rows' with _ | ⟨x₀, _ | ⟨x₁, _ | ⟨x₂, _ | ⟨x₃, R⟩⟩⟩⟩ <;> simp at rows
    obtain ⟨g₀, g₁, g₂⟩ := rows
    simp [List.zipIdx, g₀, g₁, g₂]
    have d := fun p lt => digests p lt
    simp only [List.getD_eq_getElem?_getD] at d
    exact ⟨d 0 (by decide), d 1 (by decide), d 2 (by decide)⟩
  have claims : ∀ g : (c.wiring.circuit (2 * blocks)).Gate, g.val / c.wiring.stride = 2 * i.val + k.val →
      (Table.statement ⟨c.wiring, rows', 2 * blocks, [2 * i.val + k.val], commitments⟩ l).inside g := by
    intro g at_
    show [2 * i.val + k.val].contains (g.val / c.wiring.stride) = true
    rw [at_]
    simp
  exact ⟨local_child fit parse parsed _ claims plain witnessed,
    local_child_or_collision fit parse parsed _ claims plain witnessed⟩

end FlockArgument.Spot
