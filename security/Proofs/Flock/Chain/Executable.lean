import Proofs.Flock.Chain.Knowledge
import Definitions.Flock.Lowering
import Definitions.Core.Boolean
import evidence.Constructions.Flock.Statement

/-!
# Knowledge soundness for the statement the executable verifier checks

The running verifier's statement is `Table.statement` (`evidence/Constructions/Flock/Statement.lean`): the
unit netlist repeated for every instance of the population, the gates of the table's instances claimed,
the table's row commitments as ports under the native HM96 row commitment (`rowCommitment`). The table
game's statement is a block R1CS (`Model.Statement`). This module joins the two.

* `Placed t S`: where `S` holds the claimed instances of `t`'s circuit. Every position of every claimed
  instance has an address in the witness (`addr`); on every witness satisfying `S` the constant's address
  holds one (`one`) and every netlist row's address holds the row's product of parities at its sources'
  addresses (`row`). `Placed.ofSums` takes the rows in the deployed form, an AND of XOR sums (`eval_product`).
* `Placed.trace`: the trace a satisfying witness gives, and `Placed.correct`: every claimed gate follows.
* `RowsOpen`: on every satisfying witness, each port's commitment in the statement is the row commitment
  of the port's gates in that trace under the salt at the port's salt addresses. This is correctness of
  the table's SHA-512 and HM96 rows with the wiring from the port's words to them, and stays a hypothesis.
* `knowledge_sound_table`: `Security.KnowledgeSound` for `t.statement l`.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game
open Verity.Flock.Argument

variable {t : Table} {S : Statement}

open private parity from evidence.Constructions.Flock.Statement

/-- **Where a table's statement holds the claimed instances of the executable's circuit.** `addr h i` is the
witness address of position `i` of instance `h`; position `0` is the constant. -/
structure Placed (t : Table) (S : Statement) where
  addr : ℕ → ℕ → Fin (2 ^ S.m)
  one : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, bit (z (addr h 0)) = true
  row : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, ∀ u < t.wiring.units, ∀ r < t.wiring.rows,
    bit (z (addr h (1 + t.wiring.inputs + u * t.wiring.rows + r))) =
      Op.eval (.product (t.wiring.row u r).1.length (t.wiring.row u r).2.length) fun j =>
        bit (z (addr h (((t.wiring.row u r).1 ++ (t.wiring.row u r).2)[j.val]'(by
          simp [List.length_append]))))

/-- The gate of the executable's circuit at an index. -/
theorem gate_eq (w : Wiring) (n : ℕ) (g : (w.circuit n).Gate) :
    (w.circuit n).gate g =
      if g.val = 0 then .apply .one Fin.elim0
      else if (g.val - 1) % w.stride < w.inputs then .input
      else apply g.val
        ((w.row (((g.val - 1) % w.stride - w.inputs) / w.rows) (((g.val - 1) % w.stride - w.inputs) % w.rows)).1.map
          (w.place ((g.val - 1) / w.stride)))
        ((w.row (((g.val - 1) % w.stride - w.inputs) / w.rows) (((g.val - 1) % w.stride - w.inputs) % w.rows)).2.map
          (w.place ((g.val - 1) / w.stride))) :=
  rfl

theorem eval_product_congr {a b a' b' : ℕ} (ha : a = a') (hb : b = b') (x : Bits (a + b)) (y : Bits (a' + b'))
    (h : ∀ j : Fin (a + b), x j = y ⟨j.val, by omega⟩) : Op.eval (.product a b) x = Op.eval (.product a' b') y := by
  subst ha hb
  congr 1
  funext j
  exact h j

namespace Placed

variable (p : Placed t S)

/-- **The trace a witness gives**: one on the constant, and on every other gate the bit at the address of
its instance and position. -/
def trace (z : Witness S.m) : t.circuit.Trace := fun g =>
  g.val = 0 || bit (z (p.addr ((g.val - 1) / t.wiring.stride) ((g.val - 1) % t.wiring.stride + 1)))

/-- The trace at a position of a claimed instance, read at its address. -/
theorem trace_place {z : Witness S.m} (hz : S.Satisfies z) {h : ℕ} (hh : h ∈ t.ids) {i : ℕ}
    (hi : i ≤ t.wiring.stride) (g : t.circuit.Gate) (hg : g.val = t.wiring.place h i) :
    p.trace z g = bit (z (p.addr h i)) := by
  unfold trace
  rw [hg]
  unfold Wiring.place
  by_cases h0 : i = 0
  · subst h0
    simp [p.one z hz h hh]
  · have hs : 0 < t.wiring.stride := by omega
    have e : h * t.wiring.stride + i - 1 = (i - 1) + t.wiring.stride * h := by
      rw [Nat.mul_comm]; omega
    have hne : ¬ h * t.wiring.stride + i = 0 := by omega
    simp only [h0, ↓reduceIte, hne, decide_false, Bool.false_or]
    rw [e, Nat.add_mul_div_left _ _ hs, Nat.add_mul_mod_self_left, Nat.div_eq_of_lt (by omega),
      Nat.mod_eq_of_lt (by omega), Nat.zero_add, Nat.sub_add_cancel (by omega)]

/-- **Every claimed gate follows its wires** in the trace of a satisfying witness. -/
theorem correct {z : Witness S.m} (hz : S.Satisfies z) (g : t.circuit.Gate)
    (hg : t.wiring.claimed t.ids g.val = true) : t.circuit.correctAt Op.eval (p.trace z) g := by
  unfold CircuitDescription.correctAt
  rw [show t.circuit.gate g = _ from gate_eq t.wiring t.population g]
  by_cases h0 : g.val = 0
  · rw [ite_eq_left h0]
    simp [trace, h0, Op.eval]
  rw [ite_eq_right h0]
  have hh : (g.val - 1) / t.wiring.stride ∈ t.ids := by
    have := hg
    simp only [Wiring.claimed, Bool.or_eq_true, beq_iff_eq, List.contains_eq_mem, decide_eq_true_eq] at this
    exact this.resolve_left h0
  have hlt : g.val < 1 + t.population * t.wiring.stride := g.isLt
  have hs : 0 < t.wiring.stride := Nat.pos_of_ne_zero fun h => by rw [h] at hlt; omega
  have hdm := Nat.div_add_mod (g.val - 1) t.wiring.stride
  have hilt := Nat.mod_lt (g.val - 1) hs
  rw [Nat.mul_comm] at hdm
  generalize (g.val - 1) / t.wiring.stride = hI at hh hdm ⊢
  generalize (g.val - 1) % t.wiring.stride = i at hilt hdm ⊢
  have hplace : ∀ s, 0 < s → t.wiring.place hI s = hI * t.wiring.stride + s := fun s hs0 => by
    unfold Wiring.place; rw [ite_eq_right (by omega)]
  by_cases hin : i < t.wiring.inputs
  · rw [ite_eq_left hin]
    trivial
  rw [ite_eq_right hin]
  have hst : t.wiring.stride = t.wiring.inputs + t.wiring.units * t.wiring.rows := rfl
  have hrows : 0 < t.wiring.rows := Nat.pos_of_ne_zero fun h => by rw [hst, h] at hilt; omega
  have hult : (i - t.wiring.inputs) / t.wiring.rows < t.wiring.units := by
    rw [Nat.div_lt_iff_lt_mul hrows]; omega
  have hrlt := Nat.mod_lt (i - t.wiring.inputs) hrows
  have hpos := Nat.div_add_mod (i - t.wiring.inputs) t.wiring.rows
  rw [Nat.mul_comm] at hpos
  generalize (i - t.wiring.inputs) / t.wiring.rows = u at hult hpos ⊢
  generalize (i - t.wiring.inputs) % t.wiring.rows = r at hrlt hpos ⊢
  unfold apply
  by_cases hall : ∀ s ∈ (t.wiring.row u r).1.map (t.wiring.place hI) ++ (t.wiring.row u r).2.map (t.wiring.place hI),
      s < g.val
  · rw [dite_eq_left hall]
    have hself : p.trace z g = bit (z (p.addr hI (i + 1))) :=
      p.trace_place hz hh (by omega) g (by rw [hplace _ (by omega)]; omega)
    have hrow := p.row z hz hI hh u hult r hrlt
    rw [show 1 + t.wiring.inputs + u * t.wiring.rows + r = i + 1 by omega] at hrow
    rw [hself, hrow]
    refine eval_product_congr (List.length_map _).symm (List.length_map _).symm _ _ fun j => ?_
    have hjlt : j.val < ((t.wiring.row u r).1 ++ (t.wiring.row u r).2).length := by
      simp [List.length_append]
    have hmem : t.wiring.place hI (((t.wiring.row u r).1 ++ (t.wiring.row u r).2)[j.val]'hjlt) ∈
        (t.wiring.row u r).1.map (t.wiring.place hI) ++ (t.wiring.row u r).2.map (t.wiring.place hI) := by
      rw [← List.map_append]
      exact List.mem_map_of_mem (List.getElem_mem hjlt)
    have hsg := hall _ hmem
    have hsle : ((t.wiring.row u r).1 ++ (t.wiring.row u r).2)[j.val]'hjlt ≤ t.wiring.stride := by
      by_cases hs0 : ((t.wiring.row u r).1 ++ (t.wiring.row u r).2)[j.val]'hjlt = 0
      · omega
      · rw [hplace _ (by omega)] at hsg; omega
    exact (p.trace_place hz hh hsle _ (by simp [← List.map_append])).symm
  · rw [dite_eq_right hall]
    trivial

end Placed

/-! ## A product of parities as XOR sums -/

theorem foldr_xor (l : List Bool) (b : Bool) : List.foldr xor b l = (b ^^ List.foldr xor false l) := by
  induction l with
  | nil => simp
  | cons x l ih => simp only [List.foldr_cons, ih, Bool.xor_left_comm]

theorem parity_eq (x : ℕ → Bool) : ∀ n, parity n x = Boolean.xorSum (List.range n) x
  | 0 => rfl
  | n + 1 => by
      have ih := parity_eq x n
      unfold parity at ih ⊢
      rw [Nat.fold_succ, ih]
      simp only [Boolean.xorSum, List.range_succ, List.map_append, List.foldr_append, List.map_cons,
        List.map_nil, List.foldr_cons, List.foldr_nil, Bool.xor_false]
      rw [foldr_xor _ (x n), Bool.xor_comm]

theorem xorSum_range (l : List ℕ) (v : ℕ → Bool) (f : ℕ → Bool) (h : ∀ i (hi : i < l.length), f i = v l[i]) :
    Boolean.xorSum (List.range l.length) f = Boolean.xorSum l v := by
  unfold Boolean.xorSum
  congr 1
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp only [List.getElem_map, List.getElem_range]
  exact h i (by simpa using h1)

/-- **The executable's row operation is the deployed row**: the product of the parities of its two source
lists, as the AND of their XOR sums. -/
theorem eval_product (a b : List ℕ) (v : ℕ → Bool) :
    Op.eval (.product a.length b.length)
        (fun j : Fin (a.length + b.length) => v ((a ++ b)[j.val]'(by simp [List.length_append]))) =
      (Boolean.xorSum a v && Boolean.xorSum b v) := by
  simp only [Op.eval, parity_eq]
  congr 1
  · refine xorSum_range a v _ fun i hi => ?_
    rw [dite_eq_left (by omega)]
    simp [List.getElem_append_left hi]
  · refine xorSum_range b v _ fun i hi => ?_
    rw [dite_eq_left (by omega)]
    simp [List.getElem_append_right]

/-- **`Placed` from rows in the deployed form**: each netlist row's address holds the AND of the XOR sums of
its two source lists' addresses. -/
def Placed.ofSums (addr : ℕ → ℕ → Fin (2 ^ S.m))
    (one : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, bit (z (addr h 0)) = true)
    (row : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, ∀ u < t.wiring.units, ∀ r < t.wiring.rows,
      bit (z (addr h (1 + t.wiring.inputs + u * t.wiring.rows + r))) =
        (Boolean.xorSum (t.wiring.row u r).1 (fun i => bit (z (addr h i))) &&
          Boolean.xorSum (t.wiring.row u r).2 (fun i => bit (z (addr h i))))) : Placed t S where
  addr := addr
  one := one
  row := fun z hz h hh u hu r hr => (row z hz h hh u hu r hr).trans (eval_product _ _ _).symm

/-- **The rows open**: on every satisfying witness, each port's commitment in the statement is the row
commitment of the port's gates in the witness's trace, under the salt at the port's salt addresses. For a
parsed table this is correctness of its SHA-512 and HM96 rows, with the copies from each port's words to
them and the public regions that hold the digests. -/
def RowsOpen (p : Placed t S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)) : Prop :=
  ∀ z : Witness S.m, S.Satisfies z → ∀ i : Fin l.length,
    rowCommitment (l.get i).1.slot ((l.get i).1.read (p.trace z)) (fun k => bit (z (salt i k))) = (l.get i).2

/-- **The witness of the executable's statement a table's witness gives.** -/
def Placed.witness (p : Placed t S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)) (z : Witness S.m) : (t.statement l).Witness where
  trace := p.trace z
  blind := fun i k => bit (z (salt i k))

/-- **The reduction**: every witness satisfying the table's statement gives a witness of the executable's. -/
theorem Placed.holds (p : Placed t S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ S.m)) (hopen : RowsOpen p l salt) {z : Witness S.m}
    (hz : S.Satisfies z) : (t.statement l).Holds Op.eval (p.witness l salt z) :=
  ⟨fun g hg => p.correct hz g hg, fun i => hopen z hz i⟩

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

open Classical in
/-- **Knowledge soundness of one plain Flock table for the executable's statement**, at a fixed table. For
every prover `σ` of the table's game, the verifier accepts while the extractor returns no witness of
`t.statement l` with probability at most `ε_know(σ, reruns)`. -/
theorem knowledge_sound_table {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (I : PlainTable A) (p : Placed t I.S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m)) (hopen : RowsOpen p l salt) (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (I.game H E))
      (Seed := Fin reruns → Coins (I.game H E))
      (fun _ w => (t.statement l).Holds Op.eval w) id (fun σ c _ => play (I.game H E) σ c)
      (fun _ out => out.accepted = true)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun σ _ ev => mean (fun r : Tape (I.game H E) σ × (Fin reruns → Tape (I.game H E) σ) =>
          ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤ I.knowledgeError H E σ reruns) :=
  knowledge_sound hA H E I (fun w => (t.statement l).Holds Op.eval w) (p.witness l salt)
    (fun _ hz => p.holds l salt hopen hz) reruns hK

end FlockChain
