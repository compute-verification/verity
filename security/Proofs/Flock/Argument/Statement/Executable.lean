import Proofs.Flock.Argument.Table.Knowledge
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
  addresses (`row`), as the AND of the XOR sums of its two source lists (`eval_product`).
* `Placed.trace`: the trace a satisfying witness gives, and `Placed.correct`: every claimed gate follows.
* `RowsOpen`: on every satisfying witness, each port's commitment in the statement is the row commitment
  of the port's gates in that trace under the salt at the port's salt addresses. This is correctness of
  the table's SHA-512 and HM96 rows with the wiring from the port's words to them (`TableAccepted.opens`,
  for a table the executable accepts).
* `rerun_sound_table`: `RerunSound` of the table's extractor for `t.statement l`, under any leaf scheme.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game
open Verity.Flock.Argument

variable {t : Table} {S : Statement}

/-- **Where a table's statement holds the claimed instances of the executable's circuit.** `addr h i` is the
witness address of position `i` of instance `h`; position `0` is the instance's constant. A row with no
sources is zero. -/
structure Placed (t : Table) (S : Statement) where
  addr : ℕ → ℕ → Fin (2 ^ S.m)
  one : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, bit (z (addr h 0)) = true
  row : ∀ z : Witness S.m, S.Satisfies z → ∀ h ∈ t.ids, ∀ u < t.wiring.units, ∀ r < t.wiring.rows,
    bit (z (addr h (1 + t.wiring.inputs + u * t.wiring.rows + r))) =
      (Boolean.xorSum (t.wiring.row u r).1 (fun i => bit (z (addr h i))) &&
        Boolean.xorSum (t.wiring.row u r).2 (fun i => bit (z (addr h i))))

/-! ## A product of parities as XOR sums -/

theorem foldr_xor_start (l : List Bool) (b : Bool) : List.foldr xor b l = (b ^^ List.foldr xor false l) := by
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
      rw [foldr_xor_start _ (x n), Bool.xor_comm]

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

namespace Placed

variable (p : Placed t S)

/-- **The trace a witness gives**: on every gate, the bit at the address of its instance and position. -/
def trace (z : Witness S.m) : t.circuit.Trace := fun g =>
  bit (z (p.addr (g.val / t.wiring.stride) (g.val % t.wiring.stride)))

/-- **Every claimed gate follows its wires** in the trace of a satisfying witness. -/
theorem correct {z : Witness S.m} (hz : S.Satisfies z) (g : t.circuit.Gate)
    (hg : t.wiring.claimed t.ids g.val = true) : t.circuit.correctAt Op.eval (p.trace z) g := by
  unfold CircuitDescription.correctAt
  rw [show t.circuit.gate g =
    t.wiring.gate (t.wiring.place (g.val / t.wiring.stride)) g.val (g.val % t.wiring.stride) from rfl]
  have hh : g.val / t.wiring.stride ∈ t.ids := by
    simpa only [Wiring.claimed, List.contains_eq_mem, decide_eq_true_eq] using hg
  have hs : 0 < t.wiring.stride := by unfold Wiring.stride; omega
  have hdm := Nat.div_add_mod g.val t.wiring.stride
  have hilt := Nat.mod_lt g.val hs
  rw [Nat.mul_comm] at hdm
  have htr : p.trace z g = bit (z (p.addr (g.val / t.wiring.stride) (g.val % t.wiring.stride))) := rfl
  generalize g.val / t.wiring.stride = hI at hh hdm htr ⊢
  generalize g.val % t.wiring.stride = i at hilt hdm htr ⊢
  unfold Wiring.gate
  by_cases h0 : i = 0
  · rw [ite_eq_left h0, htr, h0, p.one z hz hI hh]
    rfl
  rw [ite_eq_right h0]
  by_cases hin : i ≤ t.wiring.inputs
  · rw [ite_eq_left hin]
    trivial
  rw [ite_eq_right hin]
  have hst : t.wiring.stride = 1 + t.wiring.inputs + t.wiring.units * t.wiring.rows := rfl
  have hrows : 0 < t.wiring.rows := Nat.pos_of_ne_zero fun h => by rw [hst, h] at hilt; omega
  have hult : (i - 1 - t.wiring.inputs) / t.wiring.rows < t.wiring.units := by
    rw [Nat.div_lt_iff_lt_mul hrows]; omega
  have hrlt := Nat.mod_lt (i - 1 - t.wiring.inputs) hrows
  have hpos := Nat.div_add_mod (i - 1 - t.wiring.inputs) t.wiring.rows
  rw [Nat.mul_comm] at hpos
  unfold Wiring.at_
  generalize (i - 1 - t.wiring.inputs) / t.wiring.rows = u at hult hpos ⊢
  generalize (i - 1 - t.wiring.inputs) % t.wiring.rows = r at hrlt hpos ⊢
  unfold apply
  by_cases hall : ∀ s ∈ (t.wiring.row u r).1.map (t.wiring.place hI) ++ (t.wiring.row u r).2.map (t.wiring.place hI),
      s < g.val
  · rw [dite_eq_left hall]
    have hrow := p.row z hz hI hh u hult r hrlt
    rw [show 1 + t.wiring.inputs + u * t.wiring.rows + r = i by omega] at hrow
    -- a source of the row, as a gate of the circuit, carries its position's bit
    have hsrc : ∀ s ∈ (t.wiring.row u r).1 ++ (t.wiring.row u r).2,
        bit (z (p.addr (t.wiring.place hI s / t.wiring.stride) (t.wiring.place hI s % t.wiring.stride))) =
          bit (z (p.addr hI s)) := fun s hsm => by
      have hlt := hall (t.wiring.place hI s) (by rw [← List.map_append]; exact List.mem_map_of_mem hsm)
      unfold Wiring.place at hlt ⊢
      have hsl : s < t.wiring.stride := by omega
      rw [Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ hs, Nat.add_mul_mod_self_left,
        Nat.div_eq_of_lt hsl, Nat.mod_eq_of_lt hsl, Nat.zero_add]
    refine (htr.trans hrow).trans (Eq.trans ?_ (eval_product _ _ fun s =>
      bit (z (p.addr (s / t.wiring.stride) (s % t.wiring.stride)))).symm)
    simp only [Boolean.xorSum, List.map_map]
    congr 1 <;> congr 1 <;> refine List.map_congr_left fun s hsm => (hsrc s ?_).symm
    · exact List.mem_append_left _ hsm
    · exact List.mem_append_right _ hsm
  · rw [dite_eq_right hall]
    trivial

end Placed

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
variable {D Sl : Type} [Inhabited D]

/-- **The table's extractor is knowledge sound for the executable's statement**, at a fixed table and any leaf scheme.
Over a fresh run and `reruns ≥ 1` reruns of any prover `σ` of the table's game, the verifier accepts while `answer`,
read through the placement's witness map, is no witness of `t.statement l` with probability at most
`ε_know(σ, reruns)`. -/
theorem rerun_sound_table {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (p : Placed t I.S) (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m)) (hopen : RowsOpen p l salt) (reruns : ℕ) (hK : 1 ≤ reruns) :
    RerunSound (I.game H E Lf) (fun out => out.accepted = true) (fun w => (t.statement l).Holds Op.eval w)
      (answer A H E Lf I.S I.sch (listAll A I.sch) (p.witness l salt)) reruns
      (fun σ => I.knowledgeError H E Lf σ reruns) :=
  rerun_sound hA H E Lf I (listAll A I.sch) (listAll_decodes A I.sch) (fun w => (t.statement l).Holds Op.eval w)
    (p.witness l salt) (fun _ hz => p.holds l salt hopen hz) reruns hK

end FlockArgument
