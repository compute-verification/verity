module

public import Proofs.Pous.Continuous.Verdict
public import PousVerifier.Verdict
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Data.Nat.Size
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init

/-!
# The PoUS verdict unit's code is the analysis's

`PousCheck.Verdict` (`verity/protocols/accounting/pous/verifier/check/PousCheck/Verdict.lean`) is the verdict unit
`PousVerdict_v1{K, M, LIMIT}` as executable code: its gates (`prog`), a run of a program (`Prog.eval`), and the
verdicts and acceptance a run decides. The difftest
`tests/verity/protocols/accounting/memory/pous/verifier/check/test_verdict_difftest.py` runs `prog` against the Definition's
compiled circuit (`verdict_circuit.PousVerdict`). This file proves the code is `Continuous/Verdict.lean`'s, so the
difftest holds the Definition to `verdictProg`.

* `prog_eq`: the code's `prog`, gate for gate, is `verdictProg`; so `VerdictIs` holds of it (`verdictIs_prog`).
* `eval_eq`: the code runs a program as `Claims.Sampling.Prog.eval` does.
* `verdicts_eq`, `encode_eq`, `accepts_iff`: the code's verdicts, input layout and acceptance are the analysis's.
* `prog_eval`, `prog_accepts`: `verdictProg_eval` and `verdict_accepts` read through the code: run by the code, `prog`'s
  output is `accepts M` of the code's verdicts, and `1` iff `contAccepts M` holds on records with those verdicts.

What stays a test: the deployed unit is the descriptor flattened (`AuditStatement.prog`), and no Lean reads a descriptor into
gates, so that the Definition's circuit is `prog` at given statics is the difftest's, at the statics it runs.
-/

@[expose] public section

namespace PousVerdict.Code

open Claims.Sampling Claims.Sampling.Univ Pous

/-! ## The gates -/

/-- A gate of the code as the analysis's. -/
def toB : PousVerifier.Verdict.Gate → BGate
  | .input => .input
  | .const b => .const b
  | .not i => .not i
  | .and ws => .and ws
  | .xor ws => .xor ws

/-- The code's gates as the analysis's list. -/
def toL (gs : Array PousVerifier.Verdict.Gate) : List BGate := gs.toList.map toB

/-- The code's gates and the wires it returns beside them, as the analysis's. -/
def lift {α : Type} (st : Array PousVerifier.Verdict.Gate × α) : List BGate × α := (toL st.1, st.2)

/-- The code's program as the analysis's. -/
def toProg (C : PousVerifier.Verdict.Prog) : Claims.Sampling.Prog := ⟨toL C.gates, C.outs⟩

theorem toL_push (gs : Array PousVerifier.Verdict.Gate) (g : PousVerifier.Verdict.Gate) :
    toL (gs.push g) = toL gs ++ [toB g] := by
  simp only [toL, Array.toList_push, List.map_append, List.map_cons, List.map_nil]

theorem toL_append (gs : Array PousVerifier.Verdict.Gate) (l : List PousVerifier.Verdict.Gate) :
    toL (gs ++ l) = toL gs ++ l.map toB := by
  simp only [toL, Array.toList_appendList, List.map_append]

theorem length_toL (gs : Array PousVerifier.Verdict.Gate) : (toL gs).length = gs.size := by
  simp only [toL, List.length_map, Array.length_toList]

theorem map_toB_xor {α : Type} (f : α → List ℕ) (l : List α) :
    (l.map fun a => PousVerifier.Verdict.Gate.xor (f a)).map toB = l.map fun a => BGate.xor (f a) := by
  simp only [List.map_map, Function.comp_def, toB]

theorem recordBits_eq : PousVerifier.Verdict.recordBits = recordBits := rfl
theorem digestBits_eq : PousVerifier.Verdict.digestBits = digestBits := rfl
theorem inputs_eq : PousVerifier.Verdict.inputs = inputs := rfl
theorem beWires_eq : PousVerifier.Verdict.beWires = beWires := rfl
theorem constWires_eq : PousVerifier.Verdict.constWires = constWires := rfl

theorem carries_eq : ∀ (l : List (ℕ × ℕ)) (gs : Array PousVerifier.Verdict.Gate) (c : ℕ),
    lift (PousVerifier.Verdict.carries gs l c) = carries (toL gs) l c
  | [], _, _ => rfl
  | (x, p) :: r, gs, c => by
    have ih := carries_eq r
      (((gs.push (.xor [x, c])).push (.and [p, gs.size])).push (.xor [x, gs.size + 1])) (gs.size + 2)
    simp only [toL_push, List.append_assoc, List.cons_append, List.nil_append, toB] at ih
    simp only [PousVerifier.Verdict.carries, carries, length_toL]
    rw [← ih]
    rfl

theorem chain_eq (w1 : ℕ) (gs : Array PousVerifier.Verdict.Gate) (a s : List ℕ) (c0 : ℕ) :
    lift (PousVerifier.Verdict.chain w1 gs a s c0) = chain w1 (toL gs) a s c0 := by
  have h := carries_eq (a.zip ((List.range (a.zip s).length).map (gs.size + ·)))
    (gs ++ (a.zip s).map fun xy => PousVerifier.Verdict.Gate.xor [xy.1, xy.2, w1]) c0
  simp only [toL_append, map_toB_xor] at h
  simp only [PousVerifier.Verdict.chain, chain, length_toL, ← h, lift]

theorem sums_eq (gs : Array PousVerifier.Verdict.Gate) (ps cs : List ℕ) :
    lift (PousVerifier.Verdict.sums gs ps cs) = sums (toL gs) ps cs := by
  simp only [PousVerifier.Verdict.sums, sums, lift, toL_append, map_toB_xor, length_toL]

theorem litGates_eq (K w0 w1 j : ℕ) : (PousVerifier.Verdict.litGates K w0 w1 j).map toB = litGates K w0 w1 j := by
  simp only [PousVerifier.Verdict.litGates, litGates, List.map_append, map_toB_xor, recordBits_eq, digestBits_eq,
    beWires_eq, constWires_eq]

theorem roundGates_eq (K LIMIT w0 w1 j : ℕ) (gs : Array PousVerifier.Verdict.Gate) :
    lift (PousVerifier.Verdict.roundGates K LIMIT w0 w1 j gs) = roundGates K LIMIT w0 w1 j (toL gs) := by
  have hl : toL gs ++ litGates K w0 w1 j = toL (gs ++ PousVerifier.Verdict.litGates K w0 w1 j) := by
    rw [toL_append, litGates_eq]
  have hn : (litGates K w0 w1 j).length = (PousVerifier.Verdict.litGates K w0 w1 j).length := by
    rw [← litGates_eq, List.length_map]
  simp only [roundGates, hl, hn, ← chain_eq, lift, ← sums_eq, length_toL]
  simp only [PousVerifier.Verdict.roundGates, toL_push, toB, recordBits_eq, beWires_eq, constWires_eq]

theorem initGates_eq (K : ℕ) : toL (PousVerifier.Verdict.initGates K) = initGates K := by
  simp only [toL, PousVerifier.Verdict.initGates, inputs_eq, Array.toList_push, Array.toList_replicate,
    List.append_assoc, List.cons_append, List.nil_append, List.map_append, List.map_replicate, toB, List.map_cons,
    List.map_nil, initGates]

theorem foldl_lift {α β γ : Type} (l : α → β) (f : α → γ → α) (g : β → γ → β)
    (h : ∀ st j, l (f st j) = g (l st) j) :
    ∀ (js : List γ) (st : α), l (js.foldl f st) = js.foldl g (l st)
  | [], _ => rfl
  | j :: js, st => by rw [List.foldl_cons, List.foldl_cons, foldl_lift l f g h js, h]

theorem hitStep_eq (K LIMIT : ℕ) (st : Array PousVerifier.Verdict.Gate × List ℕ) (j : ℕ) :
    lift (PousVerifier.Verdict.hitStep K LIMIT st j) = hitStep K LIMIT (lift st) j := by
  have h := roundGates_eq K LIMIT (inputs K) (inputs K + 1) j st.1
  simp only [lift] at h
  simp only [PousVerifier.Verdict.hitStep, hitStep, lift, inputs_eq, ← h]

theorem hitGates_eq (K LIMIT : ℕ) : lift (PousVerifier.Verdict.hitGates K LIMIT) = hitGates K LIMIT := by
  rw [PousVerifier.Verdict.hitGates, hitGates, foldl_lift lift _ _ (hitStep_eq K LIMIT)]
  simp only [lift, initGates_eq]

/-- `Nat.size` is the bit length. -/
theorem size_bitLength (n : ℕ) : Nat.size n = PousVerifier.Verdict.bitLength n := by
  unfold PousVerifier.Verdict.bitLength
  split
  · subst_vars
    exact Nat.size_zero
  · rename_i h
    apply le_antisymm
    · exact Nat.size_le.2 Nat.lt_log2_self
    · exact Nat.lt_size.2 (Nat.log2_self_le h)

theorem counterWidth_eq (K M : ℕ) : PousVerifier.Verdict.counterWidth K M = counterWidth K M := by
  rw [PousVerifier.Verdict.counterWidth, counterWidth, size_bitLength]

theorem countStep_eq (w1 w : ℕ) (st : Array PousVerifier.Verdict.Gate × List ℕ) (h : ℕ) :
    lift (PousVerifier.Verdict.countStep w1 w st h) = countStep w1 w (lift st) h := by
  have hc := chain_eq w1 (st.1.push (.not h)) st.2 (List.replicate w w1) st.1.size
  simp only [toL_push, toB, lift] at hc
  simp only [PousVerifier.Verdict.countStep, countStep, lift, length_toL]
  rw [← hc]
  exact sums_eq _ _ _

theorem countGates_eq (K M LIMIT : ℕ) : lift (PousVerifier.Verdict.countGates K M LIMIT) = countGates K M LIMIT := by
  have hh := hitGates_eq K LIMIT
  simp only [lift] at hh
  rw [PousVerifier.Verdict.countGates, countGates, foldl_lift lift _ _ (countStep_eq _ _), counterWidth_eq, inputs_eq]
  simp only [lift, ← hh]

/-- **The code's verdict unit is `verdictProg`**, gate for gate. -/
theorem prog_eq (K M LIMIT : ℕ) : toProg (PousVerifier.Verdict.prog K M LIMIT) = verdictProg K M LIMIT := by
  have hc := countGates_eq K M LIMIT
  simp only [lift] at hc
  have h := chain_eq (inputs K + 1) (PousVerifier.Verdict.countGates K M LIMIT).1
    (constWires (inputs K) (inputs K + 1) (counterWidth K M) M) (PousVerifier.Verdict.countGates K M LIMIT).2
    (inputs K + 1)
  simp only [lift] at h
  simp only [verdictProg, ← hc, ← h, toProg, PousVerifier.Verdict.prog, inputs_eq, constWires_eq, counterWidth_eq]

/-- **`VerdictIs` holds of the code's verdict unit.** -/
theorem verdictIs_prog (K M LIMIT : ℕ) : VerdictIs (toProg (PousVerifier.Verdict.prog K M LIMIT)) K M LIMIT :=
  fun _ _ => by rw [prog_eq]

/-! ## Running a program -/

theorem getD_toList {α : Type} (a : Array α) (i : ℕ) (d : α) : a.toList.getD i d = a.getD i d := by
  simp only [List.getD_eq_getElem?_getD, Array.getElem?_toList, Array.getD_eq_getD_getElem?]

theorem val_toB (f : ℕ → Bool) : ∀ g : PousVerifier.Verdict.Gate, g ≠ .input →
    ((toB g).val (fun i => some (f i)) none).getD false = PousVerifier.Verdict.gval f g
  | .input, h => absurd rfl h
  | .const _, _ => rfl
  | .not _, _ => rfl
  | .and ws, _ => by
    simp only [toB, BGate.val, mapM_some, Option.map_some, Option.getD_some, PousVerifier.Verdict.gval]
  | .xor ws, _ => by
    simp only [toB, BGate.val, mapM_some, Option.map_some, Option.getD_some, PousVerifier.Verdict.gval]

theorem wires_foldl (x : List Bool) : ∀ (gs : List PousVerifier.Verdict.Gate) (st : Array Bool × ℕ),
    (gs.map toB).foldl (fun (st : List Bool × ℕ) g =>
      match g with
      | .input => (st.1 ++ [x.getD st.2 false], st.2 + 1)
      | g => (st.1 ++ [(g.val (fun i => some (st.1.getD i false)) none).getD false], st.2)) (st.1.toList, st.2) =
      ((gs.foldl (PousVerifier.Verdict.wireStep x.toArray) st).1.toList,
        (gs.foldl (PousVerifier.Verdict.wireStep x.toArray) st).2)
  | [], _ => rfl
  | g :: gs, st => by
    rw [List.map_cons, List.foldl_cons, List.foldl_cons, ← wires_foldl x gs]
    congr 1
    cases g with
    | input =>
      simp only [toB, List.getD_eq_getElem?_getD, PousVerifier.Verdict.wireStep, Array.toList_push,
        Array.getD_eq_getD_getElem?, List.getElem?_toArray]
    | const b =>
      simp only [toB, BGate.val, Option.getD_some, PousVerifier.Verdict.wireStep, PousVerifier.Verdict.gval,
        Array.toList_push]
    | not i =>
      simp only [PousVerifier.Verdict.wireStep, Array.toList_push]
      rw [← val_toB _ (.not i) nofun]
      simp only [toB, getD_toList]
    | and ws =>
      simp only [PousVerifier.Verdict.wireStep, Array.toList_push]
      rw [← val_toB _ (.and ws) nofun]
      simp only [toB, getD_toList]
    | xor ws =>
      simp only [PousVerifier.Verdict.wireStep, Array.toList_push]
      rw [← val_toB _ (.xor ws) nofun]
      simp only [toB, getD_toList]

theorem wires_eq (C : PousVerifier.Verdict.Prog) (x : List Bool) : (toProg C).wires x = (C.wires x).toList := by
  unfold Claims.Sampling.Prog.wires PousVerifier.Verdict.Prog.wires toProg toL
  rw [← Array.foldl_toList]
  exact congrArg Prod.fst (wires_foldl x C.gates.toList (#[], 0))

/-- **The code runs a program as the analysis does.** -/
theorem eval_eq (C : PousVerifier.Verdict.Prog) (x : List Bool) : (toProg C).eval x = C.eval x := by
  rw [Claims.Sampling.Prog.eval, wires_eq, PousVerifier.Verdict.Prog.eval]
  simp only [toProg, getD_toList]

/-! ## The openings and their verdicts -/

/-- An opening of the code as the analysis's. -/
def toO (o : PousVerifier.Verdict.Opening) : RoundOpening := ⟨o.row, o.expected⟩

/-- A verdict of the code as the analysis's. -/
def toCV : PousVerifier.Verdict.RoundVerdict → ContVerdict
  | .hit => .hit
  | .wrong => .wrong
  | .late => .late
  | .reject => .reject

theorem bitsVal_eq : PousVerifier.Verdict.bitsVal = bitsVal := by
  funext l
  induction l with
  | nil => rfl
  | cons b l ih => simp only [PousVerifier.Verdict.bitsVal, bitsVal, ih]

theorem j_eq (o : PousVerifier.Verdict.Opening) : o.j = (toO o).j := by
  simp only [PousVerifier.Verdict.Opening.j, RoundOpening.j, PousVerifier.Verdict.beField, beField, bitsVal_eq,
    beWires_eq, toO]

theorem send_eq (o : PousVerifier.Verdict.Opening) : o.send = (toO o).send := by
  simp only [PousVerifier.Verdict.Opening.send, RoundOpening.send, PousVerifier.Verdict.beField, beField, bitsVal_eq,
    beWires_eq, toO]

theorem receipt_eq (o : PousVerifier.Verdict.Opening) : o.receipt = (toO o).receipt := by
  simp only [PousVerifier.Verdict.Opening.receipt, RoundOpening.receipt, PousVerifier.Verdict.beField, beField, bitsVal_eq,
    beWires_eq, toO]

theorem digest_eq (o : PousVerifier.Verdict.Opening) : o.digest = (toO o).digest := rfl

theorem expected_eq (o : PousVerifier.Verdict.Opening) : o.expected = (toO o).expected := rfl

theorem roundVerdict_eq (LIMIT j : ℕ) (o : PousVerifier.Verdict.Opening) :
    toCV (PousVerifier.Verdict.roundVerdict LIMIT j o) = roundVerdict LIMIT j (toO o) := by
  rw [PousVerifier.Verdict.roundVerdict, roundVerdict, j_eq, send_eq, receipt_eq, digest_eq, expected_eq]
  split_ifs <;> rfl

/-- **The code's verdicts are the analysis's.** -/
theorem verdicts_eq (LIMIT : ℕ) (os : List PousVerifier.Verdict.Opening) :
    (PousVerifier.Verdict.verdicts LIMIT os).map toCV = verdicts LIMIT (os.map toO) := by
  apply List.ext_getElem (by simp only [PousVerifier.Verdict.verdicts, List.length_map, List.length_mapIdx, verdicts])
  intro i h1 h2
  simp only [PousVerifier.Verdict.verdicts, List.getElem_map, List.getElem_mapIdx, roundVerdict_eq, verdicts]

theorem encode_eq (os : List PousVerifier.Verdict.Opening) : PousVerifier.Verdict.encode os = encode (os.map toO) := by
  simp only [PousVerifier.Verdict.encode, encode, List.flatMap_map, toO]

theorem misses_eq (vs : List PousVerifier.Verdict.RoundVerdict) :
    ((vs.map toCV).filter (· ≠ .hit)).length = PousVerifier.Verdict.misses vs := by
  rw [List.filter_map, List.length_map, PousVerifier.Verdict.misses]
  congr 1
  apply List.filter_congr
  intro v _
  cases v <;> rfl

/-- **The code accepts as the memory challenger does**: `accepts M` of the verdicts is `contAccepts M` of any records
with them. -/
theorem accepts_iff {M : ℕ} {vs : List PousVerifier.Verdict.RoundVerdict} {rs : List ContRecord}
    (hrs : rs.map (·.verdict) = vs.map toCV) :
    PousVerifier.Verdict.accepts M vs = true ↔ contAccepts (M : ℝ) rs := by
  rw [contAccepts, records_filter, hrs, misses_eq, PousVerifier.Verdict.accepts, decide_eq_true_iff]
  exact Nat.cast_le.symm

theorem fits_map {os : List PousVerifier.Verdict.Opening}
    (hfit : ∀ o ∈ os, o.row.length = recordBits ∧ o.expected.length = digestBits) :
    ∀ o ∈ os.map toO, o.Fits := by
  intro o ho
  obtain ⟨o', ho', rfl⟩ := List.mem_map.1 ho
  exact hfit o' ho'

/-- **The code's verdict unit outputs what the code accepts**: on the openings of `K ≤ 2³²` rounds of the unit's
widths, `prog`'s output, run by the code, is `accepts M` of the code's verdicts. -/
theorem prog_eval {K M LIMIT : ℕ} {os : List PousVerifier.Verdict.Opening} (hK : os.length = K) (hK32 : K ≤ 2 ^ 32)
    (hfit : ∀ o ∈ os, o.row.length = recordBits ∧ o.expected.length = digestBits) :
    (PousVerifier.Verdict.prog K M LIMIT).eval (PousVerifier.Verdict.encode os) =
      [PousVerifier.Verdict.accepts M (PousVerifier.Verdict.verdicts LIMIT os)] := by
  rw [← eval_eq, prog_eq, encode_eq, verdictProg_eval (by rw [List.length_map, hK]) hK32
    (fits_map hfit), ← verdicts_eq, misses_eq, PousVerifier.Verdict.accepts]

/-- **The code's verdict unit decides `contAccepts`**: on the openings of `K ≤ 2³²` rounds of the unit's widths, its
output, run by the code, is `1` iff the memory challenger with tolerance `M` accepts the records the code's verdicts
are. -/
theorem prog_accepts {K M LIMIT : ℕ} {os : List PousVerifier.Verdict.Opening} (hK : os.length = K) (hK32 : K ≤ 2 ^ 32)
    (hfit : ∀ o ∈ os, o.row.length = recordBits ∧ o.expected.length = digestBits) {rs : List ContRecord}
    (hrs : rs.map (·.verdict) = (PousVerifier.Verdict.verdicts LIMIT os).map toCV) :
    (PousVerifier.Verdict.prog K M LIMIT).eval (PousVerifier.Verdict.encode os) = [true] ↔ contAccepts (M : ℝ) rs := by
  rw [← eval_eq, encode_eq]
  rw [verdicts_eq] at hrs
  exact verdict_accepts (verdictIs_prog K M LIMIT) (by rw [List.length_map, hK]) hK32 (fits_map hfit) hrs

end PousVerdict.Code
