import Proofs.Flock.Chain.Executable
import Proofs.Flock.Soundness.ExecPlacement
import Proofs.Flock.VBridge.Unit

/-!
# The executable's table is placed in the statement the verifier accepted

`Placed t S` (`Executable.lean`) for `S` the block R1CS of an accepted statement `st` (`Layout.model`) and `t`
the table the executable reads of it.

* `Reads t st source`: what `t` holds of `st`'s circuit. An instance is `units_per_vu` copies of the unit net
  below its constant; a computed row reads the net's row, each column at its position in the instance and
  the net's constant at position `0`; input row `r` of unit `u` reads the input position `source u r`, and is
  claimed false where there is none.
* `InputsCopy source msg`: in every satisfying witness, input row `r` of every unit slot carries what the
  column `msg g p` of its source `p` carries, and `0` where it has no source. This is Δ's copies into the
  unit's leaf ports with the forced-zero rows, and stays a hypothesis here.
* `placed`: `Placed t (L.model regs)` for a flat unit. Instance `h`, the `k`-th of the table, is template
  instance `k % g` of block `k / g`; its constant is the pin, input position `p` is at `msg (k % g) p`, and
  row `r` of unit `u` is at column `r` of unit slot `(k % g) · units_per_vu + u`.

The computed rows come from the placement of the unit's rows (`Layout.placement`) through one copy of the
stack (`sat_stack`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Model Verity Verity.Flock.Argument

/-! ## A row's product of parities -/

/-- A fold of exclusive ors over the first `n` indices is their `xorSum`. -/
theorem fold_xor (n : ℕ) (f : ℕ → Bool) :
    n.fold (fun i _ acc => acc ^^ f i) false = Boolean.xorSum (List.range n) f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.fold_succ, ih, List.range_succ]
    unfold Boolean.xorSum
    rw [List.map_append, List.foldr_append]
    simp only [List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, Bool.xor_false]
    generalize (List.range n).map f = l
    induction l with
    | nil => simp
    | cons x l hl => rw [List.foldr_cons, List.foldr_cons, Bool.xor_assoc, hl]

/-- The `xorSum` of a function of the index over a list's indices is the list's. -/
theorem xorSum_range {l : List ℕ} {v : ℕ → Bool} {f : ℕ → Bool} (h : ∀ i (hi : i < l.length), f i = v l[i]) :
    Boolean.xorSum (List.range l.length) f = Boolean.xorSum l v := by
  unfold Boolean.xorSum
  congr 1
  refine List.ext_getElem (by simp) fun i h1 _ => ?_
  have hi : i < l.length := by simpa using h1
  simp [h i hi]

/-- **A row's value**: the product of the two parities of `v` over the row's sources. -/
theorem eval_row (p : List ℕ × List ℕ) (v : ℕ → Bool) :
    Op.eval (.product p.1.length p.2.length)
        (fun j => v ((p.1 ++ p.2)[j.val]'(by simp [List.length_append]))) =
      (Boolean.xorSum p.1 v && Boolean.xorSum p.2 v) := by
  obtain ⟨a, b⟩ := p
  dsimp only
  have h : ∀ x : Bits (a.length + b.length), Op.eval (.product a.length b.length) x =
      (a.length.fold (fun i _ acc => acc ^^ if h : i < a.length + b.length then x ⟨i, h⟩ else false) false &&
        b.length.fold
          (fun i _ acc => acc ^^ if h : a.length + i < a.length + b.length then x ⟨a.length + i, h⟩ else false)
          false) :=
    fun _ => rfl
  rw [h, fold_xor, fold_xor]
  congr 1
  · exact xorSum_range fun i hi => by
      rw [dite_eq_left (by omega)]
      exact congrArg v (List.getElem_append_left hi)
  · exact xorSum_range fun i hi => by
      rw [dite_eq_left (by omega)]
      exact congrArg v (by rw [List.getElem_append_right (Nat.le_add_right a.length i)]; simp)

/-! ## What the table reads of the statement -/

variable {t : Table} {st : Stmt}

/-- The position in an instance of column `c` of unit `u`'s copy of the unit net: the constant's is `0`. -/
def unitPosition (t : Table) (constPos u c : ℕ) : ℕ :=
  if c = constPos then 0 else 1 + t.wiring.inputs + u * t.wiring.rows + c

/-- **What the executable's table reads of an accepted statement's circuit.** An instance is `units_per_vu`
copies of the unit net's rows below its constant. Input row `r` of unit `u` reads the input position
`source u r` twice, or nothing; a computed row reads the net's row. -/
structure Reads (t : Table) (st : Stmt) (source : ℕ → ℕ → Option ℕ) : Prop where
  units : t.wiring.units = st.c.upv
  rows : t.wiring.rows = st.c.unit.constPos
  /-- the table's instances fit the statement's blocks -/
  count : t.ids.length ≤ st.c.g * 2 ^ (st.m - st.c.kLog)
  input : ∀ u < st.c.upv, ∀ r < st.c.unit.inWords * WORD,
    t.wiring.row u r = ((source u r).toList, (source u r).toList)
  /-- a source is an input position -/
  port : ∀ u < st.c.upv, ∀ r < st.c.unit.inWords * WORD, ∀ p, source u r = some p → 0 < p ∧ p ≤ t.wiring.inputs
  computed : ∀ u < st.c.upv, ∀ r, st.c.unit.inWords * WORD ≤ r → r < st.c.unit.constPos →
    t.wiring.row u r =
      ((st.c.unit.a.row r).toList.map (unitPosition t st.c.unit.constPos u),
        (st.c.unit.b.row r).toList.map (unitPosition t st.c.unit.constPos u))

variable (L : FlockSoundness.Layout st) (regs : List (Region st.c.kLog (st.m - st.c.kLog)))

/-- **The unit inputs carry their sources.** In every block of a satisfying witness, input row `r` of unit `u`
of template instance `g` carries what the column `msg g p` of its source `p` carries, and `0` without one. -/
def InputsCopy (source : ℕ → ℕ → Option ℕ) (msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)) : Prop :=
  ∀ z : Witness (L.model regs).m, (L.model regs).Satisfies z → ∀ (o : Fin (2 ^ (L.model regs).nbl)) (g u r : ℕ),
    g < st.c.g → u < st.c.upv → r < st.c.unit.inWords * WORD →
    ∀ x : Fin (2 ^ (L.model regs).kLog), x.val = st.c.unitRange.slot (g * st.c.upv + u) + r →
      bit ((L.model regs).block z o x) =
        ((source u r).map fun p => bit ((L.model regs).block z o (msg g p))).getD false

/-- **The column of a position of template instance `g`**: the pin, an input position's message column, or a
unit slot's row. -/
noncomputable def column (t : Table) (msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)) (g i : ℕ) :
    Fin (2 ^ (L.model regs).kLog) :=
  if i = 0 then (L.model regs).pin
  else if i ≤ t.wiring.inputs then msg g i
  else Fin.ofNat _ (st.c.unitRange.slot (g * st.c.upv + (i - 1 - t.wiring.inputs) / t.wiring.rows) +
    (i - 1 - t.wiring.inputs) % t.wiring.rows)

/-- **The witness address of a position of an instance**: the `k`-th instance of the table is template
instance `k % g` of block `k / g`. -/
noncomputable def addr (t : Table) (msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)) (h i : ℕ) :
    Fin (2 ^ (L.model regs).m) :=
  (L.model regs).addr (Fin.ofNat _ (t.ids.idxOf h / st.c.g)) (column L regs t msg (t.ids.idxOf h % st.c.g) i)

variable {L regs}

/-- Row `c` of unit `u` is at column `c` of unit slot `g · units_per_vu + u`. -/
theorem column_row (msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)) (g u : ℕ) {c : ℕ} (hc : c < t.wiring.rows) :
    column L regs t msg g (1 + t.wiring.inputs + u * t.wiring.rows + c) =
      Fin.ofNat _ (st.c.unitRange.slot (g * st.c.upv + u) + c) := by
  have e : 1 + t.wiring.inputs + u * t.wiring.rows + c - 1 - t.wiring.inputs = c + t.wiring.rows * u := by
    rw [Nat.mul_comm]; omega
  unfold column
  rw [ite_eq_right (by omega), ite_eq_right (by omega), e, Nat.add_mul_div_left _ _ (by omega),
    Nat.div_eq_of_lt hc, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc, Nat.zero_add]

/-- A flat unit's column below its slot's end, as the placement of the stack holds it. -/
theorem col_stackCol_flat (ht : st.c.tmpl = none) {g u : ℕ} (hg : g < st.c.g) (hu : u < st.c.upv)
    (c : Fin (unitRows st L.unit_built).w) :
    L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c) =
      Fin.ofNat _ (st.c.unitRange.slot (g * st.c.upv + u) + c.val) := by
  have hv := L.col_stackCol regs hg hu c
  rw [upos_flat ht] at hv
  refine Fin.ext ?_
  rw [hv, Fin.val_ofNat, Nat.mod_eq_of_lt (hv ▸ (L.col regs hg _).isLt)]

/-- **One unit slot's rows hold** in every block of a satisfying witness, and its constant is one. -/
theorem unit_sat {g u : ℕ} (hg : g < st.c.g) (hu : u < st.c.upv) {z : Witness (L.model regs).m}
    (hz : (L.model regs).Satisfies z) (o : Fin (2 ^ (L.model regs).nbl)) :
    (unitRows st L.unit_built).Sat
        (fun c => bit ((L.model regs).block z o
          (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c)))) ∧
      bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu (unitRows st L.unit_built).one))) = true := by
  have hs := rowsSat_of_satisfies (L.placement regs hg) hz o
  refine ⟨FlockVBridge.sat_stack _ _ hu hs, ?_⟩
  have h1 := FlockVBridge.stack_one _ _ hu hs
  rw [h1, (L.placement regs hg).one_eq hz o]
  rfl

/-- **The executable's table is placed in the accepted statement**, for a flat unit whose inputs carry
their sources. -/
noncomputable def placed (ht : st.c.tmpl = none) {source : ℕ → ℕ → Option ℕ} (hr : Reads t st source)
    {msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)} (hin : InputsCopy L regs source msg) :
    Placed t (L.model regs) where
  addr := addr L regs t msg
  one z hz h _ := by
    have h1 := hz.2.1 (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
    show bit ((L.model regs).block z _ (column L regs t msg _ 0)) = true
    unfold column
    rw [ite_eq_left rfl, h1]
    rfl
  row z hz h hh u hu r hrow := by
    rw [hr.units] at hu
    have hrc : r < st.c.unit.constPos := hr.rows ▸ hrow
    have hk : t.ids.idxOf h < st.c.g * 2 ^ (st.m - st.c.kLog) :=
      lt_of_lt_of_le (List.idxOf_lt_length_iff.2 hh) hr.count
    have hg : t.ids.idxOf h % st.c.g < st.c.g :=
      Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.zero_mul] at hk; omega)
    obtain ⟨hsat, hone⟩ := unit_sat hg hu hz (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
    have hn := L.unitRows_nIn
    have hnc := L.unitRows_nIn_nComp
    rw [lunit_flat ht] at hnc
    -- a position's value is its column's in the instance's block
    have hval : ∀ i, bit (z (addr L regs t msg h i)) =
        bit ((L.model regs).block z (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
          (column L regs t msg (t.ids.idxOf h % st.c.g) i)) := fun _ => rfl
    -- a column of the unit below its constant, at its position
    have hcol : ∀ c : Fin (unitRows st L.unit_built).w, c.val < st.c.unit.constPos →
        bit (z (addr L regs t msg h (1 + t.wiring.inputs + u * t.wiring.rows + c.val))) =
          bit ((L.model regs).block z (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
            (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c))) := fun c hc => by
      rw [hval, column_row msg _ u (hr.rows ▸ hc), col_stackCol_flat ht hg hu c]
    refine Eq.trans ?_ (eval_row (t.wiring.row u r) fun i => bit (z (addr L regs t msg h i))).symm
    by_cases hin' : r < st.c.unit.inWords * WORD
    · rw [hval, column_row msg _ u hrow, hr.input u hu r hin']
      have hlt : st.c.unitRange.slot (t.ids.idxOf h % st.c.g * st.c.upv + u) + r < 2 ^ (L.model regs).kLog :=
        L.unit_slot_lt (L.slot_lt hg hu) (lt_of_lt_of_le hin' (L.fit st.c.unitNet).2)
      rw [hin z hz _ _ u r hg hu hin' _ (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt hlt])]
      cases hs : source u r with
      | none => rfl
      | some p =>
        obtain ⟨hp0, hp1⟩ := hr.port u hu r hin' p hs
        show _ = (Boolean.xorSum [p] _ && Boolean.xorSum [p] _)
        simp only [Boolean.xorSum, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, Bool.xor_false,
          Bool.and_self, Option.map_some, Option.getD_some]
        rw [hval]
        unfold column
        rw [ite_eq_right (by omega), ite_eq_left hp1]
    · have hi : r - (unitRows st L.unit_built).nIn < (unitRows st L.unit_built).nComp := by omega
      have hcomp : ((unitRows st L.unit_built).comp ⟨_, hi⟩).val = r := by
        show (unitRows st L.unit_built).nIn + (r - (unitRows st L.unit_built).nIn) = r
        omega
      have hlog := L.lunitLog_le (L.slot_lt hg hu)
      have ha := L.unitRows_a hlog ⟨_, hi⟩
      have hb := L.unitRows_b hlog ⟨_, hi⟩
      rw [hcomp, lunit_flat ht] at ha hb
      have htopo := (unitRows st L.unit_built).topo ⟨_, hi⟩
      -- a column the row reads, at its position
      have hread : ∀ c ∈ (unitRows st L.unit_built).a ⟨_, hi⟩ ++ (unitRows st L.unit_built).b ⟨_, hi⟩,
          bit (z (addr L regs t msg h (unitPosition t st.c.unit.constPos u c.val))) =
            bit ((L.model regs).block z (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
              (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c))) := fun c hc => by
        unfold unitPosition
        rcases htopo c hc with hlt | heq
        · have hcl : c.val < st.c.unit.constPos := by
            have : (⟨r - (unitRows st L.unit_built).nIn, hi⟩ : Fin _).val = r - (unitRows st L.unit_built).nIn := rfl
            omega
          rw [ite_eq_right (by omega), hcol c hcl]
        · have hc1 : c = (unitRows st L.unit_built).one := Fin.ext heq
          rw [ite_eq_left (by omega), hc1, hone, hval]
          unfold column
          rw [ite_eq_left rfl, hz.2.1]
          rfl
      have hself := hcol ((unitRows st L.unit_built).comp ⟨_, hi⟩) (by omega)
      rw [hcomp] at hself
      rw [hself]
      refine (hsat ⟨_, hi⟩).trans ?_
      rw [hr.computed u hu r (by omega) hrc, ← ha, ← hb]
      simp only [Spot.Sampling.xorSum_map]
      congr 1
      · exact Boolean.xorSum_congr fun c hc => (hread c (List.mem_append_left _ hc)).symm
      · exact Boolean.xorSum_congr fun c hc => (hread c (List.mem_append_right _ hc)).symm

end FlockChain
