import Proofs.Flock.Chain.Executable
import Proofs.Flock.Soundness.ExecPlacement
import Proofs.Flock.VBridge.Unit

/-!
# The executable's table is placed in the statement the verifier accepted

`Placed t S` (`Executable.lean`) for `S` the block R1CS of an accepted statement `st` (`Layout.model`) and `t`
the table the executable reads of it.

* `Reads t st source`: what `t` holds of `st`'s circuit. Its instances are independent, each
  `units_per_vu` copies of the unit net below its constant; a computed row reads the net's row, each column
  at its position in the instance and the net's constant at position `0`; input row `r` of unit `u` reads the
  input position `source u r`, and is a free column where there is none.
* `InputsCopy source msg`: in every satisfying witness, an input row of a unit slot that reads position `p`
  carries what the column `msg g p` carries. This is Δ's copies into the unit's leaf ports.
* `placed`: `Placed t (L.model regs)` for a flat unit. Instance `h`, the `k`-th of the table, is template
  instance `k % g` of block `k / g`; its constant is the pin, input position `p` is at `msg (k % g) p`, and
  row `r` of unit `u` is at column `r` of unit slot `(k % g) · units_per_vu + u`.

The computed rows come from one unit copy's rows in the accepted statement (`unit_rows`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockSoundness FlockSoundness.Model Verity Verity.Flock.Argument

/-! ## What the table reads of the statement -/

variable {t : Table} {st : Stmt}

/-- The position in an instance of column `c` of unit `u`'s copy of the unit net: the constant's is `0`. -/
def unitPosition (t : Table) (constPos u c : ℕ) : ℕ :=
  if c = constPos then 0 else 1 + t.wiring.inputs + u * t.wiring.rows + c

/-- **What the executable's table reads of an accepted statement's circuit.** Its instances are independent,
each `units_per_vu` copies of the unit net's rows below its constant. Input row `r` of unit `u` reads the
input position `source u r`, and is a free column where there is none; a computed row reads the net's row. -/
structure Reads (t : Table) (st : Stmt) (source : ℕ → ℕ → Option ℕ) : Prop where
  unchained : t.wiring.chained = false
  units : t.wiring.units = st.c.upv
  rows : t.wiring.rows = st.c.unit.constPos
  /-- the table's instances fit the statement's blocks -/
  count : t.ids.length ≤ st.c.g * 2 ^ (st.m - st.c.kLog)
  input : ∀ u < st.c.upv, ∀ r < st.c.unit.inWords * WORD,
    t.wiring.row u r = (source u r).map fun p => ([p], [p])
  /-- a source is an input position -/
  port : ∀ u < st.c.upv, ∀ r < st.c.unit.inWords * WORD, ∀ p, source u r = some p → 0 < p ∧ p ≤ t.wiring.inputs
  computed : ∀ u < st.c.upv, ∀ r, st.c.unit.inWords * WORD ≤ r → r < st.c.unit.constPos →
    t.wiring.row u r =
      some ((st.c.unit.a.row r).toList.map (unitPosition t st.c.unit.constPos u),
        (st.c.unit.b.row r).toList.map (unitPosition t st.c.unit.constPos u))

/-- **Copy `u` of template instance `g` satisfies the unit's rows**, with its constant at one, at the copy's
columns in any block of a witness satisfying the accepted statement. -/
theorem unit_rows (L : FlockSoundness.Layout st) (regs : List (Region st.c.kLog (st.m - st.c.kLog))) {g : ℕ}
    (hg : g < st.c.g) {u : ℕ} (hu : u < st.c.upv) {z : Witness (L.model regs).m}
    (hz : (L.model regs).Satisfies z) (o : Fin (2 ^ (L.model regs).nbl)) :
    (unitRows st L.unit_built).Sat (fun c => bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu c)))) ∧
      bit ((L.model regs).block z o
        (L.col regs hg ((unitRows st L.unit_built).stackCol st.c.upv hu (unitRows st L.unit_built).one))) = true := by
  have hsat := rowsSat_of_satisfies (L.placement regs hg) hz o
  refine ⟨FlockVBridge.sat_stack _ _ hu hsat, ?_⟩
  rw [FlockVBridge.stack_one _ _ hu hsat, (L.placement regs hg).one_eq hz o]
  rfl

variable (L : FlockSoundness.Layout st) (regs : List (Region st.c.kLog (st.m - st.c.kLog)))

/-- **The unit inputs carry their sources.** In every block of a satisfying witness, an input row of a unit
of template instance `g` that reads input position `p` carries what the column `msg g p` carries. -/
def InputsCopy (source : ℕ → ℕ → Option ℕ) (msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)) : Prop :=
  ∀ z : Witness (L.model regs).m, (L.model regs).Satisfies z → ∀ (o : Fin (2 ^ (L.model regs).nbl)) (g u r p : ℕ),
    g < st.c.g → u < st.c.upv → r < st.c.unit.inWords * WORD → source u r = some p →
    ∀ x : Fin (2 ^ (L.model regs).kLog), x.val = st.c.unitRange.slot (g * st.c.upv + u) + r →
      bit ((L.model regs).block z o x) = bit ((L.model regs).block z o (msg g p))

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

/-- **The executable's table is placed in the accepted statement**, for a flat unit whose inputs carry
their sources. -/
noncomputable def placed (ht : st.c.tmpl = none) {source : ℕ → ℕ → Option ℕ} (hr : Reads t st source)
    {msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)} (hin : InputsCopy L regs source msg) :
    Placed t (L.model regs) where
  unchained := hr.unchained
  addr := addr L regs t msg
  one z hz h _ := by
    have h1 := hz.2.1 (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
    show bit ((L.model regs).block z _ (column L regs t msg _ 0)) = true
    unfold column
    rw [ite_eq_left rfl, h1]
    rfl
  row z hz h hh u hu r hrow a b hab := by
    rw [hr.units] at hu
    have hrc : r < st.c.unit.constPos := hr.rows ▸ hrow
    have hk : t.ids.idxOf h < st.c.g * 2 ^ (st.m - st.c.kLog) :=
      lt_of_lt_of_le (List.idxOf_lt_length_iff.2 hh) hr.count
    have hg : t.ids.idxOf h % st.c.g < st.c.g :=
      Nat.mod_lt _ (Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.zero_mul] at hk; omega)
    obtain ⟨hsat, hone⟩ := unit_rows L regs hg hu hz (Fin.ofNat _ (t.ids.idxOf h / st.c.g))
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
    by_cases hin' : r < st.c.unit.inWords * WORD
    · rw [hr.input u hu r hin'] at hab
      rcases hs : source u r with _ | p
      · rw [hs] at hab
        cases hab
      rw [hs] at hab
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hab)
      obtain ⟨hp0, hp1⟩ := hr.port u hu r hin' p hs
      have hlt : st.c.unitRange.slot (t.ids.idxOf h % st.c.g * st.c.upv + u) + r < 2 ^ (L.model regs).kLog :=
        L.unit_slot_lt (L.slot_lt hg hu) (lt_of_lt_of_le hin' (L.fit st.c.unitNet).2)
      rw [hval, column_row msg _ u hrow,
        hin z hz _ _ u r p hg hu hin' hs _ (by rw [Fin.val_ofNat, Nat.mod_eq_of_lt hlt])]
      simp only [Boolean.xorSum, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, Bool.xor_false,
        Bool.and_self]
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
      rw [hr.computed u hu r (by omega) hrc] at hab
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hab)
      rw [hself]
      refine (hsat ⟨_, hi⟩).trans ?_
      rw [← ha, ← hb]
      simp only [Spot.Sampling.xorSum_map]
      congr 1
      · exact Boolean.xorSum_congr fun c hc => (hread c (List.mem_append_left _ hc)).symm
      · exact Boolean.xorSum_congr fun c hc => (hread c (List.mem_append_right _ hc)).symm

/-- **The trace at a position of the table's `k`-th instance** is the bit at the position's column in the
instance's block. -/
theorem placed_trace (ht : st.c.tmpl = none) {source : ℕ → ℕ → Option ℕ} (hr : Reads t st source)
    {msg : ℕ → ℕ → Fin (2 ^ (L.model regs).kLog)} (hin : InputsCopy L regs source msg) (hnd : t.ids.Nodup)
    (z : Witness (L.model regs).m) {k : ℕ} (hk : k < t.ids.length) {i : ℕ} (hi : i < t.wiring.stride)
    (g : t.circuit.Gate) (hg : g.val = t.wiring.place t.ids[k] i) :
    (placed ht hr hin).trace z g =
      bit ((L.model regs).block z (Fin.ofNat _ (k / st.c.g)) (column L regs t msg (k % st.c.g) i)) := by
  have hs : 0 < t.wiring.stride := by omega
  show bit (z (addr L regs t msg (g.val / t.wiring.stride) (g.val % t.wiring.stride))) = _
  rw [hg, Unchained.place hr.unchained, Nat.mul_comm, Nat.add_comm, Nat.add_mul_div_left _ _ hs,
    Nat.add_mul_mod_self_left, Nat.div_eq_of_lt hi, Nat.mod_eq_of_lt hi, Nat.zero_add]
  unfold addr
  rw [hnd.idxOf_getElem k hk]
  rfl

end FlockChain
