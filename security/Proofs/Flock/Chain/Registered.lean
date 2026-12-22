import Proofs.Flock.Chain.RunPremises
import evidence.Constructions.Flock.Spot
import Proofs.Flock.Claims.Complete.Json.Stmt
import Proofs.Flock.Soundness.Discharge.Composed.CustodyJ

/-!
# The table of a selected child, from the verifier's own setup

What the executable's table of a statement is, as a function of the statement's public file: its claimed
instances are the units of the sample the file's header holds, its population is the file's, and its commitments
are the file's digests (`table_reads`).
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Aliased
open Verity.Flock.Argument (Table table)
open Verity.Flock.Argument.Table (read)

/-- **What a table the executable parses takes of the statement's public file**: the population the file was
sampled from, the units of the sample in its header as the claimed instances, and its digests as the
commitments. -/
theorem table_reads {st : Stmt} {t : Table} (h : table st = .ok t) :
    ∃ population a b draw sample, st.pub.population = some (population, a, b) ∧
      J.get st.pub.header "unit_draw" "public file" = .ok draw ∧ Draw.UnitSample.ofJson draw = .ok sample ∧
      sample.population = population ∧ t.population = population ∧ t.ids = sample.units.toList ∧
      t.commitments = st.pub.digests.toList := by
  replace h : Table.read st = .ok t := by
    unfold table at h
    obtain ⟨r, hr, h⟩ := except_bind_ok h
    split at h
    · cases h; exact hr
    · cases h
  unfold Table.read at h
  dsimp only at h
  rcases hp : st.pub.population with _ | ⟨population, a, b⟩ <;> rw [hp] at h <;> dsimp only at h
  · cases h
  obtain ⟨draw, hdraw, h⟩ := except_bind_ok h
  obtain ⟨sample, hsample, h⟩ := except_bind_ok h
  obtain ⟨hc1, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨-, h⟩ := ite_then_throw h
  obtain ⟨-, h⟩ := ite_else_throw h
  rcases hback : st.c.ports.back? with _ | out <;> rw [hback] at h <;> dsimp only at h
  · cases h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨src, -, h⟩ := except_bind_ok h
  obtain ⟨_, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain ⟨found, -, h⟩ := except_bind_ok h
  rcases hres : List.mapM id found.toList with _ | result <;> rw [hres] at h <;> dsimp only at h
  · cases h
  obtain ⟨ps, -, h⟩ := except_bind_ok h
  obtain ⟨-, h⟩ := ite_else_throw h
  obtain rfl := Except.ok.inj h
  simp only [Bool.and_eq_true, beq_iff_eq] at hc1
  exact ⟨population, a, b, draw, sample, rfl, hdraw, hsample, hc1.1.2, rfl, rfl, rfl⟩

set_option maxHeartbeats 2000000 in
/-- The population a decoded sample holds is its `population` field. -/
theorem ofJson_population {j : Lean.Json} {D : Draw.UnitSample} (h : Draw.UnitSample.ofJson j = .ok D) :
    J.nat j "population" "unit_draw" = .ok D.population := by
  unfold Draw.UnitSample.ofJson at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    assumption

set_option maxHeartbeats 2000000 in
/-- The public file `HmOut.loadPublic` returns is `HmRow.loadPublic`'s of the circuit with no output word. -/
theorem loadPublic_row {tags : Tags} {c : Circuit} {f : ByteArray} {pop : Public}
    (h : HmOut.loadPublic tags c f = .ok pop) : HmRow.loadPublic tags { c with outPorts := #[] } f = .ok pop := by
  unfold HmOut.loadPublic at h
  dsimp only at h
  simp only [Refine.throw_bind'] at h
  repeat' walk_step
  all_goals
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    assumption

theorem subset_population (n h : ℕ) :
    J.nat (norm (Verity.Flock.Plain.subset n #[h])) "population" "unit_draw" = .ok n := rfl

theorem subset_units (n h : ℕ) :
    ∃ a, J.arr (norm (Verity.Flock.Plain.subset n #[h])) "units" "unit_draw" = .ok a ∧
      a.mapM (J.asNat · "U2: a drawn unit") = .ok #[h] := by
  refine ⟨#[Lean.toJson h], ?_, by rw [Array.mapM_eq_mapM_toList]; rfl⟩
  have e : (Lean.toJson #[h] : Lean.Json) = .arr #[Lean.toJson h] := by
    show Lean.Json.arr (#[h].map Lean.toJson) = _
    simp
  have : norm (Verity.Flock.Plain.subset n #[h]) = norm (Lean.Json.mkObj [("k", Lean.toJson (1 : ℕ)),
      ("law", .str "subset"), ("population", Lean.toJson n), ("units", .arr #[Lean.toJson h])]) := by
    unfold Verity.Flock.Plain.subset
    rw [e]
    rfl
  rw [this]
  rfl

/-- **The table of a statement set up at the one-unit subset sample claims that unit**: its instances are
`[h]` and its population is the sample's. -/
theorem table_subset {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
    {partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt} {t : Table} {n h : ℕ}
    (hs : Stmt.setupHidden tags cf pf coins tables (some (norm (Verity.Flock.Plain.subset n #[h]))) partition
      program = .ok st)
    (ht : table st = .ok t) : t.population = n ∧ t.ids = [h] ∧ t.commitments = st.pub.digests.toList := by
  obtain ⟨pop, hl, hd⟩ := HiddenExec.setupHidden_sampled hs
  have hu := FlockComplete.JsonRT.unitSample_of (loadPublic_row hl) hd
  obtain ⟨population, a, b, draw, sample, -, hg, hof, hp, htp, hti, htc⟩ := table_reads ht
  have hdraw : draw = norm (Verity.Flock.Plain.subset n #[h]) := by
    simp only [J.get, hu] at hg
    exact (Except.ok.inj hg).symm
  subst hdraw
  have hn : sample.population = n :=
    Except.ok.inj ((ofJson_population hof).symm.trans (subset_population n h))
  obtain ⟨⟨a', ha', hm'⟩, -, -⟩ := Composed.ofJson_shape hof
  obtain ⟨a'', ha'', hm''⟩ := subset_units n h
  rw [ha''] at ha'
  cases ha'
  have hun : sample.units = #[h] := Except.ok.inj (hm'.symm.trans hm'')
  exact ⟨htp.trans (hp.symm.trans hn), by rw [hti, hun], htc⟩

/-- **The table of a run's statement at a one-unit subset sample**: it claims that unit alone, of the sample's
population, and its commitments are the digests of the statement's public file. -/
theorem Premises.child {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
    {rest : List Accounting.Level} {ext n h : ℕ} (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
    (sample : s.sample = Verity.Flock.Plain.subset n #[h]) :
    tb.population = n ∧ tb.ids = [h] ∧ tb.commitments = t.pub.digests.toList := by
  have hs := P.setup
  rw [sample] at hs
  exact table_subset (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count hs).1 P.table

/-- **`Selects.population` and `Selects.ids` at a registered child**: the table of the statement the verifier
sets up for child `k` of block `i` has population `2 * blocks` and claims instance `2i + k` alone. -/
theorem Premises.selected {r : Verity.Flock.Argument.Registered} {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Verity.Flock.Argument.Setting} {t : Stmt} {tb : Table}
    {l : Verity.Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
    {rest : List Accounting.Level} {ext : ℕ} (h : r.setting stageOne stageTwo i k = .ok s)
    (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) :
    tb.population = 2 * r.blocks ∧ tb.ids = [2 * i.val + k.val] ∧ tb.commitments = t.pub.digests.toList := by
  obtain ⟨-, -, -, -, sample⟩ := Verity.Flock.Argument.Registered.setting_eq r h
  exact P.child sample

end FlockChain
