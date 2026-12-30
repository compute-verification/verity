module

import all Lean.Data.Json.Basic
import all Init.Data.Ord.String
import all Init.Data.String.Defs
import Proofs.Properties.InferenceOnly.Agrees
import Proofs.Properties.InferenceOnly.DescAgree
public import Proofs.Constructions.Policy.Verifier
public import Proofs.Core.Expand
public import Proofs.Hash.StringCommitment
public import Proofs.InferenceOnly.CompliesCK
public import Proofs.Properties.InferenceOnly.DescVerdict
public import Proofs.Properties.InferenceOnly.Protocol
public import Proofs.Properties.InferenceOnly.Theta

/-!
# An accepted policy check establishes the relation, with error 0

`sound` is the relation, `core` Core's `Security.policy` from it. The auditor must fix `Limits`
before the run: at limits read off the division itself every circuit complies (`vacuous`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Policy

open Finset
open Lean (Json)
open InferenceOnlyVerifier (natOf?)
open InferenceOnlyVerifier.Theta (strAt lastWith digest ownersOf)
open InferenceOnlyVerifier.Protocol (Params Commitment Evidence instanceOf trustedOf)
open InferenceOnlyVerifier.Properties

variable {p : Params} {c : Commitment} {e : Evidence} {l : Limits} {d : RegisteredCircuit}

/-- An accept is a complying verdict of the check of record and of the division's check. `Properties.Remote` proves this
and `declared` too (`policyHeld`), and is not imported because it brings all of PoUW and PoUS. -/
theorem verdict (ok : accepts p c e = true) :
    ∃ out, InferenceOnlyVerifier.Theta.evaluate (instanceOf p e) (trustedOf p c) = .ok out ∧
      InferenceOnlyVerifier.Desc.evaluate (instanceOf p e) = .ok out ∧
      out.getObjVal? "complies" = .ok (.bool true) := by
  unfold accepts accepted at ok
  split at ok
  · obtain ⟨out, h, hd, yes, -⟩ := SecurityProofs.ProtocolAccepts _ _ _ _ _ (by assumption)
    exact ⟨out, h, hd, yes⟩
  · cases ok

/-- **An accepted case declares a registered circuit.** -/
theorem declared (ok : accepts p c e = true) : ∃ d, Declares p e d := by
  obtain ⟨out, -, hd, -⟩ := verdict ok
  obtain ⟨⟨j, hx⟩, ev⟩ := SecurityProofs.DescAgrees _ _ hd
  obtain ⟨i, P, hi, hP, D, hL, ⟨θ, hN, input⟩, n, U, hD⟩ := SecurityProofs.Decodes _ _ (ev j hx)
  exact ⟨.ofPartition D θ input n U, P, j, i, hx, hi, hP, hL, hN, hD⟩

/-- The deployed bounds at the auditor's limits, in ℕ. -/
def Complies (l : Limits) (d : RegisteredCircuit) : Prop :=
  ∀ u, d.D.size (d.𝓘.gates u) ≤ l.gamma ∧
    InferenceOnly.freshInput d (d.𝓘.gates u) * l.den ≤ l.num * d.D.size (d.𝓘.gates u)

instance instDecidableComplies : Decidable (Complies l d) := by
  unfold Complies Circuit.size InferenceOnly.freshInput Circuit.width Circuit.into
  infer_instance

/-- `sound`'s premise on widths is decidable. -/
instance instDecidableForallLeNatWDWidth : Decidable (∀ g, d.D.w g ≤ l.width) := inferInstance

/-- The deployed rate form at a parse of the case is `Complies` at the limits the parameters carry. -/
theorem complies_iff {j : Json} {i : InferenceOnlyVerifier.Instance} (hx : Expands (instanceOf p e) j)
    (hi : Parses j i) (fixed : l.FixedIn p) :
    0 < l.den ∧ ((∀ u, Meets d d.𝓘 i.gamma ((i.num : ℝ) / i.den) u) ↔ Complies l d) := by
  obtain ⟨i₀, -, ⟨-, -, -, ⟨g, hg, eg⟩, ⟨a, b, hab, ea, eb⟩, pos⟩, -, θ, o, hj, -, -⟩ := hx
  obtain rfl := SecurityProofs.parses_unique hj hi
  obtain ⟨eg', a', b', hab', ea', eb'⟩ := fixed
  obtain rfl : p.gamma = g := Except.ok.inj hg
  obtain ⟨rfl, rfl⟩ : a = a' ∧ b = b' := by
    simpa using Json.arr.inj ((Except.ok.inj (show Except.ok p.alpha = _ from hab)).symm.trans hab')
  have eg := Option.some.inj (eg.symm.trans eg')
  have ea := Option.some.inj (ea.symm.trans ea')
  have eb := Option.some.inj (eb.symm.trans eb')
  refine ⟨eb ▸ pos, forall_congr' fun u => ?_⟩
  rw [← eg, ← ea, ← eb]
  exact and_congr_right fun _ => SecurityProofs.le_ratio_iff _ _ _ _ pos

theorem mem_gates {C : Circuit} {n : ℕ} {P : Partition C n} {g : Fin C.N} {u : Fin n} :
    g ∈ P.gates u ↔ P.unit g = some u := by
  simp [Partition.gates]

/-- A gate computes in a block exactly when the block is its unit. -/
theorem mem_block {C : Circuit} {n : ℕ} (P : Partition C n) (g : Fin C.N) (j : Fin (n + 1)) :
    (describe C).computed g = true ∧ blockOf P g = j ↔ ∃ u, P.unit g = some u ∧ j = u.castSucc := by
  rw [computed_describe, show blockOf P g = ((P.unit g).map Fin.castSucc).getD (Fin.last n) from rfl]
  cases h : P.unit g with
  | none => simp [(P.input_iff g).1 h]
  | some u =>
    have : C.isInput g = false := by
      cases hi : C.isInput g
      · rfl
      · simp [(P.input_iff g).2 hi] at h
    simp [this, eq_comm]

/-- A gate computes in a unit's block exactly when it is the unit's. -/
theorem mem_unit {C : Circuit} {n : ℕ} (P : Partition C n) (x : Fin C.N) (u : Fin n) :
    ((describe C).computed x = true ∧ blockOf P x = u.castSucc) ↔ x ∈ P.gates u :=
  (mem_block P x _).trans ⟨fun ⟨_, hv, hj⟩ => mem_gates.2 (Fin.castSucc_injective _ hj ▸ hv),
    fun h => ⟨u, mem_gates.1 h, rfl⟩⟩

/-- A block's gates are its unit's. -/
theorem blockGates_unit {C : Circuit} {n : ℕ} (P : Partition C n) (u : Fin n) :
    List.toFinset (α := Fin C.N) ((describe C).blockGates (blockOf P) u.castSucc) = P.gates u := by
  ext g
  exact List.mem_toFinset.trans (((describe C).mem_blockGates _ _ g).trans (mem_unit P g u))

theorem blockGates_length {C : Circuit} {n : ℕ} (P : Partition C n) (u : Fin n) :
    ((describe C).blockGates (blockOf P) u.castSucc).length = (P.gates u).card :=
  (List.toFinset_card_of_nodup (α := Fin C.N) ((List.nodup_finRange _).filter _)).symm.trans
    (congrArg card (blockGates_unit P u))

/-- The block of the inputs computes nothing. -/
theorem blockGates_last {C : Circuit} {n : ℕ} (P : Partition C n) :
    (describe C).blockGates (blockOf P) (Fin.last n) = [] := by
  refine List.eq_nil_iff_forall_not_mem.2 fun g hg => ?_
  obtain ⟨u, -, hj⟩ := (mem_block P g _).1 ((CircuitDescription.mem_blockGates ..).1 hg)
  exact absurd hj (Fin.castSucc_lt_last u).ne'

/-- The sources a block is charged for are its unit's unregistered reads. -/
theorem charged_unit {n : ℕ} (P : Partition d.D n) (u : Fin n) : List.toFinset (α := Fin d.D.N)
    ((describe d.D).chargedSources (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf P) u.castSucc) =
      d.unregistered (P.gates u) := by
  ext g
  refine List.mem_toFinset.trans (((describe d.D).mem_chargedSources _ _ _ g).trans ?_)
  constructor
  · rintro ⟨⟨r, inside, read⟩, paid⟩
    have out : g ∉ P.gates u := fun hg => by
      obtain ⟨op, same⟩ := (mem_unit P g u).2 hg
      rw [ite_eq_left op] at paid
      exact paid same
    refine mem_sdiff.2 ⟨mem_filter.2 ⟨mem_univ _, out, r, (mem_unit P r u).1 inside,
      (mem_sources_describe _ r g).1 read⟩, fun hθ => ?_⟩
    have op : (describe d.D).computed g = false := by rw [computed_describe d.D g, d.θ_input g hθ]; rfl
    rw [ite_eq_right (by simp [op])] at paid
    simp [hθ] at paid
  · intro h
    obtain ⟨into, fresh⟩ := mem_sdiff.1 h
    obtain ⟨-, out, r, hr, read⟩ := mem_filter.1 into
    refine ⟨⟨r, (mem_unit P r u).2 hr, (mem_sources_describe _ r g).2 read⟩, ?_⟩
    split
    · rename_i op
      exact fun same => out ((mem_unit P g u).1 ⟨op, same⟩)
    · simp [fresh]

theorem charged_last {n : ℕ} (P : Partition d.D n) :
    (describe d.D).chargedSources (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf P) (Fin.last n) = [] := by
  refine List.eq_nil_iff_forall_not_mem.2 fun g hg => ?_
  obtain ⟨⟨r, inside, -⟩, -⟩ := (CircuitDescription.mem_chargedSources ..).1 hg
  exact List.not_mem_nil (blockGates_last P ▸ (CircuitDescription.mem_blockGates ..).2 inside)

/-- **A bounded partition satisfies Core's policy**: at most `c` gates and `k` unregistered reads a unit. -/
theorem policy_of_partition (d : RegisteredCircuit) {n c k : ℕ} (P : Partition d.D n)
    (h : ∀ u, (P.gates u).card ≤ c ∧ (d.unregistered (P.gates u)).card ≤ k) :
    (describe d.D).policy (fun b : Fin d.D.N => decide (b ∈ d.θ)) (blockOf P) c k = true := by
  refine (CircuitDescription.policy_iff ..).2 fun j => ?_
  induction j using Fin.lastCases with
  | last => rw [blockGates_last, charged_last]; exact ⟨Nat.zero_le _, Nat.zero_le _⟩
  | cast u => exact ⟨(blockGates_length P u).trans_le (h u).1, ((List.toFinset_card_of_nodup (α := Fin d.D.N)
      (CircuitDescription.chargedSources_nodup ..)).symm.trans (congrArg card (charged_unit P u))).trans_le (h u).2⟩

/-- A complying division, read bit by bit, satisfies the relation. -/
theorem holds_of_complies (pos : 0 < l.den) (wide : ∀ g, d.D.w g ≤ l.width) (h : Complies l d) :
    (statement l d).Holds (division l d) := by
  refine (Statement.holds_iff _ _).2 (policy_of_partition d.expand d.𝓘.expand fun u => ?_)
  obtain ⟨size, fresh⟩ := (Verity.SecurityProofs.ExpandSize d d.n d.𝓘).2 u
  refine ⟨size.le.trans ((Circuit.width_le _ _ _ wide).trans (Nat.mul_le_mul_right _ (h u).1)),
    fresh.trans ((Nat.le_div_iff_mul_le pos).2 ((h u).2.trans (Nat.mul_le_mul_left _ (h u).1)))⟩

/-- What the deployed theorems give an accepted case: the declared division meets the limits. -/
theorem complies_of_accepts (ok : accepts p c e = true) (fixed : l.FixedIn p) (decl : Declares p e d) :
    Complies l d := by
  obtain ⟨out, -, hd, yes⟩ := verdict ok
  obtain ⟨P, j, i, hx, hi, hP, hL, hN, hD⟩ := decl
  exact (complies_iff hx hi fixed).2.1
    (((SecurityProofs.DescReports _ _ hd).2 j hx i P d hi hP hL hN hD).2.2.1.1 yes)

/-- **Soundness, error 0.** Where the deployed check accepts at limits the auditor fixed, every registered circuit the
case declares, with gates of at most `width` bits, satisfies Core's relation at the declared division. -/
theorem sound (ok : accepts p c e = true) (fixed : l.FixedIn p) (decl : Declares p e d)
    (wide : ∀ g, d.D.w g ≤ l.width) : (statement l d).Holds (division l d) := by
  have ⟨_, _, _, hx, hi, _⟩ := decl
  exact holds_of_complies (complies_iff (d := d) hx hi fixed).1 wide (complies_of_accepts ok fixed decl)

/-- **What Core consumes**: the hypothesis `ok` of `Security.policy`. Of that theorem's hypotheses only `pinned`
remains, that a registered bit holds setup's value; `registered_of_opened` gives it from openings. -/
theorem policy_true (ok : accepts p c e = true) (fixed : l.FixedIn p) (decl : Declares p e d)
    (wide : ∀ g, d.D.w g ≤ l.width) :
    (statement l d).D.policy (statement l d).registered (division l d).2
      (statement l d).ops (statement l d).fresh = true :=
  (Statement.holds_iff _ _).1 (sound ok fixed decl wide)

/-! ## θ is what the deployment's first record registers -/

/-- Record `r` registers a value under root `R`. -/
def Registers (r : Json) (V R : String) : Prop :=
  ∃ x, lastWith r "registered" "value" V = some x ∧ strAt x "root" = some R

/-- Root `R` holds gate `g`: `run` registers under it the parameter whose input node holds `g`. -/
def RootOf (P : Flock.Program.Prog) (run : Json) (ps : Array (String × Flock.Program.Ty)) (g : ℕ) (R : String) : Prop :=
  ∃ k q own, g ∈ nodeGates P k ∧ ownersOf P ps = some own ∧ own[k]? = some (some q) ∧ Registers run ps[q]!.1 R

/-- **Every registered gate lies under a root the deployment's first record registers**, and the run's own record
registers it under the same root. -/
theorem roots (ok : accepts p c e = true) (decl : Declares p e d) :
    ∃ P run ps, digest run = .ok c.hex ∧
      ∀ g ∈ d.θ, ∃ R, RootOf P run ps g R ∧ ∃ V, Registers (p.log.push c.record)[0]! V R := by
  obtain ⟨out, h, -, -⟩ := verdict ok
  obtain ⟨i₀, P, log, run, ps, hi₀, hP, ⟨hlog, -, ⟨-, -, -, r, hr, hrun⟩, -⟩, -, prov⟩ :=
    SecurityProofs.ThetaProvenance _ _ _ h
  obtain ⟨-, j, i, ⟨i₁, P₁, hi₁, hP₁, θ, o, hj, hθ, -⟩, hi, -, -, hN, -⟩ := decl
  obtain rfl := SecurityProofs.parses_unique ((SecurityProofs.parse_ok _ _).1 hi₀) hi₁
  obtain rfl := SecurityProofs.parses_unique hi hj
  obtain rfl : P = P₁ := Except.ok.inj (hP.symm.trans hP₁)
  obtain rfl : p.log.push c.record = log := Json.arr.inj hlog
  obtain rfl : c.hex = r := Option.some.inj hrun
  refine ⟨P, run, ps, hr, fun g hg => ?_⟩
  obtain ⟨t, ht, hg⟩ := (hN g).1 hg
  have eq : θ.toList.map natOf? = (SecurityProofs.DescAgree.thetaGates P i₀.theta).map some := hθ
  have mem : some g.val ∈ (SecurityProofs.DescAgree.thetaGates P i₀.theta).map some := by
    rw [← eq, ← hg]
    exact List.mem_map_of_mem (Array.mem_toList_iff.2 ht)
  obtain ⟨t, ht, k, hk, hgk⟩ := (SecurityProofs.DescAgree.mem_thetaGates P _ _).1 (by simpa using mem)
  obtain ⟨-, D, V, R, -, -, -, -, -, -, -, -, first, k', q, own, hk', howns, hq, mine⟩ := prov t ht
  obtain rfl : k = k' := Option.some.inj (hk.symm.trans hk')
  exact ⟨R, ⟨k, q, own, hgk, howns, hq, mine⟩, V, first⟩

/-- Where each registered bit is committed: its root, its leaf there and its place in the leaf's value. -/
structure Places (s : Statement) where
  root : s.D.Gate → String
  leaf : s.D.Gate → ℕ
  bit : s.D.Gate → ℕ

/-- The registered entry a gate reads, by place. -/
def Places.ref {s : Statement} (at_ : Places s) (b : s.D.Gate) : Option (String × ℕ × ℕ) :=
  if s.registered b then some (at_.root b, at_.leaf b, at_.bit b) else none

variable {α : Type} (S : Hash.StringCommitment α) (H : Hash.Msg → Hash.Digest)

/-- **What a run's openings must show.** At each registered bit's root and leaf, setup's value `theta` and the run's
own value both open the root, the run's bit is read off its own value, and the two openings hashed no collision. -/
def Opened {s : Statement} (at_ : Places s) (com : String → S.Com) (theta : String → ℕ → α) (read : α → ℕ → Bool)
    (values : s.D.Trace) : Prop :=
  ∀ b, s.registered b = true → ∃ v π π₀,
    let R := com (at_.root b); let q := at_.leaf b; let v₀ := theta (at_.root b) q
    S.Opens H R q v₀ π₀ ∧ S.Opens H R q v π ∧ values b = read v (at_.bit b) ∧
      ¬ Hash.CollisionIn H (S.hashed H R q v₀ π₀ ++ S.hashed H R q v π)

/-- **Core's `Registered`, the hypothesis `pinned` of `Security.policy`**, from openings of a commitment that binds. The
deployed commitment binds: `Hash.SecurityProofs.rowTree_binds` gives that two openings of a root at one leaf hold one
row, or two messages they hashed are a collision (`Hash.CollisionIn`), the alternative `Opened` rules out. That the
run's bits are read off its openings is the proof layer's. -/
theorem registered_of_opened {S H} {s : Statement} {at_ : Places s} {com : String → S.Com} {theta : String → ℕ → α}
    {read : α → ℕ → Bool} {values : s.D.Trace} (binds : S.Binds H) (h : Opened S H at_ com theta read values) :
    Security.Registered (fun i : String × ℕ × ℕ => read (theta i.1 i.2.1) i.2.2) at_.ref values := by
  intro b i hb
  unfold Places.ref at hb
  split at hb
  · obtain ⟨v, π, π₀, h₀, h₁, hv, clean⟩ := h b (by assumption)
    obtain rfl := Option.some.inj hb
    exact hv.trans (congrArg (read · (at_.bit b)) ((binds _ _ _ _ _ _ h₀ h₁).resolve_right clean).symm)
  · cases hb

/-- **Core's `Security.policy` at the deployed check.** Every inference block of the declared division has at most
`gamma * width` operations, and each source it reads is its own, one of at most `num * gamma / den` charged ones, or a
primary input that holds setup's registered value. -/
theorem core (ok : accepts p c e = true) (fixed : l.FixedIn p) (decl : Declares p e d)
    (wide : ∀ g, d.D.w g ≤ l.width) {S : Hash.StringCommitment α} {H : Hash.Msg → Hash.Digest}
    {at_ : Places (statement l d)} {com : String → S.Com} {theta : String → ℕ → α} {read : α → ℕ → Bool}
    {values : (statement l d).D.Trace} (binds : S.Binds H) (opened : Opened S H at_ com theta read values)
    (j : Fin (d.n + 1)) :
    ((statement l d).D.blockGates (division l d).2 j).length ≤ l.gamma * l.width ∧
    ∃ charged : List (statement l d).D.Gate, charged.Nodup ∧ charged.length ≤ l.num * l.gamma / l.den ∧
      ∀ h ∈ (statement l d).D.blockGates (division l d).2 j, ∀ g ∈ (statement l d).D.sources h,
        g ∈ (statement l d).D.blockGates (division l d).2 j ∨ g ∈ charged ∨
        ((statement l d).D.computed g = false ∧
          ∃ i, at_.ref g = some i ∧ values g = read (theta i.1 i.2.1) i.2.2) := by
  refine Security.policy (division l d).2 (registered_of_opened binds opened) ?_ j
  have same : (fun g => (at_.ref g).isSome) = (statement l d).registered := by
    funext g
    unfold Places.ref
    split <;> simp_all
  rw [same]
  exact policy_true ok fixed decl wide

/-- **Accept says nothing at limits read off the division**: at `gamma` its gates and `num / den` its circuit's width,
every division of every circuit complies. So `Limits` must be fixed before the run. -/
theorem vacuous (d : RegisteredCircuit) : Complies ⟨d.D.N, d.D.width univ, 1, 0⟩ d := by
  intro u
  refine ⟨(card_le_univ _).trans_eq (Fintype.card_fin _), ?_⟩
  rcases (d.𝓘.gates u).eq_empty_or_nonempty with h | h
  · simp [h, InferenceOnly.freshInput, Circuit.into, Circuit.width]
  · rw [Nat.mul_one]
    exact (sum_le_sum_of_subset (subset_univ _)).trans (Nat.le_mul_of_pos_right _ h.card_pos)

end Verity.Constructions.Policy
