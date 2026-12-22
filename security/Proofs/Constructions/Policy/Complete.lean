import Proofs.Constructions.Policy.Sound
import Proofs.Core.QSort
import Proofs.Flock.Soundness.Discharge.Hidden.CanonOk
import Proofs.Properties.InferenceOnly.DecodeEmpty

/-!
# A complying program is accepted

`complete`: where the run's record names the Program and the check of record gives the case a verdict (both decidable),
a declared circuit whose division meets the limits is accepted. The verdict premise is what the deployed check asks of
a case's form: it refuses some that the gate-by-gate reference takes (`InferenceOnlyVerifier.Desc`, "Refusals").

`satisfiable` exhibits an accepted case at which every premise of `sound` holds, with every step run by the kernel or
proved. Its Program has no gate: it is the one the tree decodes in the kernel (`decode_empty`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open InferenceOnlyVerifier.Protocol (Params Commitment Evidence instanceOf trustedOf names)
open InferenceOnlyVerifier.Properties

variable {p : Params} {c : Commitment} {e : Evidence} {l : Limits} {d : RegisteredCircuit}

/-- **The case is in the form the deployed check reads**: the record names the Program, and the check gives a verdict,
for or against. Decidable. -/
def Formed (p : Params) (c : Commitment) (e : Evidence) : Prop :=
  names p c = true ∧ (InferenceOnlyVerifier.Theta.evaluate (instanceOf p e) (trustedOf p c)).toBool = true

instance : Decidable (Formed p c e) := inferInstanceAs (Decidable (_ ∧ _))

/-- **Completeness**: a formed case whose declared division meets the auditor's limits is accepted. -/
theorem complete (formed : Formed p c e) (fixed : l.FixedIn p) (decl : Declares p e d) (h : Complies l d) :
    accepts p c e = true := by
  obtain ⟨named, verdict⟩ := formed
  obtain ⟨P, j, i, hx, hi, hP, hL, hN, hD⟩ := decl
  cases ev : InferenceOnlyVerifier.Theta.evaluate (instanceOf p e) (trustedOf p c) with
  | error => simp [ev, Except.toBool] at verdict
  | ok out =>
    have reported := (SecurityProofs.DescReports _ _ (SecurityProofs.ThetaSteps.evaluate_ok _ _ _ ev).1).2
      j hx i P d hi hP hL hN hD
    have yes := reported.2.2.1.2 ((complies_iff hx hi fixed).2.2 h)
    simp [accepts, InferenceOnlyVerifier.Protocol.check, named, ev, yes]

/-- **The check decides the limits**: on a formed case it accepts exactly when the declared division meets them. -/
theorem accepts_iff (formed : Formed p c e) (fixed : l.FixedIn p) (decl : Declares p e d) :
    accepts p c e = true ↔ Complies l d :=
  ⟨fun ok => complies_of_accepts ok fixed decl, complete formed fixed decl⟩

/-! ## The premises hold together -/

section Satisfiable

open Lean (Json toJson)
open InferenceOnlyVerifier (parse)
open InferenceOnlyVerifier.Theta (digest getD keys? prevIs provenanceOf TRUSTED_KEYS)
open Flock.Program (Prog decode)

namespace Witness
variable (text x h : String)
/-- Limits of no gate and no fresh bit, and an empty log. -/
def params : Params := ⟨.arr #[toJson 0, toJson 1], toJson 0, #[], .arr #[], text⟩
def evidence : Evidence := ⟨.arr #[], .arr #[], .arr #[]⟩
/-- The run's own record, the log's first, naming the Program `x`. -/
def record : Json := Json.mkObj [("previous", .null), ("program", .str x)]
def commitment : Commitment := ⟨record x, h, .empty⟩
variable {text x h}
theorem parsed : parse (instanceOf (params text) evidence) = .ok ⟨text, #[], #[], 0, 0, 1⟩ := by rfl

theorem digest_ok (x : String) : ∃ h, digest (record x) = .ok h := by
  have ok := FlockSoundness.Discharge.Hidden.canon_mkObj (l := [("previous", .null), ("program", .str x)]) (by
    simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
    exact ⟨by rw [Flock.canon]; rfl, FlockSoundness.Discharge.Hidden.canon_str _⟩)
  unfold digest record
  cases h : Flock.canon (Json.mkObj [("previous", .null), ("program", .str x)]) with
  | error => rw [h] at ok; cases ok
  | ok t => exact ⟨_, rfl⟩

theorem trusted (hd : digest (record x) = .ok h) :
    InferenceOnlyVerifier.Theta.trustedOf (trustedOf (params text) (commitment x h)) = .ok ⟨#[record x], #[h], 0, #[]⟩ := by
  have l : getD (trustedOf (params text) (commitment x h)) "log" = .arr #[record x] := rfl
  have r : getD (trustedOf (params text) (commitment x h)) "run" = .str h := rfl
  have q : getD (trustedOf (params text) (commitment x h)) "params" = .arr #[] := rfl
  have k : keys? (trustedOf (params text) (commitment x h)) = some TRUSTED_KEYS := by
    obtain ⟨kv, hkv, keys⟩ : ∃ kv, trustedOf (params text) (commitment x h) = .obj kv ∧
        kv.toArray.map (·.1) = TRUSTED_KEYS :=
      ⟨_, rfl, Array.toList_inj.1 (by rw [Array.toList_map, Std.TreeMap.Raw.toList_toArray]; rfl)⟩
    rw [hkv, keys?, keys, QSort.qsort_sorted TRUSTED_KEYS (· < ·) (by decide)]
  unfold InferenceOnlyVerifier.Theta.trustedOf
  rw [l, r, q, k]
  obtain ⟨kv, hkv⟩ : ∃ kv, record x = .obj kv := ⟨_, rfl⟩
  have pv : prevIs (getD (record x) "previous") none = true := rfl
  rw [hkv] at pv hd ⊢
  simp [hd, pv, bind, Except.bind, pure, Except.pure]

theorem provenance_ok {P : Prog} (hP : decode text.toUTF8 = .ok P)
    (hd : digest (record (Flock.hexOf P.sha512)) = .ok h) :
    InferenceOnlyVerifier.Theta.provenance (instanceOf (params text) evidence)
      (trustedOf (params text) (commitment (Flock.hexOf P.sha512) h))
      (fun _ k => k) = .ok () := by
  have q : provenanceOf (instanceOf (params text) evidence) 0 = .ok #[] := by
    unfold provenanceOf
    rw [show getD (instanceOf (params text) evidence) "provenance" = .arr #[] from rfl]
    simp [pure, Except.pure]
  have n : ∀ x, InferenceOnlyVerifier.Theta.strAt (record x) "program" = some x := fun _ => rfl
  have hP : decode text.toByteArray = .ok P := hP
  unfold InferenceOnlyVerifier.Theta.provenance
  simp [parsed, hP, q, n, trusted hd, bind, Except.bind, pure, Except.pure]

/-- The verdict's `complies`. -/
def complied (r : Except String Json) : Bool :=
  match r with
  | .ok out => match out.getObjVal? "complies" with
    | .ok (.bool b) => b
    | _ => false
  | .error _ => false

theorem accepts_of {P : Prog} (hP : decode text.toUTF8 = .ok P)
    (hd : digest (record (Flock.hexOf P.sha512)) = .ok h)
    (yes : complied (InferenceOnlyVerifier.Desc.evaluate (instanceOf (params text) evidence)) = true) :
    accepts (params text) (commitment (Flock.hexOf P.sha512) h) evidence = true := by
  unfold complied at yes
  split at yes
  swap
  · cases yes
  rename_i out ho
  split at yes
  swap
  · cases yes
  rename_i b hc
  rw [yes] at hc
  have n : names (params text) (commitment (Flock.hexOf P.sha512) h) = true := by
    unfold names
    rw [show decode (params text).program.toUTF8 = _ from hP]
    exact beq_iff_eq.2 rfl
  simp [accepts, InferenceOnlyVerifier.Protocol.check, n, InferenceOnlyVerifier.Theta.evaluate, ho,
    provenance_ok hP hd, hc, bind, Except.bind, pure, Except.pure]

open Flock.Program.Closed in
theorem complying :
    complied (InferenceOnlyVerifier.Desc.evaluate (instanceOf (params programEmpty) evidence)) = true := by
  unfold InferenceOnlyVerifier.Desc.evaluate
  rw [parsed]
  simp only [bind, Except.bind, (SecurityProofs.decodeProgram_ok _ _).2 decode_empty]
  decide +kernel
end Witness

open Witness Flock.Program.Closed in
/-- **The premises of `sound` hold together at an accepted case**: the Program of no gate, which the kernel decodes. -/
theorem satisfiable : ∃ p c e l d, accepts p c e = true ∧ Limits.FixedIn l p ∧ Declares p e d ∧
    ∀ g, d.D.w g ≤ l.width := by
  obtain ⟨h, hd⟩ := digest_ok (Flock.hexOf progEmpty.sha512)
  have ok : accepts (params programEmpty) (commitment (Flock.hexOf progEmpty.sha512) h) evidence = true :=
    accepts_of decode_empty hd complying
  obtain ⟨d, decl⟩ := declared ok
  exact ⟨_, _, _, ⟨0, 0, 1, d.D.width Finset.univ⟩, d, ok, ⟨rfl, _, _, rfl, rfl, rfl⟩, decl,
    fun g => Finset.single_le_sum (f := d.D.w) (fun _ _ => Nat.zero_le _) (Finset.mem_univ g)⟩

end Satisfiable

end Verity.Constructions.Policy
