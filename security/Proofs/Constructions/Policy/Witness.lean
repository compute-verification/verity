import Proofs.Constructions.Policy.Complete
import Proofs.Constructions.Policy.DecodeOne
import Proofs.Core.QSort
import Proofs.Flock.Soundness.Discharge.Hidden.CanonOk

/-!
# The premises of `sound` hold together

`satisfiable` exhibits an accepted case at which every premise of `sound` holds, with every step run by the kernel or
proved. Its Program has one gate, a constant bit, in the one block.
-/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open InferenceOnlyVerifier.Protocol (Params Commitment Evidence instanceOf trustedOf names)
open InferenceOnlyVerifier.Properties
open Lean (Json toJson)
open InferenceOnlyVerifier (parse)
open InferenceOnlyVerifier.Theta (digest getD keys? prevIs provenanceOf TRUSTED_KEYS)
open Flock.Program (Prog decode)

namespace Witness
variable (text x h : String)
/-- One gate a block, no fresh bit, and an empty log. -/
def params : Params := ⟨.arr #[toJson 0, toJson 1], toJson 1, #[], .arr #[], text⟩
/-- The gate in block 0, and none taken as registered. -/
def evidence : Evidence := ⟨.arr #[toJson 0], .arr #[], .arr #[]⟩
/-- The run's own record, the log's first, naming the Program `x`. -/
def record : Json := Json.mkObj [("previous", .null), ("program", .str x)]
def commitment : Commitment := ⟨record x, h, .empty⟩
variable {text x h}
theorem parsed : parse (instanceOf (params text) evidence) = .ok ⟨text, #[], #[toJson 0], 1, 0, 1⟩ := by rfl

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

/-- The blocks the owners name, without the hash set, which the kernel does not evaluate. -/
theorem used (own : Array (Option Nat)) :
    (InferenceOnlyVerifier.usedOf own).contains = fun u => own.toList.any (· == some u) := by
  funext u
  unfold InferenceOnlyVerifier.usedOf
  rw [← Array.foldl_toList]
  have h : ∀ (l : List (Option Nat)) (s : Std.HashSet Nat),
      (l.foldl (fun s o => match o with | some u => s.insert u | none => s) s).contains u =
        (s.contains u || l.any (· == some u)) := by
    intro l
    induction l with
    | nil => simp
    | cons o l ih =>
      intro s
      rw [List.foldl_cons, ih]
      cases o <;> simp [Std.HashSet.contains_insert, Bool.or_left_comm, Bool.or_assoc]
  exact (h _ _).trans (by simp)

/-- The check past its decode, on a topological Program: the kernel runs it without the text. -/
def decoded (text : String) : {f : Prog → Except String Json // ∀ P, decode text.toUTF8 = .ok P → P.orderViolation = none →
    InferenceOnlyVerifier.Desc.evaluate (instanceOf (params text) evidence) = f P} :=
  ⟨_, fun P hP ho => by
    unfold InferenceOnlyVerifier.Desc.evaluate
    simp only [parsed, bind, Except.bind, (SecurityProofs.decodeProgram_ok _ _).2 hP, ho, used]
    exact rfl⟩

open Flock.Program.Closed

/-- The walk's set of seen Definitions hashes, which the kernel does not evaluate. -/
theorem ordered : progOne.orderViolation = none := by
  obtain ⟨n, hn⟩ : ∃ n, Flock.Steps.FUEL = n + 3 := ⟨_, rfl⟩
  unfold Prog.orderViolation
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size]
  simp [hn, progOne, List.range'_succ, constD, rootD, bodyO]

theorem complying : complied ((decoded programOne).1 progOne) = true := by decide +kernel
end Witness

open Witness Flock.Program.Closed in
/-- **The premises of `sound` hold together at an accepted case**: a Program of one gate, a constant bit, which
the kernel decodes. -/
theorem satisfiable : ∃ p c e l d, accepts p c e = true ∧ Limits.FixedIn l p ∧ Declares p e d ∧
    (∀ g, d.D.w g ≤ l.width) ∧ d.D.N = 1 := by
  obtain ⟨h, hd⟩ := digest_ok (Flock.hexOf progOne.sha512)
  have ok : accepts (params programOne) (commitment (Flock.hexOf progOne.sha512) h) evidence = true :=
    accepts_of decode_one hd ((decoded _).2 _ decode_one ordered ▸ complying)
  obtain ⟨d, decl⟩ := declared ok
  have one : d.D.N = 1 := by
    obtain ⟨P, j, i, ⟨i', _, ⟨text, _⟩, -, _, _, ⟨same, _⟩, -⟩, ⟨here, _⟩, hP, hL, -⟩ := decl
    have e : i.program = programOne := by
      have a := here.symm.trans same
      have b := text.symm.trans (show _ = Except.ok (Json.str programOne) from rfl)
      simp only [Except.ok.injEq, Json.str.injEq] at a b
      exact a.trans b
    rw [e, decode_one] at hP
    cases hP
    exact hL.1.trans (by decide +kernel)
  exact ⟨_, _, _, ⟨1, 0, 1, d.D.width Finset.univ⟩, d, ok, ⟨rfl, _, _, rfl, rfl, rfl⟩, decl,
    fun g => Finset.single_le_sum (f := d.D.w) (fun _ _ => Nat.zero_le _) (Finset.mem_univ g), one⟩

end Verity.Constructions.Policy
