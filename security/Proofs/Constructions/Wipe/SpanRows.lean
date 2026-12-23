import Proofs.Constructions.Network.SpanSound
import Proofs.Constructions.Wipe.Codec
import Proofs.Flock.Claims.CanonLine
import Proofs.Flock.Claims.Complete.Json.CanonSize
import Proofs.Properties.Hash.Identity

/-!
# The rows of a span's phases form

`rows_form` proves what `Network.span_witness` and `Network.count_is_capacity` take as given of their two phases. The kernel does not
evaluate the sort in a row domain's canonical JSON, so it goes by `canon`'s totality and size instead.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open MemoryAttester.Properties
open _root_.Properties.Challenger.CanonLine FlockComplete.JsonRT
open Verity.Constructions.Network.Runs (sched dig)

theorem esc_len (c : Char) : (_root_.Properties.Pouw.LiveSalt.Canon.esc c).length ≤ 12 := by
  unfold _root_.Properties.Pouw.LiveSalt.Canon.esc
  split
  case h_6 =>
    split_ifs with h₁ h₂ h₃
    · simp
    · simp
    · have := (_root_.Properties.Pouw.LiveSalt.Canon.hex4_ok c.toNat h₃).1
      simp only [List.length_cons]; omega
    · simp
  all_goals simp

theorem utf8_len (l : List Char) : (utf8 l).length ≤ 12 * l.length := by
  induction l using utf8.induct with
  | case1 => simp
  | case2 r d r' h ih =>
    rw [utf8_unesc h, List.length_append, List.length_cons]
    have := unesc2_lt h
    have := esc_len d
    omega
  | case3 r h ih =>
    rw [utf8]; simp only [↓reduceIte]
    split
    · rename_i h'; rw [h] at h'; cases h'
    · simp only [List.length_cons]; omega
  | case4 c r h ih => rw [utf8_cons h]; simp only [List.length_cons]; omega

/-- An identity manifest of sorted, printable fields, of a bounded size, has a digest. -/
theorem digest_of {tag : String} {j : Json} (ht : 0 < tag.toUTF8.size ∧ tag.toUTF8.size < 2 ^ 32) (good : Good j)
    (sorted : Spot.sortedKeys j = true) (small : FlockComplete.jsz j < 2 ^ 32) : ∃ d, Identity.identityDigestSha512 tag j = .ok d := by
  obtain ⟨s, hs⟩ := canon_ok_some j good
  obtain ⟨t, h, e⟩ := canon_utf8 sorted hs
  have size : t.toUTF8.size < 2 ^ 64 := by
    have h₁ := canon_size_le j hs
    have h₂ : s.toList.length ≤ s.utf8ByteSize := length_le_size s
    have h₃ := utf8_len s.toList
    have h₄ : t.toUTF8.size ≤ 4 * t.toList.length := by
      have q : ∀ l : List Char, (String.ofList l).utf8ByteSize ≤ 4 * l.length := by
        intro l
        induction l with
        | nil => simp
        | cons c l ih =>
          have := Char.utf8Size_le_four c
          rw [show c :: l = [c] ++ l from rfl, String.ofList_append, String.utf8ByteSize_append, List.length_append]
          have : (String.ofList [c]).utf8ByteSize = c.utf8Size := by simp
          simp only [List.length_singleton]; omega
      simpa using q t.toList
    rw [e] at h₃
    omega
  obtain ⟨_, -, h'⟩ := _root_.Properties.Identity.taggedSha512_of ht.1 ht.2 size
  exact ⟨_, by unfold Identity.identityDigestSha512; rw [h]; exact h'⟩


/-- An object of strings and numbers, its keys in order, is sorted. -/
theorem sorted_flat {m : Std.TreeMap.Raw String Json} (keys : Spot.increasing (m.toArray.toList.map (·.1)) = true)
    (flat : ∀ p ∈ m.toArray, p.2 matches .str _ | .num _) : Spot.sortedKeys (.obj m) = true := by
  rw [Spot.sortedKeys, keys, Bool.true_and, Array.all_eq_true]
  intro i hi
  have := flat _ (m.toArray.attach[i]'hi).2
  revert this
  cases (m.toArray.attach[i]'hi).1.2 <;> simp [Spot.sortedKeys]

theorem domain_of {s : NetworkVerifier.Period.Schedule} {sd session b : ByteArray} {l : String} {d : NetworkVerifier.Direction} {w : ℕ}
    (h : Identity.identityDigestSha512 NetworkVerifier.Period.domainTag (Json.mkObj [
      ("parameters", .str (Flock.hexOf sd)), ("session", .str (Flock.hexOf session)), ("link", .str l),
      ("direction", .str d.value), ("window", Lean.toJson w), ("cell_bytes", Lean.toJson s.cellBytes),
      ("slots", Lean.toJson s.allocation), ("rows", Lean.toJson s.window), ("row_schema", .str NetworkVerifier.Period.rowSchema)]) =
        .ok b) :
    ∃ dom, NetworkVerifier.Period.rowsDomain s sd session l d w = .ok dom ∧ dom.size = 64 :=
  ⟨_, by unfold NetworkVerifier.Period.rowsDomain; rw [h]; rfl, _root_.Properties.Certifier.Bytes.hash_size _⟩

theorem binding_forms {w : ℕ} (hw : w < 2) : ∃ b, Identity.identityDigestSha512 NetworkVerifier.Period.domainTag (Json.mkObj [
    ("parameters", .str (Flock.hexOf dig)), ("session", .str (Flock.hexOf ⟨Array.replicate 32 0⟩)), ("link", .str "warden"),
    ("direction", .str NetworkVerifier.Direction.egress.value), ("window", Lean.toJson w), ("cell_bytes", Lean.toJson sched.cellBytes),
    ("slots", Lean.toJson sched.allocation), ("rows", Lean.toJson sched.window), ("row_schema", .str NetworkVerifier.Period.rowSchema)]) =
      .ok b := by
  refine digest_of (by decide +kernel) (good_mkObj (by distinct) (by
      simp only [List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
      exact ⟨.str _, .str _, .str _, .str _, .num _, .num _, .num _, .num _, .str _⟩))
    (by interval_cases w <;> exact sorted_flat (by decide +kernel) (by decide +kernel))
    (by interval_cases w <;> decide +kernel)

theorem cells_hash {x : ByteArray} (small : x.size < 2 ^ 64) :
    ∃ dg, Identity.taggedSha512 NetworkVerifier.Period.cellsTag x = .ok dg :=
  let ⟨_, _, h⟩ := _root_.Properties.Identity.taggedSha512_of (tag := NetworkVerifier.Period.cellsTag) (by decide +kernel)
    (by decide +kernel) small
  ⟨_, h⟩

theorem head_of {l : String} {d : NetworkVerifier.Direction} {w : ℕ} {sd wiring dom root a₁ a₂ a₃ a₄ a₅ a₆ : ByteArray}
    {s : NetworkVerifier.Period.Schedule} (hs : sd.size = 64) (hw : wiring.size = 64) (hd : dom.size = 64) (hr : root.size = 64)
    (h₁ : NetworkVerifier.text l "link" = .ok a₁) (h₂ : NetworkVerifier.uBE 1 d.code "direction" = .ok a₂)
    (h₃ : NetworkVerifier.uBE 8 w "window" = .ok a₃) (h₄ : NetworkVerifier.uBE 4 s.cellBytes "B" = .ok a₄)
    (h₅ : NetworkVerifier.uBE 4 s.allocation "S" = .ok a₅) (h₆ : NetworkVerifier.uBE 4 s.window "T" = .ok a₆)
    (short : a₁.size ≤ 64) : ∃ dg, NetworkVerifier.Period.headDigest l d w sd s wiring dom root = .ok dg := by
  have s₂ := Properties.Certifier.Bytes.uBE_size h₂
  have s₃ := Properties.Certifier.Bytes.uBE_size h₃
  have s₄ := Properties.Certifier.Bytes.uBE_size h₄
  have s₅ := Properties.Certifier.Bytes.uBE_size h₅
  have s₆ := Properties.Certifier.Bytes.uBE_size h₆
  obtain ⟨dg, h⟩ := cells_hash (x := a₁ ++ a₂ ++ a₃ ++ sd ++ a₄ ++ a₅ ++ a₆ ++ wiring ++ dom ++ root)
    (by simp only [ByteArray.size_append]; omega)
  exact ⟨dg, by
    unfold NetworkVerifier.Period.headDigest
    rw [ite_eq_left (by simp [hw, hr]), h₁, h₂, h₃, h₄, h₅, h₆]
    exact h⟩

theorem ok_of {x : NetworkVerifier.E ByteArray} (h : (x.toOption.any fun y => decide (y.size ≤ 64)) = true) :
    ∃ y, x = .ok y ∧ y.size ≤ 64 := by
  cases x with
  | ok y => exact ⟨y, rfl, by simpa [Except.toOption] using h⟩
  | error _ => simp [Except.toOption] at h

theorem head_forms {w : ℕ} (hw : w < 2) {dom : ByteArray} (size : dom.size = 64) : ∃ dg,
    NetworkVerifier.Period.headDigest "warden" .egress w dig sched dig dom dig = .ok dg := by
  obtain ⟨_, h₁, short⟩ := ok_of (x := NetworkVerifier.text "warden" "link") (by decide +kernel)
  obtain ⟨_, h₂, -⟩ := ok_of (x := NetworkVerifier.uBE 1 NetworkVerifier.Direction.egress.code "direction") (by decide +kernel)
  obtain ⟨_, h₃⟩ := Network.uBE_window (w := w) (by omega)
  obtain ⟨_, h₄, -⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.cellBytes "B") (by decide +kernel)
  obtain ⟨_, h₅, -⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.allocation "S") (by decide +kernel)
  obtain ⟨_, h₆, -⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.window "T") (by decide +kernel)
  have d : dig.size = 64 := by decide +kernel
  exact head_of d d size d h₁ h₂ h₃ h₄ h₅ h₆ short

/-- **The rows' domains and heads form**, in both phases of `span_witness`'s schedule. -/
theorem rows_form : ∀ w < 2, ∃ dom dg,
    NetworkVerifier.Period.rowsDomain sched dig ⟨Array.replicate 32 0⟩ "warden" .egress w = .ok dom ∧
      NetworkVerifier.Period.headDigest "warden" .egress w dig sched dig dom dig = .ok dg := by
  intro w hw
  obtain ⟨b, hb⟩ := binding_forms hw
  obtain ⟨dom, hd, size⟩ := domain_of hb
  obtain ⟨dg, h⟩ := head_forms hw size
  exact ⟨dom, dg, hd, h⟩

end Verity.Constructions.Wipe
