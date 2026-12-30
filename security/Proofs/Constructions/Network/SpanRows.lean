module

public import Proofs.Constructions.Network.RowsComplete
public import Proofs.Constructions.Printed
public import Proofs.Flock.Claims.CanonLine
public import Proofs.Flock.Claims.Complete.Json.CanonSize
public import Proofs.Properties.Hash.Identity

/-!
# The rows of a span's phases form

`rows_form`: the row domains and heads of the two phases `span_witness` and `count_is_capacity` (`SpanSound.lean`) run
over. The kernel does not evaluate the sort in a row domain's canonical JSON, so it goes by `canon`'s totality and size instead.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Network

open Lean (Json)
open _root_.Properties.Challenger.CanonLine FlockComplete.JsonRT
open Runs (sched dig)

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
theorem digest_of {tag : String} {j : Json} (ht : 0 < tag.toUTF8.size ∧ tag.toUTF8.size < 2 ^ 32) (printed : Printed j)
    (small : FlockComplete.jsz j < 2 ^ 32) : ∃ d, Identity.identityDigestSha512 tag j = .ok d := by
  obtain ⟨s, hs⟩ := printed.text
  obtain ⟨t, h, e⟩ := canon_utf8 printed.1 hs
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

theorem domain_forms {w : ℕ} (hw : w < 2) :
    ∃ dom, NetworkVerifier.Period.rowsDomain sched dig ⟨Array.replicate 32 0⟩ "warden" .egress w = .ok dom ∧ dom.size = 64 := by
  obtain ⟨b, h⟩ := digest_of (tag := NetworkVerifier.Period.domainTag) (j := Json.mkObj [
      ("parameters", .str (Flock.hexOf dig)), ("session", .str (Flock.hexOf ⟨Array.replicate 32 0⟩)), ("link", .str "warden"),
      ("direction", .str NetworkVerifier.Direction.egress.value), ("window", Lean.toJson w), ("cell_bytes", Lean.toJson sched.cellBytes),
      ("slots", Lean.toJson sched.allocation), ("rows", Lean.toJson sched.window), ("row_schema", .str NetworkVerifier.Period.rowSchema)])
    (by decide +kernel)
    (by printed [printed_str _, printed_str _, printed_str _, printed_str _, printed_nat _, printed_nat _, printed_nat _, printed_nat _,
      printed_str _])
    (by interval_cases w <;> decide +kernel)
  exact ⟨_, by unfold NetworkVerifier.Period.rowsDomain; rw [h]; rfl, _root_.Properties.Certifier.Bytes.hash_size _⟩

theorem ok_of {x : NetworkVerifier.E ByteArray} (h : (x.toOption.any fun y => decide (y.size ≤ 64)) = true) :
    ∃ y, x = .ok y ∧ y.size ≤ 64 := by
  cases x with
  | ok y => exact ⟨y, rfl, by simpa [Except.toOption] using h⟩
  | error _ => simp [Except.toOption] at h

theorem head_forms {w : ℕ} (hw : w < 2) {dom : ByteArray} (size : dom.size = 64) : ∃ dg,
    NetworkVerifier.Period.headDigest "warden" .egress w dig sched dig dom dig = .ok dg := by
  obtain ⟨_, h₁, s₁⟩ := ok_of (x := NetworkVerifier.text "warden" "link") (by decide +kernel)
  obtain ⟨_, h₂, s₂⟩ := ok_of (x := NetworkVerifier.uBE 1 NetworkVerifier.Direction.egress.code "direction") (by decide +kernel)
  obtain ⟨_, h₃⟩ := Network.uBE_window (w := w) (by omega)
  have s₃ := _root_.Properties.Certifier.Bytes.uBE_size h₃
  obtain ⟨_, h₄, s₄⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.cellBytes "B") (by decide +kernel)
  obtain ⟨_, h₅, s₅⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.allocation "S") (by decide +kernel)
  obtain ⟨_, h₆, s₆⟩ := ok_of (x := NetworkVerifier.uBE 4 sched.window "T") (by decide +kernel)
  have d : dig.size = 64 := by decide +kernel
  unfold NetworkVerifier.Period.headDigest
  rw [ite_eq_left (by simp [d]), h₁, h₂, h₃, h₄, h₅, h₆]
  exact (_root_.Properties.Identity.taggedSha512_of (by decide +kernel) (by decide +kernel)
    (by simp only [ByteArray.size_append]; omega)).elim fun _ h => ⟨_, h.2⟩

/-- **The rows' domains and heads form**, in both phases of `span_witness`'s schedule. -/
theorem rows_form : ∀ w < 2, ∃ dom dg,
    NetworkVerifier.Period.rowsDomain sched dig ⟨Array.replicate 32 0⟩ "warden" .egress w = .ok dom ∧
      NetworkVerifier.Period.headDigest "warden" .egress w dig sched dig dom dig = .ok dg := by
  intro w hw
  obtain ⟨dom, hd, size⟩ := domain_forms hw
  obtain ⟨dg, h⟩ := head_forms hw size
  exact ⟨dom, dg, hd, h⟩

end Verity.Constructions.Network
