module

public import Properties.Spec

/-!
# A log under a push of one entry

A log's messages, its entries without a message, and the parts inside and outside a run, under a push of one entry:
what the verifier's loop reads of a record as the verdict adds its own entries to it.
-/

@[expose] public section

open Core

namespace Properties.Spec.Loop.Log

theorem eraseIdx_push_lt {α : Type} (xs : Array α) (a : α) (i : Nat) (h : i < xs.size) :
    (xs.push a).eraseIdx i (by simp; omega) = (xs.eraseIdx i h).push a := by
  apply Array.ext'
  simp only [Array.toList_eraseIdx, Array.toList_push]
  exact List.eraseIdx_append_of_lt_length (by simpa using h) _

theorem eraseIdx_push_size {α : Type} (xs : Array α) (a : α) :
    (xs.push a).eraseIdx xs.size (by simp) = xs := by
  apply Array.ext'
  simp only [Array.toList_eraseIdx, Array.toList_push]
  have := @List.eraseIdx_length_sub_one _ (xs.toList ++ [a])
  simp at this
  simpa using this

/-- The predicate `message` and `without` find an entry by. -/
abbrev At (place : Nat) (e : Entry) : Bool := e.run.isEmpty && e.place == place

theorem message_eq (L : Log) (p : Nat) : L.message p = L.find? (At p) := rfl

theorem message_push_of {L : Log} {p : Nat} (e : Entry) (h : (L.message p).isSome) :
    Log.message (L.push e) p = L.message p := by
  simp only [message_eq, Array.find?_push] at *
  cases hf : L.find? (At p) <;> simp_all

theorem message_push_ne {L : Log} {p : Nat} (e : Entry) (h : At p e = false) :
    Log.message (L.push e) p = L.message p := by
  simp only [message_eq, Array.find?_push, h]
  cases L.find? (At p) <;> rfl

theorem message_push_none {L : Log} {p : Nat} (e : Entry) (h : L.message p = none) (he : At p e = true) :
    Log.message (L.push e) p = some e := by
  simp only [message_eq, Array.find?_push, he] at *
  simp [h]

theorem message_mem {L : Log} {p : Nat} {e : Entry} (h : L.message p = some e) :
    e ∈ L ∧ e.run = [] ∧ e.place = p := by
  rw [message_eq] at h
  have h1 := Array.mem_of_find?_eq_some h
  have h2 := Array.find?_some h
  simp [At] at h2
  exact ⟨h1, h2⟩

theorem without_eq (L : Log) (p : Nat) : L.without p =
    match L.findFinIdx? (At p) with
    | some i => L.eraseIdx i
    | none => L := rfl

theorem find_none_iff (L : Log) (p : Nat) : L.findFinIdx? (At p) = none ↔ L.message p = none := by
  rw [Array.findFinIdx?_eq_none_iff, message_eq, Array.find?_eq_none]

theorem without_push_of {L : Log} {p : Nat} (e : Entry) (h : (L.message p).isSome) :
    Log.without (L.push e) p = (L.without p).push e := by
  rw [without_eq, without_eq, Array.findFinIdx?_push]
  cases hf : L.findFinIdx? (At p) with
  | none =>
    rw [find_none_iff] at hf
    simp [hf] at h
  | some i =>
    simp only [Option.map_some, Option.some_or]
    exact eraseIdx_push_lt L e i i.isLt

theorem without_push_ne {L : Log} {p : Nat} (e : Entry) (he : At p e = false) :
    Log.without (L.push e) p = (L.without p).push e := by
  rw [without_eq, without_eq, Array.findFinIdx?_push]
  cases hf : L.findFinIdx? (At p) with
  | none => simp [he]
  | some i =>
    simp only [Option.map_some, Option.some_or]
    exact eraseIdx_push_lt L e i i.isLt

theorem without_push_none {L : Log} {p : Nat} (e : Entry) (h : L.message p = none) (he : At p e = true) :
    Log.without (L.push e) p = L := by
  rw [without_eq, Array.findFinIdx?_push]
  rw [← find_none_iff] at h
  simp only [h, Option.map_none, Option.none_or, he, ite_true]
  exact eraseIdx_push_size L e

theorem mem_without {L : Log} {p : Nat} {e : Entry} (h : e ∈ L.without p) : e ∈ L := by
  rw [without_eq] at h
  split at h
  · rw [← Array.mem_toList_iff, Array.toList_eraseIdx] at h
    exact Array.mem_toList_iff.mp (List.mem_of_mem_eraseIdx h)
  · exact h

theorem mem_outside {L : Log} {k : Nat} {e : Entry} (h : e ∈ L.outside k) : e ∈ L :=
  (Array.mem_filter.mp h).1

theorem mem_inside {L : Log} {k : Nat} {e : Entry} (h : e ∈ L.inside k) :
    ∃ e₀ ∈ L, e₀.sender = e.sender ∧ e₀.receivers = e.receivers := by
  obtain ⟨e₀, h₀, hf⟩ := Array.mem_filterMap.mp h
  refine ⟨e₀, h₀, ?_⟩
  revert hf
  cases e₀.run with
  | nil => simp
  | cons j r =>
    simp only
    split <;> intro hf <;> simp_all
    subst hf; exact ⟨rfl, rfl⟩

/-- The function `inside` maps entries by. -/
abbrev Into (k : Nat) (e : Entry) : Option Entry :=
  match e.run with
  | first :: rest => if first == k then some { e with run := rest } else none
  | [] => none

theorem inside_eq (L : Log) (k : Nat) : L.inside k = L.filterMap (Into k) := rfl

theorem inside_push_ne {L : Log} {k : Nat} (e : Entry) (h : e.run.head? ≠ some k) :
    Log.inside (L.push e) k = L.inside k := by
  rw [inside_eq, inside_eq, Array.filterMap_push (by simp)]
  have : Into k e = none := by
    unfold Into; cases hr : e.run with
    | nil => rfl
    | cons j r => simp_all
  rw [this]

theorem inside_push_self {L : Log} {k : Nat} (e : Entry) {r : List Nat} (h : e.run = k :: r) :
    Log.inside (L.push e) k = (L.inside k).push { e with run := r } := by
  rw [inside_eq, inside_eq, Array.filterMap_push (by simp)]
  have : Into k e = some { e with run := r } := by
    unfold Into; rw [h]; simp
  rw [this]

theorem outside_push_ne {L : Log} {k : Nat} (e : Entry) (h : e.run.head? ≠ some k) :
    Log.outside (L.push e) k = (L.outside k).push e := by
  unfold Log.outside; rw [Array.filter_push]; simp [h]

theorem outside_push_self {L : Log} {k : Nat} (e : Entry) (h : e.run.head? = some k) :
    Log.outside (L.push e) k = L.outside k := by
  unfold Log.outside; rw [Array.filter_push]; simp [h]

theorem inside_outside {L : Log} {j k : Nat} (h : j ≠ k) : (L.outside j).inside k = L.inside k := by
  apply Array.ext'
  simp only [inside_eq, Log.outside, Array.toList_filterMap, Array.toList_filter]
  induction L.toList with
  | nil => rfl
  | cons e l ih =>
    simp only [List.filter_cons]
    split
    · simp only [List.filterMap_cons, ih]
    · rename_i hn
      simp only [List.filterMap_cons, ih]
      have : Into k e = none := by
        unfold Into
        cases hr : e.run with
        | nil => rfl
        | cons a r => simp_all
      rw [this]

theorem filterMap_eraseIdx {α β : Type} (f : α → Option β) (l : List α) (i : Nat) (hi : i < l.length)
    (h : f l[i] = none) : (l.eraseIdx i).filterMap f = l.filterMap f := by
  induction l generalizing i with
  | nil => simp at hi
  | cons a l ih =>
    cases i with
    | zero => simp_all
    | succ i =>
      simp only [List.eraseIdx_cons_succ, List.filterMap_cons]
      rw [ih i (by simpa using hi) (by simpa using h)]

theorem inside_without (L : Log) (p k : Nat) : (L.without p).inside k = L.inside k := by
  rw [without_eq]
  split
  · rename_i i hi
    have hp := (Array.findFinIdx?_eq_some_iff.mp hi).1
    apply Array.ext'
    simp only [inside_eq, Array.toList_filterMap, Array.toList_eraseIdx]
    apply filterMap_eraseIdx
    simp only [At, Bool.and_eq_true, List.isEmpty_iff] at hp
    · have : L.toList[(i : Nat)] = L[i] := by simp
      rw [this, Into, hp.1]
  · rfl

theorem into_some {k : Nat} {e e' : Entry} (h : Into k e = some e') :
    e'.sender = e.sender ∧ e'.receivers = e.receivers := by
  unfold Into at h
  split at h
  · split at h
    · cases h; exact ⟨rfl, rfl⟩
    · cases h
  · cases h

theorem withoutOwn_inside (L : Log) (k : Nat) : L.withoutOwn.inside k = (L.inside k).withoutOwn := by
  apply Array.ext'
  simp only [inside_eq, Log.withoutOwn, Array.toList_filterMap, Array.toList_filter]
  induction L.toList with
  | nil => rfl
  | cons e l ih =>
    simp only [List.filter_cons, List.filterMap_cons]
    cases h : Into k e with
    | none => split <;> simp [h, ih]
    | some e' =>
      obtain ⟨hs, hr⟩ := into_some h
      split <;> simp_all

end Properties.Spec.Loop.Log
