import Proofs.Constructions.Pouw.Salt

/-!
# PoUW, the salt of every retained pass

A version-2 record's declared part registers the fixed operands and their roots (`declaredRoots`, read with the
deployed `tieKey` and `pyFromHex`). In an accepted run of any number of passes, every pass's salt is `declaredSalt`,
the deployed `saltOf` of the first challenge's coins at the fold of the declared roots, or the run exhibits one of
three collisions (`AcceptedRun.salt_declared`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)
open _root_.Constructions.Common (HashCollision)

/-! ## Reading the declared operands -/

theorem go_hex_byte (s : String) : ∀ n : Fin 256, ∀ (rest : List Char) (acc : ByteArray),
    pyFromHex.go s (Nat.digitChar (n.val / 16) :: Nat.digitChar (n.val % 16) :: rest) acc =
      pyFromHex.go s rest (acc.push (UInt8.ofNat n.val)) := by
  intro n
  fin_cases n <;> intro rest acc <;> (rw [pyFromHex.go]; rfl)

theorem go_hex (s : String) : ∀ (l : List UInt8) (acc : ByteArray),
    pyFromHex.go s (l.flatMap fun x => [Nat.digitChar (x.toNat / 16), Nat.digitChar (x.toNat % 16)]) acc =
      .ok ⟨acc.data ++ l.toArray⟩
  | [], acc => by simp [pyFromHex.go]; rfl
  | x :: l, acc => by
    have h := go_hex_byte s ⟨x.toNat, x.toNat_lt⟩
    simp only at h
    rw [List.flatMap_cons, List.cons_append, List.cons_append, List.nil_append, h, go_hex s l]
    simp [ByteArray.push]

/-- The deployed `bytes.fromhex` reads back the deployed `hex`. -/
theorem pyFromHex_hex (x : ByteArray) : pyFromHex (hex x) = .ok x := by
  rw [pyFromHex, hex, String.toList_ofList, go_hex, _root_.Pouw.PearlPlus.Bridge.NoiseProofs.toList_eq]
  cases x
  simp [ByteArray.empty, ByteArray.emptyWithCapacity]
  rfl

theorem operand_parsed (a : ℕ) : (String.ofList ((s!"pearl-b/{a}").toList.drop 8)).toNat? = some a := by
  have h : (String.ofList ((s!"pearl-b/{a}").toList.drop 8)) = a.repr := by simp [operandPrefix, Nat.repr]
  rw [h, Nat.toNat?_repr]

/-- The fixed operand a tied entry's name `v` states in the declared part, and its registered root: `v` is
`pearl-b/` and the operand's number, as `tieWeights` names it, and the root is the entry's, read from hex. -/
def operandOf (declared : Json) (v : String) : Option (ℕ × ByteArray) :=
  match (String.ofList (v.toList.drop 8)).toNat? with
  | some a =>
    if v = s!"pearl-b/{a}" then
      match ((declaredTied declared).lookup v).bind (get? · "root") with
      | some (.str h) => (pyFromHex h).toOption.map fun x => (a, x)
      | _ => none
    else none
  | none => none

/-- **The fixed operands a declaration registers, with their roots**: a function of the declaration alone. -/
def declaredRoots (declared : Json) : List (ℕ × ByteArray) :=
  ((declaredTied declared).map (·.1)).dedup.filterMap (operandOf declared)

theorem operandOf_some {declared : Json} {v : String} {a : ℕ} {x : ByteArray}
    (h : operandOf declared v = some (a, x)) :
    v = s!"pearl-b/{a}" ∧ ∃ e h, (declaredTied declared).lookup v = some e ∧ get? e "root" = some (.str h) ∧
      pyFromHex h = .ok x := by
  unfold operandOf at h
  split at h
  swap
  · cases h
  rename_i b hb
  split at h
  swap
  · cases h
  rename_i hv
  split at h
  swap
  · cases h
  rename_i s hs
  obtain ⟨e, he, hr⟩ := Option.bind_eq_some_iff.1 hs
  cases hp : pyFromHex s with
  | error m => simp [hp, Except.toOption] at h
  | ok y =>
    simp only [hp, Except.toOption, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨hv, e, s, he, hr, hp⟩

theorem operandOf_registers {declared : Json} {a : ℕ} {x : ByteArray} (h : Registers declared a x) :
    operandOf declared s!"pearl-b/{a}" = some (a, x) := by
  obtain ⟨e, he, hr⟩ := h
  unfold operandOf
  rw [operand_parsed]
  simp only [ite_true, he, Option.bind_some, hr, pyFromHex_hex, Except.toOption, Option.map_some]

theorem mem_declaredRoots_of_registers {declared : Json} {a : ℕ} {x : ByteArray} (h : Registers declared a x) :
    (a, x) ∈ declaredRoots declared := by
  refine List.mem_filterMap.2 ⟨s!"pearl-b/{a}", List.mem_dedup.2 ?_, operandOf_registers h⟩
  obtain ⟨e, he, -⟩ := h
  exact List.mem_map.2 ⟨_, mem_of_lookup he, rfl⟩

theorem declaredRoots_nodup (declared : Json) : (declaredRoots declared).Nodup := by
  refine List.Nodup.filterMap (fun v v' b h h' => ?_) (List.nodup_dedup _)
  obtain ⟨a, x⟩ := b
  exact (operandOf_some (Option.mem_def.1 h)).1.trans (operandOf_some (Option.mem_def.1 h')).1.symm

/-! ## The salt of every pass -/

/-- A pass states a root for each fixed operand a call of it reads and for no other, each operand once. -/
structure OperandsStated (p : Pass) : Prop where
  read : ∀ ax ∈ p.weightRoots, ∃ u ∈ p.records, u.matmul.weight = ax.1
  committed : ∀ u ∈ p.records, (p.weightRoots.lookup u.matmul.weight).isSome
  distinct : (p.weightRoots.map (·.1)).Nodup

/-- **The salt, a function of the declaration and the first challenge**: the deployed `saltOf` of the challenge's
commitment and salt coin (`Coins.saltAt`) at the deployed fold (`weightsRoot`) of the declared operands' roots. -/
def declaredSalt (k : Coins) (declared : Json) : Except String ByteArray :=
  (PouwCommit.weightsRoot (declaredRoots declared)).bind k.saltAt

/-- Two different fixed operands' roots at which the first challenge's coins give one salt: two inputs of `saltOf`
under one commitment and one coin, with one output. -/
def SaltCollision (k : Coins) (x y : ByteArray) : Prop :=
  x ≠ y ∧ ∃ s, k.saltAt x = .ok s ∧ k.saltAt y = .ok s

/-- Two lists of fixed operands' roots that are not the same roots, with one fold: two inputs of `weightsRoot` with one
output. -/
def FoldCollision (l l' : List (ℕ × ByteArray)) : Prop :=
  ¬ l.Perm l' ∧ ∃ d, PouwCommit.weightsRoot l = .ok d ∧ PouwCommit.weightsRoot l' = .ok d

/-- **The finder of the salt's break**: of the passes' fixed operands' roots, the first two that differ and at which the
first challenge's coins give one salt (`SaltCollision`), as a collision of `saltAt`, or none. -/
def saltBreak (k : Coins) (ps : List Pass) : Option (HashCollision fun x => (k.saltAt x).toOption) :=
  (ps.map (·.weightsRoot)).findSome? fun x => (ps.map (·.weightsRoot)).findSome? fun y =>
    if h : x ≠ y ∧ (k.saltAt x).toOption = (k.saltAt y).toOption ∧ (k.saltAt x).toOption.isSome then
      some (HashCollision.mk x y h.1 h.2.1) else none

/-- **The finder of the fold's break**: of the passes' lists of fixed operands' roots, the first two that are not the
same roots and have one fold (`FoldCollision`), as a collision of `weightsRoot`, or none. -/
def foldBreak (ps : List Pass) : Option (HashCollision fun l => (PouwCommit.weightsRoot l).toOption) :=
  (ps.map (·.weightRoots)).findSome? fun x => (ps.map (·.weightRoots)).findSome? fun y =>
    if h : ¬ x.Perm y ∧ (PouwCommit.weightsRoot x).toOption = (PouwCommit.weightsRoot y).toOption ∧
        (PouwCommit.weightsRoot x).toOption.isSome then
      some (HashCollision.mk x y (fun e => h.1 (e ▸ List.Perm.refl _)) h.2.1) else none

private theorem ok_same {a b : Except String ByteArray} :
    (∃ s, a = .ok s ∧ b = .ok s) ↔ a.toOption = b.toOption ∧ a.toOption.isSome = true := by
  cases a <;> cases b <;> simp [Except.toOption, eq_comm]

private theorem find_pairs {α γ : Type} {xs : List α} {P : α → α → Prop} [∀ x y, Decidable (P x y)]
    (f : ∀ x y, P x y → γ) :
    (xs.findSome? fun x => xs.findSome? fun y => if h : P x y then some (f x y h) else none).isSome = true ↔
      ∃ x ∈ xs, ∃ y ∈ xs, P x y := by
  simp only [List.findSome?_isSome_iff]
  exact ⟨fun ⟨x, hx, y, hy, e⟩ => ⟨x, hx, y, hy, by split at e <;> simp_all⟩,
    fun ⟨x, hx, y, hy, h⟩ => ⟨x, hx, y, hy, by simp [h]⟩⟩

private theorem find_pairs_mem {α γ : Type} {xs : List α} {P : α → α → Prop} [∀ x y, Decidable (P x y)]
    {f : ∀ x y, P x y → γ} {c : γ}
    (e : (xs.findSome? fun x => xs.findSome? fun y => if h : P x y then some (f x y h) else none) = some c) :
    ∃ x ∈ xs, ∃ y ∈ xs, ∃ h : P x y, f x y h = c := by
  obtain ⟨x, hx, e⟩ := List.exists_of_findSome?_eq_some e
  obtain ⟨y, hy, e⟩ := List.exists_of_findSome?_eq_some e
  split at e
  · exact ⟨x, hx, y, hy, by assumption, Option.some.inj e⟩
  · cases e

/-- The finder `saltBreak` returns a break exactly when two passes' roots make a `SaltCollision`. -/
theorem saltBreak_isSome {k : Coins} {ps : List Pass} :
    (saltBreak k ps).isSome = true ↔ ∃ p ∈ ps, ∃ q ∈ ps, SaltCollision k p.weightsRoot q.weightsRoot := by
  unfold saltBreak
  rw [find_pairs]
  simp only [List.mem_map, SaltCollision, ok_same]
  exact ⟨fun ⟨_, ⟨p, hp, rfl⟩, _, ⟨q, hq, rfl⟩, h⟩ => ⟨p, hp, q, hq, h⟩,
    fun ⟨p, hp, q, hq, h⟩ => ⟨_, ⟨p, hp, rfl⟩, _, ⟨q, hq, rfl⟩, h⟩⟩

/-- The break `saltBreak` returns is two passes' roots that make a `SaltCollision`. -/
theorem saltBreak_mem {k : Coins} {ps : List Pass} {c : HashCollision fun x => (k.saltAt x).toOption}
    (h : saltBreak k ps = some c) :
    (∃ p ∈ ps, p.weightsRoot = c.left) ∧ (∃ q ∈ ps, q.weightsRoot = c.right) ∧ SaltCollision k c.left c.right := by
  obtain ⟨x, hx, y, hy, hc, rfl⟩ := find_pairs_mem h
  exact ⟨List.mem_map.mp hx, List.mem_map.mp hy, hc.1, ok_same.mpr hc.2⟩

/-- The finder `foldBreak` returns a break exactly when two passes' roots make a `FoldCollision`. -/
theorem foldBreak_isSome {ps : List Pass} :
    (foldBreak ps).isSome = true ↔ ∃ p ∈ ps, ∃ q ∈ ps, FoldCollision p.weightRoots q.weightRoots := by
  unfold foldBreak
  rw [find_pairs]
  simp only [List.mem_map, FoldCollision, ok_same]
  exact ⟨fun ⟨_, ⟨p, hp, rfl⟩, _, ⟨q, hq, rfl⟩, h⟩ => ⟨p, hp, q, hq, h⟩,
    fun ⟨p, hp, q, hq, h⟩ => ⟨_, ⟨p, hp, rfl⟩, _, ⟨q, hq, rfl⟩, h⟩⟩

/-- The break `foldBreak` returns is two passes' lists of roots that make a `FoldCollision`. -/
theorem foldBreak_mem {ps : List Pass} {c : HashCollision fun l => (PouwCommit.weightsRoot l).toOption}
    (h : foldBreak ps = some c) :
    (∃ p ∈ ps, p.weightRoots = c.left) ∧ (∃ q ∈ ps, q.weightRoots = c.right) ∧ FoldCollision c.left c.right := by
  obtain ⟨x, hx, y, hy, hc, rfl⟩ := find_pairs_mem h
  exact ⟨List.mem_map.mp hx, List.mem_map.mp hy, hc.1, ok_same.mpr hc.2⟩

theorem Ret.iteNeg {ε α : Type} {P : α → Prop} {c : Prop} [Decidable c] {x y : Except ε α} (hx : Ret P x)
    (hy : ¬ c → Ret P y) : Ret P (if c then x else y) := by
  split
  · exact hx
  · exact hy ‹_›

theorem adjacent_strict : ∀ m : List (ℕ × ByteArray), m.Pairwise (fun a b => a.1 ≤ b.1) →
    ((m.zip m.tail).any fun (a, b) => a.1 == b.1) = false → m.Pairwise fun a b => a.1 < b.1
  | [], _, _ => List.Pairwise.nil
  | [_], _, _ => by simp
  | a :: b :: m, hp, hz => by
    rw [List.pairwise_cons] at hp
    simp only [List.tail_cons, List.zip_cons_cons, List.any_cons, Bool.or_eq_false_iff] at hz
    have ih := adjacent_strict (b :: m) hp.2 (by simpa using hz.2)
    have hab : a.1 < b.1 := lt_of_le_of_ne (hp.1 b (by simp)) (by simpa using hz.1)
    refine List.pairwise_cons.2 ⟨fun c hc => ?_, ih⟩
    rcases List.mem_cons.1 hc with rfl | hc
    · exact hab
    · exact lt_trans hab ((List.pairwise_cons.1 ih).1 c hc)

/-- The deployed fold of the fixed operands' roots is of a list that states each operand once. -/
theorem nodup_of_weightsRoot {l : List (ℕ × ByteArray)} {d : ByteArray} (h : PouwCommit.weightsRoot l = .ok d) :
    (l.map (·.1)).Nodup := by
  unfold PouwCommit.weightsRoot at h
  extract_lets sorted at h
  by_cases hz : ((sorted.zip sorted.tail).any fun (a, b) => a.1 == b.1) = true
  · simp only [hz, ↓reduceIte] at h
    obtain ⟨_, h', -⟩ := bind_ok h
    cases h'
  have hle := List.pairwise_mergeSort (le := fun a b : ℕ × ByteArray => decide (a.1 ≤ b.1))
    (fun a b c h h' => by simp at h h' ⊢; omega) (fun a b => by simp; omega) l
  have hlt := adjacent_strict sorted (hle.imp fun h => by simpa using h) (Bool.eq_false_iff.2 hz)
  have hnd : (sorted.map (·.1)).Nodup := List.pairwise_map.2 (hlt.imp fun h => Nat.ne_of_lt h)
  exact ((List.mergeSort_perm l _).map (·.1)).nodup_iff.1 hnd

theorem nodup_eraseDups : ∀ (n : ℕ) (l : List ℕ), l.length ≤ n → l.eraseDups.Nodup
  | _, [], _ => by simp
  | 0, _ :: _, h => by simp at h
  | n + 1, a :: l, h => by
    rw [List.eraseDups_cons, List.nodup_cons]
    refine ⟨fun hm => ?_, nodup_eraseDups n _ (le_trans (List.length_filter_le _ _) (by simpa using h))⟩
    have := List.mem_eraseDups.1 hm
    simp at this

theorem stated_of {us : List Json} {mms : List Matmul} {p : Pass} {F : Json × Matmul → Except Refusal UnitRecord}
    (hmms : us.mapM matmulOf = .ok mms) (hr : (us.zip mms).mapM F = .ok p.records)
    (hc : ¬ (((mms.map (·.weight)).eraseDups.length != p.weightRoots.length ||
      !(mms.map (·.weight)).eraseDups.all fun w => (p.weightRoots.lookup w).isSome) = true))
    (hF : ∀ q, Ret (fun r => r.matmul = q.2) (F q)) (hd : (p.weightRoots.map (·.1)).Nodup) : OperandsStated p := by
  obtain ⟨hl, hg⟩ := mapM_ok_get hr
  have hl' := (mapM_ok_get hmms).1
  have hmap : p.records.map (·.matmul) = mms := by
    refine List.ext_getElem (by simp [hl, hl']) fun j h1 h2 => ?_
    obtain ⟨q, hq, hFq⟩ := hg j _ (List.getElem?_eq_getElem (by simpa using h1))
    rw [List.getElem_map, hF q _ hFq]
    exact Option.some.inj ((List.getElem?_zip_eq_some.1 hq).2.symm.trans (List.getElem?_eq_getElem h2))
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, Bool.not_eq_true', not_or, not_not, Bool.not_eq_false,
    List.all_eq_true] at hc
  obtain ⟨hlen, hall⟩ := hc
  have hsub : (mms.map (·.weight)).eraseDups ⊆ p.weightRoots.map (·.1) := fun a ha => by
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.1 (hall a ha)
    exact List.mem_map.2 ⟨_, mem_of_lookup hx, rfl⟩
  have hperm := (List.subperm_of_subset (nodup_eraseDups _ _ le_rfl) hsub).perm_of_length_le (by simp [hlen])
  refine ⟨fun ax hax => ?_, fun u hu => hall _ (List.mem_eraseDups.2
    (List.mem_map_of_mem (f := Matmul.weight) (hmap ▸ List.mem_map_of_mem (f := UnitRecord.matmul) hu))), hd⟩
  have hin := List.mem_eraseDups.1 (hperm.mem_iff.2 (List.mem_map_of_mem (f := (·.1)) hax))
  rw [← hmap, List.map_map] at hin
  obtain ⟨u, hu, hw⟩ := List.mem_map.1 hin
  exact ⟨u, hu, hw⟩

theorem load_stated' {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) :
    (p.weightRoots.map (·.1)).Nodup → OperandsStated p := by
  unfold load at h
  obtain ⟨u0, hman, h⟩ := bind_ok h
  cases hd : passesDistinct [man] with
  | some w => simp [throwRefusal, hd] at h
  | none =>
  rw [throwRefusal.eq_def, hd] at h
  obtain ⟨scheme, hsch, h⟩ := bind_ok h
  obtain ⟨mj, hmj, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder at h
  split at h
  case h_2 => cases h
  rename_i usA
  obtain ⟨us, hus, h⟩ := bind_ok h
  cases hus
  dsimp (config := { zeta := false, zetaDelta := true }) only at h
  obtain ⟨matmuls, hmm, h⟩ := bind_ok h
  obtain ⟨wj, hwj, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder at h
  split at h
  case h_2 => cases h
  rename_i kv
  obtain ⟨weights, hweights, h⟩ := bind_ok h
  cases hweights
  dsimp (config := { zeta := false, zetaDelta := true }) only at h
  obtain ⟨roots, hroots, h⟩ := bind_ok h
  split at h
  case h_2 => cases h
  rename_i openingJ hoj
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder cj lv jo at h
  generalize hb : lv = b at h
  obtain ⟨opening, h⟩ : ∃ opening, jo opening = .ok p := by
    split at h
    all_goals (split at h; rotate_left; cases h; obtain ⟨o', ho', h⟩ := bind_ok h; cases ho'; exact ⟨_, h⟩)
  dsimp (config := { zeta := false }) only [jo] at h
  simp (config := { zeta := false }) only [hb] at h
  generalize hc : cj = co at h
  cases co with
  | none => cases h
  | some claimedJ =>
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder jc at h
  obtain ⟨claimed, h⟩ : ∃ claimed, jc claimed = .ok p := by
    split at h
    all_goals (split at h; rotate_left; cases h; obtain ⟨o', ho', h⟩ := bind_ok h; cases ho'; exact ⟨_, h⟩)
  dsimp (config := { zeta := false }) only [jc] at h
  extract_lets -underBinder same jsame at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jsame] at h
  extract_lets -underBinder jw at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jw] at h
  extract_lets -underBinder ws jws at h
  split at h
  · cases h
  rename_i hws
  dsimp (config := { zeta := false }) only [jws] at h
  extract_lets -underBinder jwr at h
  obtain ⟨weightsRoot, hwr, h⟩ : ∃ r, PouwCommit.weightsRoot roots = .ok r ∧ jwr r = .ok p := by
    split at h
    · rename_i hw
      obtain ⟨o', ho', h⟩ := bind_ok h
      cases ho'
      exact ⟨_, hw, h⟩
    · cases h
  dsimp (config := { zeta := false }) only [jwr] at h
  extract_lets -underBinder jsalt at h
  obtain ⟨salt, hsalt, h⟩ : ∃ s, (∀ c, coins = .inproc c → ∃ o, epochSalt c o weightsRoot = .ok (.ok s)) ∧
      jsalt s = .ok p := by
    split at h
    all_goals first
      | cases h
      | (split at h <;> first
          | cases h
          | (rename_i hes
             obtain ⟨o', ho', h⟩ := bind_ok h
             cases ho'
             exact ⟨_, (fun c hc => by first | (cases hc; exact ⟨_, hes⟩) | (cases hc)), h⟩))
  dsimp (config := { zeta := false }) only [jsalt] at h
  extract_lets -underBinder jsl at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [jsl] at h
  extract_lets -underBinder wj at h
  obtain ⟨records, hrecords, h⟩ := bind_ok h
  obtain ⟨splits, hsplits, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder jcr at h
  split at h
  · cases h
  rename_i hcr
  dsimp (config := { zeta := false }) only [jcr] at h
  obtain ⟨pubj, hpubj, h⟩ := bind_ok h
  obtain ⟨published, hpub, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder jrr at h
  split at h
  · cases h
  rename_i hroot
  dsimp (config := { zeta := false }) only [jrr] at h
  obtain ⟨u0, hy, h⟩ := bind_ok h
  obtain ⟨rootsA, hrootsA, h⟩ := bind_ok h
  obtain ⟨c, hc, h⟩ := bind_ok h
  obtain ⟨rootj, hrootj, h⟩ := bind_ok h
  obtain ⟨root, hroot', h⟩ := bind_ok h
  obtain ⟨countj, hcountj, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  split at h
  case h_2 => cases h
  rename_i count hcount
  obtain ⟨yRoots, hyRoots, h⟩ := bind_ok h
  obtain ⟨u1, hdomain, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder pp at h
  split at h
  · cases h
  have hp : pp = p := Except.ok.inj h
  subst hp
  exact stated_of hmm hrecords hws fun q => by
    obtain ⟨u, mm⟩ := q
    dsimp only
    repeat' first
      | exact .error
      | exact .refuse
      | (refine .bind fun _ _ => ?_)
      | exact .pure rfl
      | (refine .ite ?_ ?_)
      | split

/-- **`load` holds every pass to the operands its calls read**: it states a root for each of them and for no other,
each once (`Load.lean:275`, and `weightsRoot`'s refusal of an operand listed twice). -/
theorem load_stated {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) : OperandsStated p :=
  load_stated' h (nodup_of_weightsRoot (load_salt h).2)

variable {P : Params} {select : Message → Option Declaration}

/-- Every pass of an accepted run states the operands its calls read. -/
theorem AcceptedRun.stated {B : Boundary} (r : AcceptedRun B P select) : ∀ p ∈ r.passes, OperandsStated p :=
  fun p hp => by
    obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p hp
    exact load_stated hman

/-- **Every retained pass's salt is the declaration's and the first challenge's.** In an accepted run of any number
of passes whose declaration holds a version-2 record `w`, every pass commits exactly the fixed operands `w` registers,
under the registered roots, and its salt is `declaredSalt` of the challenge's coins and `w`; or the run exhibits one
of three collisions, each data of the run: the salt coin's opening a manifest of the run states colliding with the
challenge's (`CoinBreak`, SHA-512); two passes' different fixed operands' roots with one salt (`saltBreak`, of
`saltOf`); two passes' different sets of roots with one fold (`foldBreak`, of `weightsRoot`). One execution; nothing
is assumed of the prover or the run. -/
theorem AcceptedRun.salt_declared (r : AcceptedRun Boundary.bytes P select) {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k) {w : Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION) :
    (∀ p ∈ r.passes, p.weightRoots.Perm (declaredRoots w) ∧ declaredSalt k w = .ok p.salt) ∨
      r.CoinBreak k ∨
      (saltBreak k r.passes).isSome = true ∨
      (foldBreak r.passes).isSome = true := by
  have stated := r.stated
  by_cases c1 : r.CoinBreak k
  · exact .inr (.inl c1)
  by_cases c2 : (saltBreak k r.passes).isSome = true
  · exact .inr (.inr (.inl c2))
  by_cases c3 : (foldBreak r.passes).isSome = true
  · exact .inr (.inr (.inr c3))
  refine .inl ?_
  have tied := (r.salt_tied hk).resolve_right c1
  have salts : ∀ p ∈ r.passes, p.salt = r.passes[0]!.salt := (planMeans _ _ r.decoded.planned).2.2.1
  have roots : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightsRoot = q.weightsRoot := fun p hp q hq => by
    by_contra ne
    exact c2 <| saltBreak_isSome.mpr ⟨p, hp, q, hq, ne, p.salt, tied p hp,
      (tied q hq).trans (congrArg Except.ok ((salts q hq).trans (salts p hp).symm))⟩
  have fold : ∀ p ∈ r.passes, PouwCommit.weightsRoot p.weightRoots = .ok p.weightsRoot := fun p hp => by
    obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p hp
    exact (load_salt hman).2
  have perm : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightRoots.Perm q.weightRoots := fun p hp q hq => by
    by_contra np
    exact c3 <| foldBreak_isSome.mpr ⟨p, hp, q, hq, np, p.weightsRoot, fold p hp, (fold q hq).trans (congrArg Except.ok (roots q hq p hp))⟩
  obtain ⟨h1, h2⟩ := declared_operands_passes r.decoded.planned
    (show r.input.tie = some (windowOf w r.decoded.coins r.decoded.manifests r.declared.rounds) by
      simp [AcceptedRun.input, inputOf, hw]) version
  have rootOf : ∀ p ∈ r.passes, ∀ a x, (a, x) ∈ p.weightRoots → rootB p a = x := fun p hp a x hax => by
    simp [rootB, lookup_of_mem hax (stated p hp).distinct]
  have fwd : ∀ p ∈ r.passes, ∀ a x, (a, x) ∈ p.weightRoots → Registers w a x := fun p hp a x hax => by
    obtain ⟨u, hu, hwt⟩ := (stated p hp).read _ hax
    obtain ⟨e, he, hr⟩ := h1 p hp u hu
    have hwt' : u.matmul.weight = a := hwt
    rw [hwt', rootOf p hp a x hax] at hr
    rw [hwt'] at he
    exact ⟨e, he, hr⟩
  intro p hp
  have iff : ∀ ax : ℕ × ByteArray, ax ∈ p.weightRoots ↔ ax ∈ declaredRoots w := fun ⟨a, x⟩ => by
    refine ⟨fun h => mem_declaredRoots_of_registers (fwd p hp a x h), fun h => ?_⟩
    obtain ⟨v, hv, hop⟩ := List.mem_filterMap.1 h
    obtain ⟨rfl, e, s, he, hr, hs⟩ := operandOf_some hop
    obtain ⟨q, hq, u, hu, hname⟩ := h2 _ (mem_of_lookup he) (operand_named a)
    obtain rfl := operand_inj hname
    obtain ⟨x₀, hx₀⟩ := Option.isSome_iff_exists.1 ((stated q hq).committed u hu)
    have hmem := mem_of_lookup hx₀
    obtain ⟨e₀, he₀, hr₀⟩ := fwd q hq _ _ hmem
    cases he.symm.trans he₀
    have hsx := hr.symm.trans hr₀
    simp only [Option.some.injEq, Json.str.injEq] at hsx
    rw [hsx, pyFromHex_hex] at hs
    cases hs
    exact (perm q hq p hp).mem_iff.1 hmem
  have pd : p.weightRoots.Perm (declaredRoots w) :=
    (List.perm_ext_iff_of_nodup (List.Nodup.of_map _ (stated p hp).distinct) (declaredRoots_nodup w)).2 iff
  refine ⟨pd, ?_⟩
  rw [declaredSalt, ← weightsRoot_perm pd (stated p hp).distinct, fold p hp]
  exact tied p hp

/-- **The salt is a function of the declaration and the first challenge, for runs of any number of passes.** Two
accepted runs at one first challenge whose declarations hold the same version-2 record have the same salt in every
pass, or one of them exhibits a collision of `AcceptedRun.salt_declared`. -/
theorem salt_of_declaration_passes {r r' : AcceptedRun Boundary.bytes P select} {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k)
    (hk' : (bytes? r'.transcript.salt).bind Coins.ofChallenge? = some k) {w : Json}
    (hw : r.declared.window = some w) (hw' : r'.declared.window = some w) (version : wVersion w = .ok W_VERSION) :
    (∀ p ∈ r.passes, ∀ p' ∈ r'.passes, p.salt = p'.salt) ∨
      ∃ ρ : AcceptedRun Boundary.bytes P select, (ρ = r ∨ ρ = r') ∧
        (ρ.CoinBreak k ∨
          (saltBreak k ρ.passes).isSome = true ∨
          (foldBreak ρ.passes).isSome = true) := by
  rcases r.salt_declared hk hw version with h | col
  · rcases r'.salt_declared hk' hw' version with h' | col'
    · exact .inl fun p hp p' hp' => Except.ok.inj ((h p hp).2.symm.trans (h' p' hp').2)
    · exact .inr ⟨r', .inr rfl, col'⟩
  · exact .inr ⟨r, .inl rfl, col⟩

end Verity.Constructions.Pouw
