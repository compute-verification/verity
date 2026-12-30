module

import all Init.Data.Repr
public import Proofs.Constructions.PearlPlus.Salt

/-!
# PoUW, the salt of every retained pass

A version-2 record's declared part registers the fixed operands and their roots (`declaredRoots`, read with the
deployed `tieKey` and `pyFromHex`). In an accepted run of any number of passes, every pass's salt is `declaredSalt`,
the deployed `saltOf` of the first challenge's coins at the fold of the declared roots, or the run exhibits one of
three collisions (`AcceptedRun.salt_declared`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)
open _root_.Constructions.Common (HashCollision)

/-! ## Reading the declared operands -/

theorem toOption_eq_some {ε α : Type} {e : Except ε α} {a : α} : e.toOption = some a ↔ e = .ok a := by
  cases e <;> simp [Except.toOption]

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
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hv _ s hs
  obtain ⟨e, he, hr⟩ := Option.bind_eq_some_iff.1 hs
  obtain ⟨y, hy, h⟩ := Option.map_eq_some_iff.1 h
  cases h
  exact ⟨hv, e, s, he, hr, toOption_eq_some.1 hy⟩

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

/-- **The finder of two inputs `f` takes to one output**: of the listed inputs, the first two that differ and have one
output, as a collision of `f`, or none. -/
def pairBreak {α : Type} (f : α → Except String ByteArray) (differ : α → α → Prop) [∀ x y, Decidable (differ x y)]
    (ne : ∀ x, ¬ differ x x) (xs : List α) : Option (HashCollision fun x => (f x).toOption) :=
  xs.findSome? fun x => xs.findSome? fun y =>
    if h : differ x y ∧ (f x).toOption = (f y).toOption ∧ (f x).toOption.isSome then
      some (HashCollision.mk x y (fun e => ne y (e ▸ h.1)) h.2.1) else none

/-- **The finder of the salt's break**: of the passes' fixed operands' roots, the first two that differ and at which the
first challenge's coins give one salt as a collision of `saltAt`, or none. -/
def saltBreak (k : Coins) (ps : List Pass) : Option (HashCollision fun x => (k.saltAt x).toOption) :=
  pairBreak k.saltAt (· ≠ ·) (fun _ h => h rfl) (ps.map (·.weightsRoot))

/-- **The finder of the fold's break**: of the passes' lists of fixed operands' roots, the first two that are not the
same roots and have one fold as a collision of `weightsRoot`, or none. -/
def foldBreak (ps : List Pass) : Option (HashCollision fun l => (PouwCommit.weightsRoot l).toOption) :=
  pairBreak PouwCommit.weightsRoot (¬ ·.Perm ·) (fun _ h => h (.refl _)) (ps.map (·.weightRoots))

/-- The finder returns a break exactly when two of the inputs `g` gives make one. -/
theorem pairBreak_isSome {α β : Type} {f : α → Except String ByteArray} {differ : α → α → Prop}
    [∀ x y, Decidable (differ x y)] {ne : ∀ x, ¬ differ x x} {ps : List β} {g : β → α} :
    (pairBreak f differ ne (ps.map g)).isSome = true ↔
      ∃ p ∈ ps, ∃ q ∈ ps, differ (g p) (g q) ∧ ∃ d, f (g p) = .ok d ∧ f (g q) = .ok d := by
  have same : ∀ a b : Except String ByteArray,
      a.toOption = b.toOption ∧ a.toOption.isSome = true ↔ ∃ d, a = .ok d ∧ b = .ok d := fun a b => by
    cases a <;> cases b <;> simp [Except.toOption, eq_comm]
  have pair : ∀ x y, (if h : differ x y ∧ (f x).toOption = (f y).toOption ∧ (f x).toOption.isSome then
      some (HashCollision.mk (hash := fun x => (f x).toOption) x y (fun e => ne y (e ▸ h.1)) h.2.1) else none).isSome =
        true ↔ differ x y ∧ ∃ d, f x = .ok d ∧ f y = .ok d := fun x y => by
    rw [← same]
    split
    · rename_i h; exact iff_of_true rfl h
    · rename_i h; exact iff_of_false Bool.false_ne_true h
  simp only [pairBreak, List.findSome?_isSome_iff, pair, List.mem_map, exists_exists_and_eq_and]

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
  have hlt := adjacent_strict sorted (sorted_operands l) (Bool.eq_false_iff.2 hz)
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

/-- A loaded pass's records are of its manifest's calls, in order, whose shapes and stated operands `load` checks. -/
theorem load_matmuls {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) :
    ∃ mms, p.records.map (·.matmul) = mms ∧ workloadReason mms = none ∧
      ¬ (((mms.map (·.weight)).eraseDups.length != p.weightRoots.length ||
        !(mms.map (·.weight)).eraseDups.all fun w => (p.weightRoots.lookup w).isSome) = true) := by
  obtain ⟨us, mms, -, hmms, hw, hc, F, hr, hF⟩ := (load_ok h).calls
  obtain ⟨hl, hg⟩ := mapM_ok_get hr
  have hl' := (mapM_ok_get hmms).1
  refine ⟨mms, List.ext_getElem (by simp [hl, hl']) fun j h1 h2 => ?_, hw, hc⟩
  obtain ⟨q, hq, hFq⟩ := hg j _ (List.getElem?_eq_getElem (by simpa using h1))
  rw [List.getElem_map, (hF q _ hFq).1]
  exact Option.some.inj ((List.getElem?_zip_eq_some.1 hq).2.symm.trans (List.getElem?_eq_getElem h2))

/-- **`load` holds every pass to the operands its calls read**: it states a root for each of them and for no other,
each once (`Load.lean:275`, and `weightsRoot`'s refusal of an operand listed twice). -/
theorem load_stated {coins : EpochCoins} {man : Json} {p : Pass} (h : load coins man = .ok p) : OperandsStated p := by
  obtain ⟨mms, hmap, -, hc⟩ := load_matmuls h
  have hd := nodup_of_weightsRoot (load_ok h).weightsRoot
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

variable {P : Params} {select : Message → Option Declaration}

/-- Every pass of an accepted run states the operands its calls read. -/
theorem AcceptedRun.stated {B : Boundary} (r : AcceptedRun B P select) : ∀ p ∈ r.passes, OperandsStated p :=
  fun p hp => let ⟨_, _, h⟩ := r.loaded p hp; load_stated h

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
  refine or_iff_not_imp_right.2 fun none => ?_
  simp only [not_or] at none
  obtain ⟨c1, c2, c3⟩ := none
  have tied := (r.salt_tied hk).resolve_right c1
  have salts : ∀ p ∈ r.passes, p.salt = r.passes[0]!.salt := (planMeans _ _ r.decoded.planned).2.2.1
  have roots : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightsRoot = q.weightsRoot := fun p hp q hq => by
    by_contra ne
    exact c2 <| pairBreak_isSome.mpr ⟨p, hp, q, hq, ne, p.salt, tied p hp,
      (tied q hq).trans (congrArg Except.ok ((salts q hq).trans (salts p hp).symm))⟩
  have fold : ∀ p ∈ r.passes, PouwCommit.weightsRoot p.weightRoots = .ok p.weightsRoot := fun p hp =>
    let ⟨_, _, h⟩ := r.loaded p hp; (load_ok h).weightsRoot
  have perm : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightRoots.Perm q.weightRoots := fun p hp q hq => by
    by_contra np
    exact c3 <| pairBreak_isSome.mpr ⟨p, hp, q, hq, np, p.weightsRoot, fold p hp, (fold q hq).trans (congrArg Except.ok (roots q hq p hp))⟩
  obtain ⟨h1, h2⟩ := declared_operands_passes r.decoded.planned
    (show r.input.tie = some (windowOf w r.decoded.coins r.decoded.manifests r.declared.rounds) by
      simp [AcceptedRun.input, inputOf, hw]) version
  have fwd : ∀ p ∈ r.passes, ∀ a x, (a, x) ∈ p.weightRoots → Registers w a x := fun p hp a x hax => by
    obtain ⟨u, hu, rfl⟩ := (stated p hp).read _ hax
    simpa [rootB, lookup_of_mem hax (stated p hp).distinct] using h1 p hp u hu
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

/-- **The salt is a function of the declaration and the first challenge.** Two accepted runs of any number of passes,
of any two provers, at one first challenge, whose declarations hold the same version-2 record, have the same salt in
every pass; or one of them exhibits a collision of `AcceptedRun.salt_declared`. Nothing the prover sends after the
challenge enters. -/
theorem salt_of_declaration {r r' : AcceptedRun Boundary.bytes P select} {k : Coins}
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

/-! ## Each fixed operand is one -/

theorem workloadReason_none {us : List Matmul} (h : workloadReason us = none) :
    ∀ u ∈ us, ∀ v ∈ us, u.weight = v.weight → u.n = v.n := by
  unfold workloadReason at h
  dsimp only [bind, Id.run] at h
  split at h
  · cases h
  generalize hres : forIn (m := Id) us _ _ = res at h
  rcases forIn_through (fun L (dims : List (ℕ × ℕ × ℕ)) => ∀ x ∈ L, dims.lookup x.weight = some (x.n, x.k)) _ (by
      intro L u dims hL
      dsimp only
      split
      · rename_i d hd
        split
        · exact .inr ⟨_, _, rfl⟩
        · rename_i hne
          exact .inl ⟨_, rfl, List.forall_mem_append.2 ⟨hL, List.forall_mem_singleton.2 (by
            rw [hd, eq_of_not_bne hne])⟩⟩
      · rename_i hd
        refine .inl ⟨_, rfl, fun x hx => ?_⟩
        rw [List.lookup_cons]
        rcases List.mem_append.1 hx with hx | hx
        · have h := hL x hx
          split
          · rename_i he
            rw [beq_iff_eq.1 he, hd] at h
            cases h
          · exact h
        · obtain rfl := List.mem_singleton.1 hx
          simp) us [] [] res hres (by simp) with ⟨v, hv⟩ | ⟨-, dims, hall⟩
  · rw [hv] at h; cases h
  intro u hu v hv he
  have h1 := hall u (by simpa using hu)
  rw [he, hall v (by simpa using hv)] at h1
  exact (congrArg Prod.fst (Option.some.inj h1)).symm

/-- **A version-2 record makes each fixed operand one**: the passes of an accepted run tied to it hold one root and one
`n` for each, the `OneOperand` the soundness statements take. ONE execution; any prover. -/
theorem AcceptedRun.oneOperand {B : Boundary} (r : AcceptedRun B P select) {w : Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION) : OneOperand r.passes := by
  obtain ⟨t, ht⟩ := plan_tied r.decoded.planned
    (show r.input.tie = some (windowOf w r.decoded.coins r.decoded.manifests r.declared.rounds) by
      simp [AcceptedRun.input, inputOf, hw])
  obtain ⟨t', ht, -⟩ := bind_ok ht
  obtain ⟨-, want, -, hwant, -⟩ := tieOf_holds ((wVersion_windowOf ..).trans version) t' ht
  obtain ⟨-, out, -, -, holds, -⟩ := tieEntries_holds hwant
  have hsnd : (r.decoded.manifests.zip r.passes).map (·.2) = r.passes :=
    List.map_snd_zip (mapM_ok_get (planMeans _ _ r.decoded.planned).2.1).1.le
  have shape : ∀ p ∈ r.passes, ∀ u ∈ p.records.map (·.matmul), ∀ v ∈ p.records.map (·.matmul), u.weight = v.weight →
      u.n = v.n := fun p hp => by
    obtain ⟨_, _, h⟩ := r.loaded p hp
    obtain ⟨_, rfl, h, -⟩ := load_matmuls h
    exact workloadReason_none h
  intro p hp p' hp' q hq q' hq' he
  obtain ⟨x, hx, hroot, u, hu, huw, hn⟩ := holds p (hsnd.symm ▸ hp) q hq
  obtain ⟨x', hx', hroot', u', hu', huw', hn'⟩ := holds p' (hsnd.symm ▸ hp') q' hq'
  rw [← he] at hx' hroot' huw'
  cases hx.symm.trans hx'
  have en := hn.symm.trans hn'
  have er := hroot.symm.trans hroot'
  simp only [Option.some.injEq, Want.str.injEq, Want.nat.injEq] at en er
  have mem := fun {p : Pass} {q : UnitRecord} (h : q ∈ p.records) => List.mem_map_of_mem (f := (·.matmul)) h
  refine ⟨((shape p hp _ (mem hq) u hu huw.symm).trans en).trans (shape p' hp' u' hu' _ (mem hq') (huw'.trans he)), ?_⟩
  exact Except.ok.inj ((pyFromHex_hex _).symm.trans ((congrArg pyFromHex er).trans (pyFromHex_hex _)))

end Verity.Constructions.PearlPlus
