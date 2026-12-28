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
  simp only [if_true, he, Option.bind_some, hr, pyFromHex_hex, Except.toOption, Option.map_some]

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

variable {P : Params} {select : Message → Option Declaration}

/-- **Every retained pass's salt is the declaration's and the first challenge's.** In an accepted run of any number
of passes whose declaration holds a version-2 record `w`, every pass commits exactly the fixed operands `w` registers,
under the registered roots, and its salt is `declaredSalt` of the challenge's coins and `w`; or the run exhibits one
of three collisions: two messages hashed in checking the salt coin's openings (`CoinCollision`, SHA-512); two passes'
different fixed operands' roots with one salt (`SaltCollision`, `saltOf`); two passes' different sets of roots with one
fold (`FoldCollision`, `weightsRoot`). One execution; nothing is assumed of the prover. -/
theorem AcceptedRun.salt_declared (r : AcceptedRun Boundary.bytes P select) {k : Coins}
    (hk : (bytes? r.transcript.salt).bind Coins.ofChallenge? = some k) {w : Json}
    (hw : r.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    (stated : ∀ p ∈ r.passes, OperandsStated p) :
    (∀ p ∈ r.passes, p.weightRoots.Perm (declaredRoots w) ∧ declaredSalt k w = .ok p.salt) ∨
      (∃ p ∈ r.passes, ∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∨
      (∃ p ∈ r.passes, ∃ q ∈ r.passes, SaltCollision k p.weightsRoot q.weightsRoot) ∨
      ∃ p ∈ r.passes, ∃ q ∈ r.passes, FoldCollision p.weightRoots q.weightRoots := by
  by_cases c1 : ∃ p ∈ r.passes, ∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)
  · exact .inr (.inl c1)
  by_cases c2 : ∃ p ∈ r.passes, ∃ q ∈ r.passes, SaltCollision k p.weightsRoot q.weightsRoot
  · exact .inr (.inr (.inl c2))
  by_cases c3 : ∃ p ∈ r.passes, ∃ q ∈ r.passes, FoldCollision p.weightRoots q.weightRoots
  · exact .inr (.inr (.inr c3))
  refine .inl ?_
  have tied := (r.salt_tied hk).resolve_right c1
  have salts : ∀ p ∈ r.passes, p.salt = r.passes[0]!.salt := (planMeans _ _ r.decoded.planned).2.2.1
  have roots : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightsRoot = q.weightsRoot := fun p hp q hq => by
    by_contra ne
    exact c2 ⟨p, hp, q, hq, ne, p.salt, tied p hp,
      (tied q hq).trans (congrArg Except.ok ((salts q hq).trans (salts p hp).symm))⟩
  have fold : ∀ p ∈ r.passes, PouwCommit.weightsRoot p.weightRoots = .ok p.weightsRoot := fun p hp => by
    obtain ⟨man, -, hman⟩ := mapM_ok_mem (planMeans _ _ r.decoded.planned).2.1 p hp
    exact (load_salt hman).2
  have perm : ∀ p ∈ r.passes, ∀ q ∈ r.passes, p.weightRoots.Perm q.weightRoots := fun p hp q hq => by
    by_contra np
    exact c3 ⟨p, hp, q, hq, np, p.weightsRoot, fold p hp, (fold q hq).trans (congrArg Except.ok (roots q hq p hp))⟩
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
    have hmem := mem_of_lookup_nat hx₀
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
    (hw : r.declared.window = some w) (hw' : r'.declared.window = some w) (version : wVersion w = .ok W_VERSION)
    (stated : ∀ p ∈ r.passes, OperandsStated p) (stated' : ∀ p ∈ r'.passes, OperandsStated p) :
    (∀ p ∈ r.passes, ∀ p' ∈ r'.passes, p.salt = p'.salt) ∨
      ∃ ρ : AcceptedRun Boundary.bytes P select, (ρ = r ∨ ρ = r') ∧
        ((∃ p ∈ ρ.passes, ∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∨
          (∃ p ∈ ρ.passes, ∃ q ∈ ρ.passes, SaltCollision k p.weightsRoot q.weightsRoot) ∨
          ∃ p ∈ ρ.passes, ∃ q ∈ ρ.passes, FoldCollision p.weightRoots q.weightRoots) := by
  rcases r.salt_declared hk hw version stated with h | col
  · rcases r'.salt_declared hk' hw' version stated' with h' | col'
    · exact .inl fun p hp p' hp' => Except.ok.inj ((h p hp).2.symm.trans (h' p' hp').2)
    · exact .inr ⟨r', .inr rfl, col'⟩
  · exact .inr ⟨r, .inl rfl, col⟩

end Verity.Constructions.Pouw
