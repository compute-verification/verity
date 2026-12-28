import constructions.PoUS.Numbers
import security.Proofs.Finite

/-! The hypotheses of `headline`, `valley` and `list_point` hold together, the codec idealized: the family
    is every memory, and a device holds the first of its words whole and obtains bits of the word asked for.
    It passes on some (memory, addresses) pairs, the counted event. Nothing here is of the deployed encoding,
    under which the family is one memory: `one_memory_fails`. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting

/-- Every memory of n words below q. -/
def memories (n q : Nat) : List (Memory n q) := match n with
  | 0 => [fun i => i.elim0]
  | n+1 => (memories n q).flatMap fun v => (List.finRange q).map fun a => (Fin.cases a v : Fin (n+1) → Fin q)

theorem length_memories (q : Nat) : ∀ n, (memories n q).length = q^n
  | 0 => rfl
  | n+1 => by
    simp only [memories,List.length_flatMap,List.length_map,List.length_finRange]
    rw [sum_const,length_memories q n,Nat.pow_succ]

theorem mem_memories (q : Nat) : ∀ (n : Nat) (M : Memory n q), M ∈ memories n q
  | 0, M => List.mem_singleton.mpr (funext fun i => i.elim0)
  | n+1, M => List.mem_flatMap.mpr ⟨fun i => M i.succ,mem_memories q n _,
      List.mem_map.mpr ⟨M 0,List.mem_finRange _,funext fun i => by cases i using Fin.cases <;> rfl⟩⟩

theorem nodup_memories (q : Nat) : ∀ n, (memories n q).Nodup
  | 0 => by simp [memories]
  | n+1 => by
    have cases_eq : ∀ {a a' : Fin q} {v v' : Fin n → Fin q},
        (Fin.cases a v : Fin (n+1) → Fin q) = Fin.cases a' v' → a = a' ∧ v = v' := fun e =>
      ⟨congrFun e 0,funext fun i => congrFun e i.succ⟩
    refine List.pairwise_flatMap.mpr ⟨fun v _ => (List.nodup_finRange q).map _ fun a a' ne e => ne (cases_eq e).1,
      (nodup_memories q n).imp fun {v v'} ne x mx y my e => ?_⟩
    obtain ⟨a,-,rfl⟩ := List.mem_map.mp mx
    obtain ⟨a',-,rfl⟩ := List.mem_map.mp my
    exact ne (cases_eq e).2

/-- **The family cannot be one memory.** A family of one member, what a payload and a salt leave of a
    deployed encoding (`one_memory`), meets the size `headline` asks for only where nothing is retained,
    obtained or corrected and the audit is empty: S + n·g + e·c + 2·a·k + s = 0. -/
theorem one_memory_fails {n q : Nat} (S g c a e s k : Nat) (worlds : List (Memory n q)) (one : worlds.length = 1)
    (large : 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length) : S + n*g + e*c + (a*k + a*k) + s = 0 := by
  rw [one] at large
  exact Classical.byContradiction fun ne => by
    have := Nat.pow_le_pow_right (show 0 < 2 by decide) (Nat.pos_of_ne_zero ne)
    omega

/-- The number whose low bits are given. -/
def number (w : Nat) (bit : Nat → Bool) : Fin (2^w) :=
  ⟨((List.range w).map fun j => if bit j then 2^j else 0).sum % 2^w,Nat.mod_lt _ (Nat.two_pow_pos w)⟩

/-- A device that retains the first S bits of the memory and obtains the g low bits of the word asked for:
    it replies with the word if it holds it whole, and else with the bits obtained. -/
def cutter (n w S g : Nat) : Device n (2^w) S (Bits g) where
  keep M j := if h : j.val / w < n then (M ⟨j.val / w,h⟩).val.testBit (j.val % w) else false
  got M i j := (M i).val.testBit j.val
  answer κ i b := number w fun j =>
    if (i.val+1) * w ≤ S then (if h : i.val * w + j < S then κ ⟨_,h⟩ else false)
    else if h : j < g then b ⟨j,h⟩ else false

/-- The digest is the word itself, and a reply is due at once. -/
def plain (n k : Nat) : Scheme Nat := ⟨n,k,0,fun _ _ c => some c,id,fun _ _ => true,1⟩

private theorem number_zero (w : Nat) (bit : Nat → Bool) (none : ∀ j, bit j = false) :
    number w bit = ⟨0,Nat.two_pow_pos w⟩ := by
  have : ((List.range w).map fun j => if bit j then 2^j else 0) = (List.range w).map fun _ => 0 :=
    List.map_congr_left fun j _ => by simp [none j]
  simp only [number,this,sum_const,Nat.mul_zero,Nat.zero_mod]

theorem audits_all {n q : Nat} (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q)
    (all : ∀ pre i, pass M pre i = true) : ∀ (k : Nat) (pre : List (Fin n)), audits pass M k pre = n^k
  | 0, _ => rfl
  | k+1, pre => by
    have each : ((List.finRange n).map fun i => if pass M pre i then audits pass M k (pre ++ [i]) else 0) =
        (List.finRange n).map fun _ => n^k := List.map_congr_left fun i _ => by simp [all pre i,audits_all pass M all k]
    rw [audits,each,sum_const,List.length_finRange,Nat.pow_succ,Nat.mul_comm]

/-- **The hypotheses hold together at every size the numbers allow**, over every memory of n words of w
    bits, for the cutter; and on one memory it passes the attester's test on every address sequence. -/
theorem holds (n w S g k : Nat) :
    (∀ (pre : List (Fin n)) i, possibilities (fun _ : Memory n (2^w) => True)
        (fun M => ((fun _ => cutter n w S g) pre).got M i) (2^g)) ∧
      (memories n (2^w)).Nodup ∧ 2^(n*w) ≤ (memories n (2^w)).length ∧
      ∃ M ∈ memories n (2^w), audits (fun M _ => tested (plain n k) (cutter n w S g) (fun _ _ => (0,0)) M) M k [] = n^k := by
  refine ⟨fun _ i => bits _ _,nodup_memories _ _,by rw [length_memories,← Nat.pow_mul,Nat.mul_comm]; exact Nat.le_refl _,
    fun _ => ⟨0,Nat.two_pow_pos w⟩,mem_memories _ _ _,audits_all _ _ (fun _ i => ?_) k []⟩
  have reply : (cutter n w S g).reply (fun _ => ⟨0,Nat.two_pow_pos w⟩) i = ⟨0,Nat.two_pow_pos w⟩ :=
    number_zero w _ fun j => by
      simp only [cutter,Nat.zero_testBit]
      repeat' split
      all_goals rfl
  simp [tested,reply,probeOk,Memory.words,plain]

/-- **The hypotheses of `headline` hold together**: eight words of 16 bits and two probes, a device that
    retains 64 of the 128 bits and obtains one bit after each address, every memory in the family. The device
    passes the audit on some pairs, and the bound, (3/4)^2 + 2^-10/64, is below one. -/
theorem satisfiable : ∃ (n q S : Nat) (Γ : Type) (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (g c a e s k : Nat) (worlds : List (Memory n q)) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g)) ∧ n*q+1 ≤ 2^c ∧ n+1 ≤ 2^a ∧
      worlds.Nodup ∧ 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M k []) ∧
    (0 < S ∧ 0 < g ∧ 0 < e ∧ 1 < k) ∧ 2^s * (n - (e+1))^k + 1 < 2^s * n^k := by
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds 8 16 64 1 2
  exact ⟨8,2^16,64,_,plain 8 2,fun _ => cutter 8 16 64 1,1,20,4,1,10,2,memories 8 (2^16),fun _ _ _ => (0,0),
    ⟨limit,by decide,by decide,unique,Nat.le_trans (Nat.pow_le_pow_right (by decide) (by decide)) whole⟩,
    ⟨M,mem,by rw [passes]; decide⟩,by decide,by decide⟩

/-- **The hypotheses of `valley` hold together**, and its bound is below one. -/
theorem valley_satisfiable : ∃ (Γ : Type) (Sch : Scheme Nat)
    (D : List (Fin (2^19)) → Device (2^19) (2^16448) 8101957840 Γ) (worlds : List (Memory (2^19) (2^16448)))
    (clock : Memory (2^19) (2^16448) → List (Fin (2^19)) → Fin (2^19) → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory (2^19) (2^16448) => True) (fun M => (D pre).got M i) (2^128)) ∧
      worlds.Nodup ∧ 2^(2^19 * 16448) ≤ worlds.length) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 105 []) ∧
    2^128 * (2^19 - (27594+1))^105 + 1 < 2^128 * (2^19)^105 := by
  generalize e : 16448 = w
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds (2^19) w 8101957840 128 105
  exact ⟨_,plain (2^19) 105,fun _ => cutter (2^19) w 8101957840 128,memories (2^19) (2^w),fun _ _ _ => (0,0),
    ⟨limit,unique,whole⟩,⟨M,mem,by rw [passes]; exact Nat.pow_pos (Nat.two_pow_pos 19)⟩,by decide⟩

/-- **The hypotheses of `list_point` hold together**, and its bound is below one. -/
theorem list_satisfiable : ∃ (Γ : Type) (Sch : Scheme Nat) (D : List (Fin 9) → Device 9 (2^16448) 146688 Γ)
    (worlds : List (Memory 9 (2^16448))) (clock : Memory 9 (2^16448) → List (Fin 9) → Fin 9 → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory 9 (2^16448) => True) (fun M => (D pre).got M i) (2^128)) ∧
      worlds.Nodup ∧ 2^(9 * 16448) ≤ worlds.length) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 8 []) ∧
    2^128 * (9 - (0+1))^8 + 1 < 2^128 * 9^8 := by
  generalize e : 16448 = w
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds 9 w 146688 128 8
  exact ⟨_,plain 9 8,fun _ => cutter 9 w 146688 128,memories 9 (2^w),fun _ _ _ => (0,0),
    ⟨limit,unique,whole⟩,⟨M,mem,by rw [passes]; decide⟩,by decide⟩

/-- A run of the graph by the honest prover, which holds the whole memory, is accepted. The count reads the
    attester's test and not the graph; no theorem of this library joins the two. -/
theorem run_accepted : run Toy.scheme (honestStrategy Toy.scheme 2 Toy.M) (Toy.commit Toy.W)
    (inputs Toy.scheme Toy.address Toy.onTime) = some [true] := by decide +kernel

end Constructions.PoUS
