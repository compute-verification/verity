import constructions.PoUS.Numbers
import constructions.PoUS.Join
import security.Proofs.Finite

/-! The hypotheses of `headline`, `headline_runs`, `point` and `point_listed` hold together, the codec idealized: the family
    is every memory, and a device holds the first of its words whole and obtains bits of the word asked for.
    It passes on some (memory, addresses) pairs, the counted event. Nothing here is of the deployed encoding,
    under which the family is one memory: `one_memory_fails`. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Verity.Accounting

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
  ⟨unword ((List.range w).map bit) % 2^w,Nat.mod_lt _ (Nat.two_pow_pos w)⟩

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
  have zero : (List.range w).map bit = word w 0 := List.map_congr_left fun j _ => by simp [none j]
  simp only [number,zero,unword_mod,Nat.zero_mod]

theorem audits_all {n q : Nat} (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q)
    (all : ∀ pre i, pass M pre i = true) : ∀ (k : Nat) (pre : List (Fin n)), audits pass M k pre = n^k
  | 0, _ => rfl
  | k+1, pre => by
    have each : ((List.finRange n).map fun i => if pass M pre i then audits pass M k (pre ++ [i]) else 0) =
        (List.finRange n).map fun _ => n^k := List.map_congr_left fun i _ => by simp [all pre i,audits_all pass M all k]
    rw [audits,each,sum_const,List.length_finRange,Nat.pow_succ,Nat.mul_comm]

private theorem cutter_zero (n w S g : Nat) (i : Fin n) :
    (cutter n w S g).reply (fun _ => ⟨0,Nat.two_pow_pos w⟩) i = ⟨0,Nat.two_pow_pos w⟩ :=
  number_zero w _ fun j => by
    simp only [cutter,Nat.zero_testBit]
    repeat' split
    all_goals rfl

private theorem cutter_tested (Sch : Scheme Nat) (n w S g : Nat) (i : Fin n) :
    tested Sch (cutter n w S g) (fun _ _ => (0,0)) (fun _ => ⟨0,Nat.two_pow_pos w⟩) i = true := by
  simp [tested,cutter_zero,probeOk,Memory.words]

/-- **The hypotheses hold together at every size the numbers allow**, over every memory of n words of w
    bits, for the cutter; and on one memory it passes the attester's test on every address sequence. -/
theorem holds (n w S g k : Nat) :
    (∀ (pre : List (Fin n)) i, possibilities (fun _ : Memory n (2^w) => True)
        (fun M => ((fun _ => cutter n w S g) pre).got M i) (2^g)) ∧
      (tables n (2^w)).Nodup ∧ 2^(n*w) ≤ (tables n (2^w)).length ∧
      ∃ M ∈ tables n (2^w), audits (fun M _ => tested (plain n k) (cutter n w S g) (fun _ _ => (0,0)) M) M k [] = n^k := by
  refine ⟨fun _ i => bits _ _,nodup_tables _ _,by rw [length_tables,← Nat.pow_mul,Nat.mul_comm]; exact Nat.le_refl _,
    fun _ => ⟨0,Nat.two_pow_pos w⟩,mem_tables _ _ _,audits_all _ _ (fun _ i => cutter_tested _ n w S g i) k []⟩

/-- A digest with no collision: the finder returns nothing. -/
theorem injective_clean {n q S : Nat} {Γ : Type} (Sch : Scheme Nat) (inj : ∀ x y, Sch.digest x = Sch.digest y → x = y)
    (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (l : List (Memory n q × List (Fin n))) : hits l (Finder.Finds (auditCollision Sch D clock)) ≤ 0 :=
  Nat.le_of_eq (hits.zero l fun w _ found => by
    obtain ⟨c,-⟩ := Option.isSome_iff_exists.mp found
    exact c.differ (inj _ _ c.same))

/-- The plain digest, the word itself, has no collision, so the finder returns nothing: κ = 0. -/
theorem plain_clean {n q S : Nat} {Γ : Type} (m k : Nat) (D : List (Fin n) → Device n q S Γ)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (l : List (Memory n q × List (Fin n))) :
    hits l (Finder.Finds (auditCollision (plain m k) D clock)) ≤ 0 :=
  injective_clean _ (fun _ _ same => same) D clock l

/-- **The hypotheses of `headline` hold together**: eight words of 16 bits and two probes, a device that
    retains 64 of the 128 bits and obtains one bit after each address, every memory in the family. The device
    passes the audit on some pairs, and the bound, (3/4)^2 + 2^-10/64, is below one. The finder returns nothing: κ = 0. -/
theorem satisfiable : ∃ (n q S : Nat) (Γ : Type) (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (g c a e s k : Nat) (worlds : List (Memory n q)) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g)) ∧ n*q+1 ≤ 2^c ∧ n+1 ≤ 2^a ∧
      worlds.Nodup ∧ 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length ∧
      hits (runs worlds k) (Finder.Finds (auditCollision Sch D clock)) ≤ 0) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M k []) ∧
    (0 < S ∧ 0 < g ∧ 0 < e ∧ 1 < k) ∧ 2^s * (n - (e+1))^k + 1 < 2^s * n^k := by
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds 8 16 64 1 2
  exact ⟨8,2^16,64,_,plain 8 2,fun _ => cutter 8 16 64 1,1,20,4,1,10,2,tables 8 (2^16),fun _ _ _ => (0,0),
    ⟨limit,by decide,by decide,unique,Nat.le_trans (Nat.pow_le_pow_right (by decide) (by decide)) whole,plain_clean _ _ _ _ _⟩,
    ⟨M,mem,by rw [passes]; decide⟩,by decide,by decide⟩

/-- **The hypotheses of `point` hold together**, and its bound is below one. -/
theorem point_satisfiable : ∃ (Γ : Type) (Sch : Scheme Nat)
    (D : List (Fin (2^19)) → Device (2^19) (2^16448) 8101957840 Γ) (worlds : List (Memory (2^19) (2^16448)))
    (clock : Memory (2^19) (2^16448) → List (Fin (2^19)) → Fin (2^19) → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory (2^19) (2^16448) => True) (fun M => (D pre).got M i) (2^128)) ∧
      worlds.Nodup ∧ 2^(2^19 * 16448) ≤ worlds.length ∧
      hits (runs worlds 105) (Finder.Finds (auditCollision Sch D clock)) ≤ 0) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 105 []) ∧
    2^128 * (2^19 - (27594+1))^105 + 1 < 2^128 * (2^19)^105 := by
  generalize e : 16448 = w
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds (2^19) w 8101957840 128 105
  exact ⟨_,plain (2^19) 105,fun _ => cutter (2^19) w 8101957840 128,tables (2^19) (2^w),fun _ _ _ => (0,0),
    ⟨limit,unique,whole,plain_clean _ _ _ _ _⟩,⟨M,mem,by rw [passes]; exact Nat.pow_pos (Nat.two_pow_pos 19)⟩,by decide⟩

/-- **The hypotheses of `point_listed` hold together**, and its bound is below one. -/
theorem point_listed_satisfiable : ∃ (Γ : Type) (Sch : Scheme Nat) (D : List (Fin 9) → Device 9 (2^16448) 146688 Γ)
    (worlds : List (Memory 9 (2^16448))) (clock : Memory 9 (2^16448) → List (Fin 9) → Fin 9 → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory 9 (2^16448) => True) (fun M => (D pre).got M i) (2^128)) ∧
      worlds.Nodup ∧ 2^(9 * 16448) ≤ worlds.length ∧
      hits (runs worlds 8) (Finder.Finds (auditCollision Sch D clock)) ≤ 0) ∧
    (∃ M ∈ worlds, 0 < audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 8 []) ∧
    2^128 * (9 - (0+1))^8 + 1 < 2^128 * 9^8 := by
  generalize e : 16448 = w
  obtain ⟨limit,unique,whole,M,mem,passes⟩ := holds 9 w 146688 128 8
  exact ⟨_,plain 9 8,fun _ => cutter 9 w 146688 128,tables 9 (2^w),fun _ _ _ => (0,0),
    ⟨limit,unique,whole,plain_clean _ _ _ _ _⟩,⟨M,mem,by rw [passes]; decide⟩,by decide⟩

/-! The headline over runs of the graph. -/

/-- A codec under which a memory holds the payload of zeros: at each address, the exchange of the
    memory's word there with 0. -/
def zeros {n q : Nat} (M : Memory n q) (_salt i x : Nat) : Option Nat :=
  some (if x = M.words.getD i 0 then 0 else if x = 0 then M.words.getD i 0 else x)

/-- The declaration opens to the payload of zeros alone; the digest is the word itself. -/
def zeroPayload (n k w : Nat) : Scheme Nat := ⟨n,k,0,fun _ _ _ => none,id,fun _ W => W == List.replicate n 0,w⟩

theorem zeros_setup {n q : Nat} (k w c salt : Nat) (M : Memory n q) :
    setupOk { zeroPayload n k w with decode := zeros M } c salt M.words = true := by
  have len : M.words.length = n := List.length_ofFn
  have all : payload { zeroPayload n k w with decode := zeros M } salt M.words = some (List.replicate n 0) := by
    rw [payload,← mapM_map_some]
    congr 1
    refine List.ext_getElem (by simp [len]) fun i h1 h2 => ?_
    have lt : i < M.words.length := by simpa using h1
    simp [zeros,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem lt]
  rw [setupOk,all]
  simp [zeroPayload,len]

private theorem passes_all {n q : Nat} (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q)
    (all : ∀ pre i, pass M pre i = true) : ∀ l pre : List (Fin n), Passes pass M pre l
  | [], _ => trivial
  | _ :: l, _ => ⟨all _ _,passes_all pass M all l _⟩

/-- **The hypotheses of `headline_runs` hold together**, at the sizes of `satisfiable`, for one declared
    payload and one salt: every memory of the family passes the setup check under its execution's codec,
    the graph accepts some run of the prover the device induces, and the bound is below one. -/
theorem runs_satisfiable : ∃ (n q S : Nat) (Γ : Type) (Sch : Scheme Nat) (decode : Memory n q → Nat → Nat → Nat → Option Nat)
    (c₀ salt : Nat) (D : List (Fin n) → Device n q S Γ) (g c a e s : Nat) (worlds : List (Memory n q))
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat),
    ((∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g)) ∧ n*q+1 ≤ 2^c ∧ n+1 ≤ 2^a ∧
      worlds.Nodup ∧ 2^(S + n*g + e*c + (a*Sch.probes + a*Sch.probes) + s) ≤ worlds.length ∧
      hits (runs worlds Sch.probes) (Finder.Finds (auditCollision Sch D clock)) ≤ 0 ∧
      0 < Sch.width ∧ n ≤ 2^Sch.width ∧ q ≤ 2^Sch.width ∧ salt < 2^Sch.width ∧ c₀ < 2^Sch.width) ∧
    (∀ M, setupOk { Sch with decode := decode M } c₀ salt M.words = true) ∧
    (∃ w ∈ runs worlds Sch.probes, Accepted Sch decode c₀ salt D clock w) ∧
    (0 < S ∧ 0 < g ∧ 0 < e ∧ 1 < Sch.probes) ∧ 2^s * (n - (e+1))^Sch.probes + 1 < 2^s * n^Sch.probes := by
  obtain ⟨limit,unique,whole,-⟩ := holds 8 16 64 1 2
  refine ⟨8,2^16,64,_,zeroPayload 8 2 16,zeros,0,0,fun _ => cutter 8 16 64 1,1,20,4,1,10,tables 8 (2^16),fun _ _ _ => (0,0),
    ⟨limit,by decide,by decide,unique,Nat.le_trans (Nat.pow_le_pow_right (by decide) (by decide)) whole,
      injective_clean _ (fun _ _ same => same) _ _ _,by decide,by decide,by decide,by decide,by decide⟩,
    zeros_setup 2 16 0 0,⟨(fun _ => ⟨0,Nat.two_pow_pos 16⟩,[0,0]),?_,?_⟩,by decide,by decide⟩
  · exact List.mem_flatMap.mpr ⟨_,mem_tables _ _ _,List.mem_map.mpr ⟨_,(mem_seqs _).mpr ⟨rfl,fun _ _ => List.mem_finRange _⟩,rfl⟩⟩
  · refine (joins _ _ 0 (fun _ _ _ => (0,0)) _ (by decide) (by decide) (by decide) (by decide) 0 _ (by decide) rfl).mpr ?_
    simp only [accepts,Bool.and_eq_true]
    refine ⟨⟨zeros_setup 2 16 0 0 _,by rw [length_probes]; rfl⟩,(probes_pass _ _ _ _ _ _).mpr (passes_all _ _ (fun _ i => cutter_tested _ 8 16 64 1 i) _ _)⟩

/-- A run of the graph by the honest prover, which holds the whole memory, is accepted. -/
theorem run_accepted : verdict Toy.scheme (honest Toy.scheme 2 Toy.M) (Common.Toy.mix Toy.W)
    (inputs Toy.scheme Toy.address Toy.onTime) = some [true] := by decide +kernel

end Constructions.PoUS
