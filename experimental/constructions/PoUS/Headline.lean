import constructions.PoUS.Sound
import constructions.PoUS.Audit

/-! The count of `Audit.lean` for the attester's test of `Protocol.lean`, about the devices alone. `Join.lean`
    carries it to runs of the graph, the library's headline (`headline_runs`). -/
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Verity.Accounting

variable {n q S : Nat} {Γ : Type}

/-- A memory as the checks read it. -/
def Memory.words (M : Memory n q) : List Nat := List.ofFn fun i => (M i).val

/-- The probe at an address: the device's reply, on the clock readings of that execution. -/
def probe (D : Device n q S Γ) (clock : Memory n q → Fin n → Nat × Nat) (M : Memory n q) (i : Fin n) : Probe Nat :=
  ⟨i.val,(D.reply M i).val,clock M i⟩

/-- The attester's test passes the device's reply at an address against the memory's digests. -/
def tested (Sch : Scheme Nat) (D : Device n q S Γ) (clock : Memory n q → Fin n → Nat × Nat)
    (M : Memory n q) (i : Fin n) : Bool :=
  probeOk Sch (M.words.map Sch.digest) i.val (D.reply M i).val (clock M i)

/-- ONE execution; no assumption: a tested reply is the memory's word, or `findProbeBreak` returns a break. -/
theorem tested_sound (Sch : Scheme Nat) (D : Device n q S Γ) (clock : Memory n q → Fin n → Nat × Nat)
    (M : Memory n q) (i : Fin n) (ok : tested Sch D clock M i = true) :
    D.reply M i = M i ∨ (findProbeBreak Sch M.words (probe D clock M i)).isSome = true := by
  simp only [tested,probeOk,Memory.words,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,List.getElem?_map,
    List.getElem?_ofFn,i.isLt,dite_true,Option.map_some,Option.some.injEq] at ok
  refine (Classical.em (D.reply M i = M i)).imp id fun ne => ?_
  exact findProbeBreak_isSome (x := (M i).val) (by simp [Memory.words,probe])
    (fun e => ne (Fin.ext e.symm)) ok.1.1

/-- **The finder of an audit's break**, from the memory and the addresses still to come after `pre`: the
    first probe's at which `findProbeBreak` returns one. -/
def findAuditBreak (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (M : Memory n q) : List (Fin n) → List (Fin n) → Option (HashCollision Sch.digest)
  | _, [] => none
  | pre, i :: l => (findProbeBreak Sch M.words (probe (D pre) (fun M i => clock M pre i) M i)).or (findAuditBreak Sch D clock M (pre ++ [i]) l)

/-- The finder on a run: a memory of the family and the k addresses drawn. -/
def findBreak (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) : Finder (Memory n q × List (Fin n)) (HashCollision Sch.digest) :=
  fun w => findAuditBreak Sch D clock w.1 [] w.2

/-- The runs counted: every memory of the family with every sequence of k addresses. -/
def runs (worlds : List (Memory n q)) (k : Nat) : List (Memory n q × List (Fin n)) :=
  product worlds (seqs (List.finRange n) k)

/-- Every probe at the addresses to come after `pre` passes. -/
def Passes (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) : List (Fin n) → List (Fin n) → Prop
  | _, [] => True
  | pre, i :: l => pass M pre i = true ∧ Passes pass M (pre ++ [i]) l

theorem audits_eq (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) : ∀ (k : Nat) (pre : List (Fin n)),
    audits pass M k pre = hits (seqs (List.finRange n) k) (Passes pass M pre)
  | 0, _ => (hits.all [[]] fun l m => by rw [List.mem_singleton.mp m]; trivial).symm
  | k+1, pre => by
    rw [audits,seqs_succ,hits.flatMap]
    refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
    rw [hits_map,audits_eq pass M k]
    by_cases yes : pass M pre i = true
    · simp [Passes,yes]
    · rw [ite_eq_right (by simpa using yes)]
      exact (hits.zero _ fun l _ all => yes all.1).symm

/-- The count over an audit is a count over its runs. -/
theorem sum_audits (pass : Memory n q → List (Fin n) → Fin n → Bool) (worlds : List (Memory n q)) (k : Nat) :
    (worlds.map fun M => audits pass M k []).sum = hits (runs worlds k) fun w => Passes pass w.1 [] w.2 := by
  rw [runs,product,hits.flatMap]
  exact congrArg List.sum (List.map_congr_left fun M _ => by rw [hits_map,audits_eq])

theorem geom_le (n : Nat) : ∀ k, geom n k ≤ (n+1)^k
  | 0 => Nat.zero_le _
  | k+1 => by
    rw [geom,Nat.pow_succ,Nat.mul_comm ((n+1)^k),Nat.succ_mul,Nat.add_comm]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (geom_le n k)) (Nat.pow_pos (Nat.succ_pos n))

private theorem passes_clean (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (M : Memory n q) : ∀ l pre : List (Fin n),
    Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M pre l → findAuditBreak Sch D clock M pre l = none →
      Passes (fun M pre i => tested Sch (D pre) (fun M i => clock M pre i) M i &&
        (findProbeBreak Sch M.words (probe (D pre) (fun M i => clock M pre i) M i)).isNone) M pre l
  | [], _, _, _ => trivial
  | i :: l, pre, yes, clean => by
    rw [findAuditBreak,Option.or_eq_none_iff] at clean
    exact ⟨by simp [yes.1,clean.1],passes_clean Sch D clock M l (pre ++ [i]) yes.2 clean.2⟩

/-- **The headline on the runs with no break.** COUNT, as in `headline`: the runs on which every probe
    passes and the finder `findBreak` returns nothing are at most the share, with no κ. -/
theorem headline_unbroken (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (g c a e s k : Nat)
    (limit : ∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (addr : n+1 ≤ 2^a) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) :
    2^s * hits (runs worlds k) (fun w => Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) w.1 [] w.2 ∧
        ¬Finder.Finds (findBreak Sch D clock) w) ≤ (2^s * (n - (e+1))^k + 1) * worlds.length := by
  have count := audit D (2^g) limit worlds unique
    (fun M pre i => tested Sch (D pre) (fun M i => clock M pre i) M i &&
      (findProbeBreak Sch M.words (probe (D pre) (fun M i => clock M pre i) M i)).isNone)
    (fun M pre i ok => by
      simp only [Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
      exact (tested_sound Sch (D pre) (fun M i => clock M pre i) M i ok.1).resolve_right (by simp [ok.2])) e k
  rw [sum_audits] at count
  have count := Nat.le_trans (hits.mono (runs worlds k)
    (a := fun w => Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) w.1 [] w.2 ∧
      ¬Finder.Finds (findBreak Sch D clock) w) fun w yes =>
    passes_clean Sch D clock w.1 w.2 [] yes.1 (Option.not_isSome_iff_eq_none.mp yes.2)) count
  have h1 : n^k ≤ 2^(a*k) :=
    Nat.le_trans (Nat.pow_le_pow_left (Nat.le_of_succ_le addr) k) (Nat.le_of_eq (Nat.pow_mul ..).symm)
  have h2 : geom n k ≤ 2^(a*k) := Nat.le_trans (geom_le n k)
    (Nat.le_trans (Nat.pow_le_pow_left addr k) (Nat.le_of_eq (Nat.pow_mul ..).symm))
  have h3 : 2^S * (2^g)^n * (n*q+1)^e ≤ 2^(S + n*g + e*c) := by
    have x : (n*q+1)^e ≤ 2^(e*c) :=
      Nat.le_trans (Nat.pow_le_pow_left code e) (Nat.le_of_eq (by rw [← Nat.pow_mul,Nat.mul_comm]))
    have y : (2^g)^n = 2^(n*g) := by rw [← Nat.pow_mul,Nat.mul_comm]
    rw [y,Nat.pow_add,Nat.pow_add]
    exact Nat.mul_le_mul_left _ x
  have few : 2^s * (n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) ≤ worlds.length := by
    refine Nat.le_trans ?_ large
    refine Nat.le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul h1 (Nat.mul_le_mul h2 h3))) ?_
    rw [← Nat.pow_add,← Nat.pow_add,← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  calc 2^s * _ ≤ 2^s * ((n - (e+1))^k * worlds.length + n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) :=
        Nat.mul_le_mul_left _ count
    _ = 2^s * (n - (e+1))^k * worlds.length + 2^s * (n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) := by
        rw [Nat.mul_add,← Nat.mul_assoc (2^s)]
    _ ≤ 2^s * (n - (e+1))^k * worlds.length + worlds.length := Nat.add_le_add_left few _
    _ = (2^s * (n - (e+1))^k + 1) * worlds.length := by rw [Nat.add_mul,Nat.one_mul]

/-- **The headline's count, about the devices alone**; `headline_runs` is over runs of the graph. COUNT over
    a family of memories, each once, and every sequence of k addresses, each uniform: the pairs on which
    the attester's test passes every probe are at most a share (1 − (e+1)/n)^k + 2^-s/n^k, and κ more. Break
    returned; bounded by the finder's success κ, the pairs on which `findBreak` returns a collision of
    the digest. Hardware bound: S bits retained before each probe, at most g bits obtained before its
    deadline. Primitive idealized: the codec, without which `large` does not hold. -/
theorem headline (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (g c a e s k : Nat) {κ : Nat}
    (limit : ∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (addr : n+1 ≤ 2^a) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (succeeds : hits (runs worlds k) (Finder.Finds (findBreak Sch D clock)) ≤ κ) :
    2^s * (worlds.map fun M => audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M k []).sum ≤
      (2^s * (n - (e+1))^k + 1) * worlds.length + 2^s * κ := by
  rw [sum_audits]
  refine Nat.le_trans (Nat.mul_le_mul_left _ (Finder.charge (findBreak Sch D clock) _ _ (Nat.le_refl _) succeeds)) ?_
  rw [Nat.mul_add]
  exact Nat.add_le_add_right (headline_unbroken Sch D g c a e s k limit code addr worlds unique large clock) _

end Constructions.PoUS
