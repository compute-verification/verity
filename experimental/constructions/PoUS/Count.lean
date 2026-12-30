module

public import security.Proofs.Accounting.Space
public import constructions.Common.Count

/-! The count: the device, and how many memories it can answer at nearly every address. Three things
    are kept apart: the memory M; the state the device retains before the address, `keep M`, S bits;
    and what it obtains between the address and the deadline, `got M i`, at most G values. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Verity.Accounting Verity.Storage Verity.PoUS

/-- A memory: n words, each below q. -/
abbrev Memory (n q : Nat) := Fin n → Fin q

/-- A device. `keep`: the S bits it retains before the address. `got`: what it obtains after the
    address and before the deadline, a value in Γ: bits received, outcomes of decode tests, anything
    that varies with the memory. `answer`: its reply. Each is any function. -/
structure Device (n q S : Nat) (Γ : Type) where
  keep : Memory n q → Bits S
  got : Memory n q → Fin n → Γ
  answer : Bits S → Fin n → Γ → Fin q

variable {n q S : Nat} {Γ : Type}

/-- The device's reply at an address. -/
def Device.reply (D : Device n q S Γ) (M : Memory n q) (i : Fin n) : Fin q :=
  D.answer (D.keep M) i (D.got M i)

/-- **Few memories are answered nearly everywhere.** COUNT over a family of memories, each once; no
    assumption. The memories on which all but e addresses pass are at most 2^S · G^n · (n·q+1)^e: those
    the state, what is obtained and e corrected words determine. -/
theorem high_few (D : Device n q S Γ) (G : Nat)
    (limit : ∀ i, possibilities (fun _ : Memory n q => True) (fun M => D.got M i) G)
    (worlds : List (Memory n q)) (unique : worlds.Nodup) (pass : Memory n q → Fin n → Bool)
    (sound : ∀ M i, pass M i = true → D.reply M i = M i) (e : Nat) :
    worlds.countP (fun M => high e (pass M)) ≤ 2^S * G^n * (n*q+1)^e := by
  have key := space (X := Unit) (K := Bits S × (Fin n → Γ)) (N := 2^S * G^n)
    (worlds.map fun M => (M,())) (unique.map _ fun a b ne h => ne (congrArg Prod.fst h))
    (fun w => (D.keep w.1,D.got w.1)) (fun k i => D.answer k.1 i (k.2 i)) (fun w => pass w.1) e
    (fun w i ok => sound w.1 i ok)
    ((bits _ _).pair (patterns _ _ G fun i =>
      let ⟨xs,few,mem⟩ := limit i
      ⟨xs,few,fun w _ => mem w.1 trivial⟩))
    (fun _ _ _ _ _ _ => rfl)
  simpa [List.countP_map,Function.comp_def] using key

/-! An audit is k probes, each at a fresh address, against a device that may retain something new before each. A
    memory is high after the addresses `pre` when the device there answers all but e addresses. `high_few` bounds
    those; any other passes each probe on at most n − (e+1). -/

theorem sum_if {α : Type} (l : List α) (p : α → Bool) (c : Nat) :
    (l.map fun x => if p x then c else 0).sum = l.countP p * c := by
  rw [← sum_filter,sum_const,List.countP_eq_length_filter]

/-- The address sequences of length k after `pre` on which every probe passes. `pass M pre i`: the
    probe at address i that follows the addresses `pre` passes. -/
def audits (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) : Nat → List (Fin n) → Nat
  | 0, _ => 1
  | k+1, pre => ((List.finRange n).map fun i => if pass M pre i then audits pass M k (pre ++ [i]) else 0).sum

/-- The probes at the addresses to come after `pre`: each with the addresses before it. -/
def steps : List (Fin n) → List (Fin n) → List (List (Fin n) × Fin n)
  | _, [] => []
  | pre, i :: l => (pre,i) :: steps (pre ++ [i]) l

/-- Every probe at the addresses to come after `pre` passes. -/
def Passes (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) (pre l : List (Fin n)) : Prop :=
  ∀ x ∈ steps pre l, pass M x.1 x.2 = true

theorem passes_cons {pass : Memory n q → List (Fin n) → Fin n → Bool} {M : Memory n q} {pre l : List (Fin n)} {i : Fin n} :
    Passes pass M pre (i :: l) ↔ pass M pre i = true ∧ Passes pass M (pre ++ [i]) l := List.forall_mem_cons

theorem audits_eq (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) : ∀ (k : Nat) (pre : List (Fin n)),
    audits pass M k pre = hits (seqs (List.finRange n) k) (Passes pass M pre)
  | 0, _ => (hits.all [[]] fun l m => by rw [List.mem_singleton.mp m]; exact fun _ => nofun).symm
  | k+1, pre => by
    rw [audits,seqs_succ,hits.flatMap]
    refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
    rw [hits_map,audits_eq pass M k]
    simp only [passes_cons]
    by_cases yes : pass M pre i = true
    · simp [yes]
    · rw [ite_eq_right yes,hits.zero _ fun l _ all => yes all.1]

/-- The address sequences within k probes after `pre` after which the memory is high. -/
def highs (e : Nat) (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) : Nat → List (Fin n) → Nat
  | 0, _ => 0
  | k+1, pre => (if high e (pass M pre) then 1 else 0) +
      ((List.finRange n).map fun i => highs e pass M k (pre ++ [i])).sum

/-- The address sequences shorter than k: 1 + n + … + n^(k−1). -/
def geom (n : Nat) : Nat → Nat
  | 0 => 0
  | k+1 => 1 + n * geom n k

theorem audits_le (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q)
    (k : Nat) (pre : List (Fin n)) : audits pass M k pre ≤ n^k := by
  have size := length_seqs (List.finRange n) k
  rw [List.length_finRange] at size
  rw [audits_eq,← size]
  exact List.countP_le_length

theorem audits_split (e : Nat) (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q) :
    ∀ (k : Nat) (pre : List (Fin n)), audits pass M k pre ≤ (n - (e+1))^k + n^k * highs e pass M k pre
  | 0, _ => by simp [audits]
  | k+1, pre => by
    rcases Nat.eq_zero_or_pos n with zero | pos
    · subst zero; simp [audits]
    by_cases hi : high e (pass M pre) = true
    · refine Nat.le_trans (audits_le pass M (k+1) pre) (Nat.le_trans ?_ (Nat.le_add_left _ _))
      rw [highs]; simp only [hi,↓reduceIte]
      exact Nat.le_trans (Nat.le_of_eq (Nat.mul_one _).symm) (Nat.mul_le_mul_left _ (Nat.le_add_right 1 _))
    · have few : (List.finRange n).countP (pass M pre) ≤ n - (e+1) := by
        simp only [high,decide_eq_true_eq] at hi; omega
      rw [audits,highs]; simp only [hi,Bool.false_eq_true,↓reduceIte,Nat.zero_add]
      calc ((List.finRange n).map fun i => if pass M pre i then audits pass M k (pre ++ [i]) else 0).sum
          ≤ ((List.finRange n).map fun i => (if pass M pre i then (n - (e+1))^k else 0) +
              n^k * highs e pass M k (pre ++ [i])).sum :=
            sum_le _ fun i _ => by
              split
              · exact audits_split e pass M k _
              · exact Nat.zero_le _
        _ = (List.finRange n).countP (pass M pre) * (n - (e+1))^k +
              n^k * ((List.finRange n).map fun i => highs e pass M k (pre ++ [i])).sum := by
            rw [sum_add,sum_if,sum_mul]
        _ ≤ (n - (e+1))^(k+1) + n^(k+1) * ((List.finRange n).map fun i => highs e pass M k (pre ++ [i])).sum := by
            refine Nat.add_le_add ?_ (Nat.mul_le_mul_right _ (Nat.pow_le_pow_right pos (Nat.le_succ k)))
            rw [Nat.pow_succ,Nat.mul_comm ((n - (e+1))^k)]
            exact Nat.mul_le_mul_right _ few

theorem highs_sum (e : Nat) (pass : Memory n q → List (Fin n) → Fin n → Bool) (worlds : List (Memory n q)) (N : Nat)
    (few : ∀ pre, worlds.countP (fun M => high e (pass M pre)) ≤ N) :
    ∀ (k : Nat) (pre : List (Fin n)), (worlds.map fun M => highs e pass M k pre).sum ≤ geom n k * N
  | 0, _ => by simp [highs,sum_const,geom]
  | k+1, pre => by
    simp only [highs]
    rw [sum_add,sum_if,sum_swap,geom,Nat.add_mul,Nat.one_mul,Nat.mul_one,Nat.mul_assoc]
    refine Nat.add_le_add (few pre) (Nat.le_trans (sum_le _ (g := fun _ => geom n k * N) fun i _ =>
      highs_sum e pass worlds N few k _) ?_)
    rw [sum_const,List.length_finRange]; exact Nat.le_refl _

/-- The count over an audit from any bound N on the memories that are high after one address
    sequence. -/
theorem audit_of (e : Nat) (pass : Memory n q → List (Fin n) → Fin n → Bool) (worlds : List (Memory n q)) (N : Nat)
    (few : ∀ pre, worlds.countP (fun M => high e (pass M pre)) ≤ N) (k : Nat) :
    (worlds.map fun M => audits pass M k []).sum ≤ (n - (e+1))^k * worlds.length + n^k * (geom n k * N) := by
  refine Nat.le_trans (sum_le _ fun M _ => audits_split e pass M k []) ?_
  rw [sum_add,sum_const,sum_mul,Nat.mul_comm worlds.length]
  exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (highs_sum e pass worlds _ few k [])) _

/-- **An audit of k probes.** COUNT over a family of memories, each once, and every sequence of k
    addresses; no assumption. The pairs on which all k probes pass are at most (n − (e+1))^k a memory,
    and n^k for each memory that is high after one of the shorter address sequences. -/
theorem audit (D : List (Fin n) → Device n q S Γ) (G : Nat)
    (limit : ∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) G)
    (worlds : List (Memory n q)) (unique : worlds.Nodup) (pass : Memory n q → List (Fin n) → Fin n → Bool)
    (sound : ∀ M pre i, pass M pre i = true → (D pre).reply M i = M i) (e k : Nat) :
    (worlds.map fun M => audits pass M k []).sum ≤
      (n - (e+1))^k * worlds.length + n^k * (geom n k * (2^S * G^n * (n*q+1)^e)) :=
  audit_of e pass worlds _ (fun pre => high_few (D pre) G (limit pre) worlds unique (fun M => pass M pre)
    (fun M => sound M pre) e) k

end Constructions.PoUS
