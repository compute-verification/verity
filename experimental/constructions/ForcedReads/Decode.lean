import constructions.ForcedReads.Joined

/-! Decode calls against the true inverse of a key's permutation.

    `Ideal.decoded` answers a decode off the block's encoding with a value fixed outside the count.
    Here the inverse is a permutation's: at key j it is ρ_j after exchanging E_j and one hidden word,
    the word that ρ_j sends to the block's data. The two runs are the same unless a call names the
    hidden word; how often a device finds it is the one count left open (`Search`). -/
set_option autoImplicit false
namespace Verity.ForcedReads.Ideal
open Verity.PoUS

variable {n q N : Nat}

/-- `decoded`'s inverse with its values: the block's data on its encoding, ρ elsewhere. -/
def offEncoding (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (E : Fin n → Fin q) (c : Fin n × Fin q) : Fin q :=
  if c.2 = E c.1 then d c.1 else ρ c.1 c.2

/-- The true inverse: as above, but the hidden word of the key goes where ρ sends the encoding. -/
def trueInverse (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden : Fin n → Fin q) (E : Fin n → Fin q)
    (c : Fin n × Fin q) : Fin q :=
  if c.2 = E c.1 then d c.1 else if c.2 = hidden c.1 then ρ c.1 (E c.1) else ρ c.1 c.2

/-- **It is a permutation's inverse**: ρ_j after exchanging E_j and the hidden word, when ρ_j sends the
    hidden word to the block's data; so it is a bijection when ρ_j is, and it sends E_j to the data. -/
theorem trueInverse_eq (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (at_ : ∀ j, ρ j (hidden j) = d j) (c : Fin n × Fin q) :
    trueInverse d ρ hidden E c =
      ρ c.1 (if c.2 = E c.1 then hidden c.1 else if c.2 = hidden c.1 then E c.1 else c.2) := by
  unfold trueInverse
  split
  · exact (at_ _).symm
  · split <;> rfl

/-- Runs against two oracles that agree on every call of the first are the same. -/
theorem run_congr {Call : Type} {r : Nat} (ask : List (Fin r) → Call) (A B : Call → Fin r) : ∀ T : Nat,
    (∀ i, i < T → A (ask (run ask A i)) = B (ask (run ask A i))) → run ask A T = run ask B T
  | 0, _ => rfl
  | T+1, same => by
    have ih := run_congr ask A B T fun i lt => same i (by omega)
    rw [run,run,← ih,same T (by omega)]

/-- The run against `decoded`'s inverse calls a key's hidden word, off the encoding. -/
def finds (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) (T : Nat) : Bool :=
  (List.range T).any fun i =>
    let c := ask (run ask (offEncoding d ρ E) i)
    decide (c.2 = hidden c.1 ∧ c.2 ≠ E c.1)

/-- **The two runs are one unless the hidden word is called.** ONE execution; no assumption. -/
theorem same_unless_found (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) (T : Nat) (no : finds d ρ hidden E ask T = false) :
    run ask (trueInverse d ρ hidden E) T = run ask (offEncoding d ρ E) T := by
  refine (run_congr ask _ _ T fun i lt => ?_).symm
  have := List.any_eq_false.mp no i (List.mem_range.mpr lt)
  simp only [decide_eq_true_eq,not_and,Decidable.not_not] at this
  generalize ask (run ask (offEncoding d ρ E) i) = c at this
  show offEncoding d ρ E c = trueInverse d ρ hidden E c
  unfold offEncoding trueInverse
  by_cases at_ : c.2 = E c.1
  · simp [at_]
  · have : ¬ c.2 = hidden c.1 := fun h => at_ (this h)
    simp [at_,this]

/-- The answers of `decoded`'s inverse, rebuilt from the bits "the word is the encoding". -/
def values (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (ask : List (Fin q) → Fin n × Fin q)
    (bits : List (Fin 2)) : List (Fin q) :=
  bits.foldl (fun got bit => got ++ [if bit = 1 then d (ask got).1 else ρ (ask got).1 (ask got).2]) []

theorem values_run (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) : ∀ T : Nat,
    values d ρ ask (run (fun bits => ask (values d ρ ask bits)) (fun c => if c.2 = E c.1 then 1 else 0) T) =
      run ask (offEncoding d ρ E) T
  | 0 => rfl
  | T+1 => by
    have ih := values_run d ρ E ask T
    rw [run,run,values,List.foldl_append,← values,ih]
    simp only [List.foldl_cons,List.foldl_nil,offEncoding]
    split <;> simp

/-- **Decodes against the true inverse.** A COUNT over executions: a read (a memory of the family and
    an address) and the rest ρ of the keys' inverse permutations, out of any list `rests`. The device
    retains `seen E`, makes t decode calls answered by the true inverse, and answers the read. The
    reads answered with the block's encoding number at most `decoded`'s count for every ρ, and the
    executions on which a call of the run against `decoded`'s inverse names the hidden word. The device
    is a function of the answers alone, not of ρ. Hypothesis: the idealized permutation, in this
    form: its inverse at key j is ρ_j after exchanging E_j and the hidden word. -/
theorem decoded_true (stores : List (Fin n → Fin q)) (unique : stores.Nodup) (seen : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin q) → Fin n × Fin q) (out : Fin N → Fin n → List (Fin q) → Fin q)
    (d : Fin n → Fin q) (rests : List (Fin n → Fin q → Fin q))
    (hidden : (Fin n → Fin q → Fin q) → Fin n → Fin q) (t e : Nat) :
    ((reads stores).flatMap fun u => rests.map (Prod.mk u)).countP (fun x => out (seen x.1.1) x.1.2
        (run (ask (seen x.1.1) x.1.2) (trueInverse d x.2 (hidden x.2) x.1.1) t) == x.1.1 x.1.2) ≤
      rests.length * ((n-(e+1)) * stores.length + (e+1) * (N * (2^t)^n * (n*q+1)^e)) +
      ((reads stores).flatMap fun u => rests.map (Prod.mk u)).countP (fun x =>
        finds d x.2 (hidden x.2) x.1.1 (ask (seen x.1.1) x.1.2) t) := by
  refine Nat.le_trans (List.countP_mono_left (p := _) (q := fun x =>
    (out (seen x.1.1) x.1.2 (run (ask (seen x.1.1) x.1.2) (offEncoding d x.2 x.1.1) t) == x.1.1 x.1.2) ||
      finds d x.2 (hidden x.2) x.1.1 (ask (seen x.1.1) x.1.2) t) fun x _ ok => ?_)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right ?_ _))
  · cases no : finds d x.2 (hidden x.2) x.1.1 (ask (seen x.1.1) x.1.2) t
    · rw [same_unless_found d x.2 (hidden x.2) x.1.1 _ t no] at ok
      simp [ok]
    · simp
  · refine count_cols _ _ _ _ _ fun ρ _ => ?_
    have := decoded stores unique seen (fun k i bits => ask k i (values d ρ (ask k i) bits))
      (fun k i bits => out k i (values d ρ (ask k i) bits)) t e
    simpa only [values_run] using this

/-- **The count left open**: a device that makes t decode calls names a key's hidden word on at most
    `found` of the executions. For `rests` every sequence of n permutations of the q words, each once,
    and `hidden ρ j` the word that ρ_j sends to d j, the bound to prove is
    found · (q − t) ≤ t · (#reads · #rests): each call names the hidden word of its key with probability
    at most 1/(q − t), since the answers so far are values of ρ off it. It needs the list of the
    permutations of Fin q and a count of its fibers, which Core does not have. -/
def Search (stores : List (Fin n → Fin q)) (seen : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin q) → Fin n × Fin q) (d : Fin n → Fin q)
    (rests : List (Fin n → Fin q → Fin q)) (hidden : (Fin n → Fin q → Fin q) → Fin n → Fin q) (t found : Nat) : Prop :=
  ((reads stores).flatMap fun u => rests.map (Prod.mk u)).countP (fun x =>
    finds d x.2 (hidden x.2) x.1.1 (ask (seen x.1.1) x.1.2) t) ≤ found

end Verity.ForcedReads.Ideal
