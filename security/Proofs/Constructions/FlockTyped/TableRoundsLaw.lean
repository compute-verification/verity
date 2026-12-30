import constructions.FlockTyped.LoopBehaviour
import constructions.FlockTyped.Loop
import Proofs.Constructions.FlockTyped.Counts.Rounds

/-! The laws of a sumcheck's rounds on two tables, from the one step the lincheck and the zerocheck each prove
(`Moves`): the honest messages end at the claim about the folded tables (`Moves.rounds`), the true claim after any coins
moves as the verifier's does (`Moves.trueClaim`), and a false claim in with a true claim out turns true at some round
(`rounds_flip`), which it does at few of the round's coins (`Moves.few`); so messages that read only earlier coins turn a
false claim true on few draws (`Moves.sound`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## The verifier's claim, round by round -/

section claims
variable {E A M : Type} {n : ℕ}

/-- The claim after the first i rounds from c, moved by `next` with the messages g at the coins r. -/
def claims (next : Fin n → A → M → E → A) (g : Fin n → M) (r : Fin n → E) (c : A) (i : ℕ) : A :=
  ((List.finRange n).take i).foldl (fun a j => next j a (g j) (r j)) c

theorem claims_succ (next : Fin n → A → M → E → A) (g : Fin n → M) (r : Fin n → E) (c : A) {i : ℕ} (h : i < n) :
    claims next g r c (i + 1) = next ⟨i, h⟩ (claims next g r c i) (g ⟨i, h⟩) (r ⟨i, h⟩) := by
  simp [claims, List.take_add_one, List.foldl_append, h]

/-- The first round, then the rest. -/
theorem claims_cons (next : Fin (n + 1) → A → M → E → A) (g : Fin (n + 1) → M) (r : Fin (n + 1) → E) (c : A) (i : ℕ) :
    claims next g r c (i + 1) =
      claims (fun j => next j.succ) (fun j => g j.succ) (fun j => r j.succ) (next 0 c (g 0) (r 0)) i := by
  simp [claims, List.finRange_succ, List.take_succ_cons, ← List.map_take, List.foldl_map]

theorem claims_all (next : Fin n → A → M → E → A) (g : Fin n → M) (r : Fin n → E) (c : A) :
    claims next g r c n = Fin.foldl n (fun a j => next j a (g j) (r j)) c := by
  rw [Fin.foldl_eq_finRange_foldl, claims, List.take_of_length_le (by simp)]

theorem lt_of_mem_take {i : ℕ} {j : Fin n} (mem : j ∈ (List.finRange n).take i) : j.val < i := by
  obtain ⟨k, hk, rfl⟩ := List.mem_take_iff_getElem.mp mem
  simp only [List.getElem_finRange]; simp at hk ⊢; omega

/-- The claim after i rounds reads the messages and coins of those rounds alone. -/
theorem claims_congr (next : Fin n → A → M → E → A) {g g' : Fin n → M} {r r' : Fin n → E} (c : A) (i : ℕ)
    (agree : ∀ j : Fin n, j.val < i → g j = g' j ∧ r j = r' j) : claims next g r c i = claims next g' r' c i := by
  refine List.foldl_ext _ _ _ fun a j hj => ?_
  obtain ⟨hg, hr⟩ := agree j (lt_of_mem_take hj)
  rw [hg, hr]

theorem before_congr {r r' : Fin n → E} {i : ℕ} (agree : ∀ j : Fin n, j.val < i → r j = r' j) :
    before r i = before r' i :=
  List.map_congr_left fun j hj => agree j (lt_of_mem_take hj)

end claims

/-! ## The rounds on the tables -/

section laws
variable {X E : Type} (half : ℕ → E → (ℕ → E) → ℕ → E) (message : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E × E)
  (move : X → E → E × E → E → E) (claim : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E) (good : X → Prop)

/-- One round at a good coordinate moves the claim about two tables to the claim about their halves. -/
def Moves : Prop := ∀ (n : ℕ) (x : Fin (n + 1) → X), good (x 0) → ∀ (e : E) (a b : ℕ → E),
  move (x 0) (claim (n + 1) x a b) (message n (fun i => x i.succ) a b) e =
    claim n (fun i => x i.succ) (half n e a) (half n e b)

/-- The true claim after the coins l, with n rounds in all, on the tables a and b. -/
def trueClaim : (n : ℕ) → (Fin n → X) → List E → (ℕ → E) → (ℕ → E) → E
  | n, x, [], a, b => claim n x a b
  | 0, x, _ :: _, a, b => claim 0 x a b
  | n + 1, x, e :: l, a, b => trueClaim n (fun i => x i.succ) l (half n e a) (half n e b)

theorem trueClaim_nil (n : ℕ) (x : Fin n → X) (a b : ℕ → E) : trueClaim half claim n x [] a b = claim n x a b := by
  cases n <;> rfl

/-- After every coin the true claim is the claim about the folded tables. -/
theorem trueClaim_before : ∀ (n : ℕ) (x : Fin n → X) (r : Fin n → E) (a b : ℕ → E),
    trueClaim half claim n x (before r n) a b = claim 0 (fun i => i.elim0) (foldRounds half n r a) (foldRounds half n r b)
  | 0, x, r, a, b => (trueClaim_nil half claim 0 x a b).trans (congrArg (claim 0 · a b) (funext fun i => i.elim0))
  | n + 1, x, r, a, b => by rw [before_cons]; exact trueClaim_before n _ _ _ _

variable {half message move claim good}

/-- The true claim moves, on the honest message, as the verifier's claim does. -/
theorem Moves.trueClaim [Zero E] (moves : Moves half message move claim good) : ∀ (n : ℕ) (x : Fin n → X),
    (∀ i, good (x i)) → ∀ (l : List E) (e : E) (a b : ℕ → E) (h : l.length < n),
    trueClaim half claim n x (l ++ [e]) a b = move (x ⟨l.length, h⟩) (trueClaim half claim n x l a b)
      ((replyRounds half message n x l a b).getD (0, 0)) e
  | 0, _, _, _, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, x, ok, [], e, a, b, _ => by
    rw [List.nil_append, trueClaim_nil]
    exact (trueClaim_nil ..).trans (moves n x (ok 0) e a b).symm
  | n + 1, x, ok, _ :: l, e, a, b, h =>
    Moves.trueClaim moves n (fun i => x i.succ) (fun _ => ok _) l e _ _ (by simp at h; omega)

/-- **Completeness.** On the honest messages the rounds end at the claim about the folded tables. -/
theorem Moves.rounds (moves : Moves half message move claim good) : ∀ (n : ℕ) (x : Fin n → X) (r : Fin n → E)
    (a b : ℕ → E), (∀ i, good (x i)) → moveRounds move x (claim n x a b) (sentRounds half message n x r a b) r =
      claim 0 (fun i => i.elim0) (foldRounds half n r a) (foldRounds half n r b)
  | 0, x, r, a, b, _ => congrArg (claim 0 · a b) (funext fun i => i.elim0)
  | n + 1, x, r, a, b, ok => by
    rw [moveRounds_succ]
    refine (congrArg (fun c => moveRounds move _ c _ _) (moves n x (ok 0) (r 0) a b)).trans ?_
    exact Moves.rounds moves n _ _ _ _ fun i => ok i.succ

/-- From two different claims, the next claims at a good coordinate agree at no more than k coins. -/
def Apart (move : X → E → E × E → E → E) (good : X → Prop) (elements : List E) (k : ℕ) : Prop :=
  ∀ y, good y → ∀ (c c' : E) (m m' : E × E), c ≠ c' → hits elements (fun e => move y c m e = move y c' m' e) ≤ k

/-- **A round's event**: from a false claim before round i, the claim after it is true at no more than k values of the
round's coin. -/
theorem Moves.few [Zero E] (moves : Moves half message move claim good) {elements : List E} {k : ℕ}
    (apart : Apart move good elements k) {n : ℕ} (x : Fin n → X) (ok : ∀ i, good (x i)) (a b : ℕ → E) (l : List E)
    (i : Fin n) (hl : l.length = i) (c : E) (g : E × E) (ne : c ≠ FlockTyped.trueClaim half claim n x l a b) :
    hits elements (fun e => move (x i) c g e = FlockTyped.trueClaim half claim n x (l ++ [e]) a b) ≤ k := by
  obtain ⟨i, hi⟩ := i
  simp only at hl
  subst hl
  refine Nat.le_trans (hits.mono _ fun e h => ?_) (apart (x ⟨l.length, hi⟩) (ok _) c _ g ((replyRounds half message n x l a b).getD (0, 0)) ne)
  rwa [moves.trueClaim n x ok l e a b hi] at h

/-- **The rounds are sound for any messages that read only the coins before them** (`causal`): over the draws of n coins,
a false claim ends at the claim about the folded tables on at most n·k·|elements|^(n−1). -/
theorem Moves.sound [Zero E] (moves : Moves half message move claim good) {elements : List E} {k : ℕ}
    (apart : Apart move good elements k) {n : ℕ} (x : Fin n → X) (ok : ∀ i, good (x i)) (a b : ℕ → E) (c : E)
    (m : (Fin n → E) → Fin n → E × E)
    (causal : ∀ (i : Fin n) r r', (∀ j : Fin n, j.val < i.val → r j = r' j) → m r i = m r' i)
    (wrong : c ≠ claim n x a b) :
    hits (draws elements n) (fun r => moveRounds move x c (m r) r =
      claim 0 (fun i => i.elim0) (foldRounds half n r a) (foldRounds half n r b)) ≤ n * (k * elements.length ^ (n - 1)) := by
  have count := rounds_sound elements k (fun r i => some (claims (fun i => move (x i)) (m r) r c i))
    (fun r i => FlockTyped.trueClaim half claim n x (before r i) a b) (fun r i => some (m r i))
    (fun r i => (replyRounds half message n x (before r i) a b).getD (0, 0)) (fun i => move (x i))
    (fun r i => congrArg some (claims_succ _ _ _ _ i.isLt))
    (fun r i => by
      have h := moves.trueClaim n x ok (before r i) (r i) a b (by rw [length_before r (Nat.le_of_lt i.isLt)]; exact i.isLt)
      simp only [length_before r (Nat.le_of_lt i.isLt)] at h
      rw [before_succ, h])
    (fun i r r' agree => ⟨congrArg some (claims_congr _ c i fun j hj =>
        ⟨causal j r r' fun l hl => agree l (hl.trans hj), agree j hj⟩), congrArg some (causal i r r' agree),
      by rw [before_congr agree], by rw [before_congr agree]⟩)
    fun i => apart (x i) (ok i)
  rw [sum_const, List.length_finRange] at count
  refine Nat.le_trans (hits.mono _ fun r h => ⟨fun e => wrong ?_, congrArg some ?_⟩) count
  · exact (Option.some.inj e).trans (trueClaim_nil half claim n x a b)
  · exact ((claims_all _ _ _ _).trans h).trans (trueClaim_before half claim n x r a b).symm

variable (half claim) in
/-- **A false claim in and a true claim out turn true at some round**, whatever the messages. -/
theorem rounds_flip {n : ℕ} (next : Fin n → E → E × E → E → E) (x : Fin n → X) (a b : ℕ → E) (g : Fin n → E × E)
    (r : Fin n → E) (c : E) (wrong : c ≠ claim n x a b)
    (out : Fin.foldl n (fun c i => next i c (g i) (r i)) c = trueClaim half claim n x (before r n) a b) :
    ∃ i : Fin n, claims next g r c i ≠ trueClaim half claim n x (before r i) a b ∧
      claims next g r c (i + 1) = trueClaim half claim n x (before r (i + 1)) a b := by
  obtain ⟨i, hi, f, t⟩ := flip (fun i => claims next g r c i = trueClaim half claim n x (before r i) a b) n
    (fun h => wrong (h.trans (trueClaim_nil half claim n x a b))) ((claims_all next g r c).trans out)
  exact ⟨⟨i, hi⟩, f, t⟩

end laws

end Constructions.FlockTyped
