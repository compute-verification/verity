import constructions.ForcedReads.Ideal

/-! From the encoding to its digest, with H an idealized random function.

    The second primitive: at the read's seed, H is a uniformly random function from words to D digests.
    Its value at the read's own encoding varies over the D digests in every count here; its values at
    all other words, H0, are fixed outside. The retained value is a function of the memory alone: the
    seed is fresh, so nothing retained reads H at it. After the address the prover makes t calls,
    adaptively and in any order: calls about the memory, each with one of r answers (a forward call on
    a part, a decode), and calls to H. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Ideal

variable {n q N r D : Nat} {Call W : Type}

/-- What the prover has after some calls: the answers about the memory, and the words it hashed with
    their digests. A word is what H is called on: an encoding, or in a pass a read with one. -/
abbrev Had (r : Nat) (W : Type) (D : Nat) := List (Fin r) × List (W × Fin D)
abbrev Got (r q D : Nat) := Had r (Fin q) D

/-- One call: about the memory (left) or to H (right), chosen from what the prover has. -/
def step (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) (g : Had r W D) :
    Had r W D :=
  match ask g with
  | .inl x => (g.1 ++ [view x],g.2)
  | .inr y => (g.1,g.2 ++ [(y,H y)])

def play (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) :
    Nat → Had r W D → Had r W D
  | 0, g => g
  | t+1, g => play ask view H t (step ask view H g)

/-- The same calls with the memory's answers read from a list: no memory is needed to run it. -/
def replay (ask : Got r q D → Call ⊕ Fin q) (H : Fin q → Fin D) : Nat → List (Fin r) → Got r q D → Got r q D
  | 0, _, g => g
  | t+1, p, g =>
    match ask g with
    | .inl _ =>
      match p with
      | a :: p => replay ask H t p (g.1 ++ [a],g.2)
      | [] => g
    | .inr y => replay ask H t p (g.1,g.2 ++ [(y,H y)])

theorem replays (ask : Got r q D → Call ⊕ Fin q) (view : Call → Fin r) (H : Fin q → Fin D) :
    ∀ (t : Nat) (g : Got r q D), ∃ p : List (Fin r),
      p.length + g.1.length = (play ask view H t g).1.length ∧
      ∀ z, replay ask H t (p ++ z) g = play ask view H t g := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],by simp [play],fun _ => rfl⟩
  | succ t ih =>
    intro g
    cases h : ask g with
    | inl x =>
      obtain ⟨p,len,eq⟩ := ih (g.1 ++ [view x],g.2)
      refine ⟨view x :: p,?_,fun z => ?_⟩
      · simp only [play,step,h] at len ⊢; simp at len ⊢; omega
      · simp only [play,step,replay,h,List.cons_append]; exact eq z
    | inr y =>
      obtain ⟨p,len,eq⟩ := ih (g.1,g.2 ++ [(y,H y)])
      exact ⟨p,by simpa only [play,step,h] using len,fun z => by simpa only [play,step,replay,h] using eq z⟩

theorem hashed_le (ask : Got r q D → Call ⊕ Fin q) (H : Fin q → Fin D) :
    ∀ (t : Nat) (p : List (Fin r)) (g : Got r q D), (replay ask H t p g).2.length ≤ g.2.length + t := by
  intro t
  induction t with
  | zero => exact fun _ _ => Nat.le_refl _
  | succ t ih =>
    intro p g
    cases h : ask g with
    | inl x =>
      cases p with
      | nil => simp only [replay,h]; omega
      | cons a p => simp only [replay,h]; exact Nat.le_trans (ih _ _) (by simp)
    | inr y => simp only [replay,h]; exact Nat.le_trans (ih _ _) (by simp; omega)

theorem kept (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H : W → Fin D) :
    ∀ (t : Nat) (g : Had r W D) (c : W × Fin D), c ∈ g.2 → c ∈ (play ask view H t g).2 := by
  intro t
  induction t with
  | zero => exact fun _ _ m => m
  | succ t ih =>
    intro g c m
    refine ih _ c ?_
    unfold step
    split <;> simp [m]

/-- A prover that never hashes the word x runs the same whatever H is at x. -/
theorem unasked [DecidableEq W] (ask : Had r W D → Call ⊕ W) (view : Call → Fin r) (H0 : W → Fin D) (x : W)
    (v : Fin D) : ∀ (t : Nat) (g : Had r W D), x ∉ (play ask view H0 t g).2.map Prod.fst →
      play ask view (fun y => if y = x then v else H0 y) t g = play ask view H0 t g := by
  intro t
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih =>
    intro g miss
    have same : step ask view (fun y => if y = x then v else H0 y) g = step ask view H0 g := by
      unfold step
      cases h : ask g with
      | inl _ => rfl
      | inr y =>
        have : y ≠ x := fun eq => miss (List.mem_map.mpr ⟨(y,H0 y),
          kept ask view H0 t _ _ (by simp [step,h]),eq⟩)
        simp [this]
    rw [play,same]
    exact ih _ miss

private theorem length_flatMap_le {A B : Type} (f : A → List B) (c : Nat) (le : ∀ a, (f a).length ≤ c) :
    ∀ l : List A, (l.flatMap f).length ≤ l.length * c := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih => have := le a; simp only [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul]; omega

theorem split {A B : Type} (ys : List B) (P : A × B → Bool) (Q : A → Bool) (c : Nat)
    (rare : ∀ a, Q a = false → ys.countP (fun b => P (a,b)) ≤ c) : ∀ xs : List A,
    (xs.flatMap fun a => ys.map (Prod.mk a)).countP P ≤ xs.countP Q * ys.length + xs.length * c := by
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have all := List.countP_le_length (l := ys) (p := fun b => P (a,b))
    have few := rare a
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,List.length_cons,
      Nat.succ_mul,Nat.add_mul,Function.comp_def] at ih ⊢
    cases h : Q a <;> simp [h] at few ⊢ <;> omega

theorem length_reads (stores : List (Fin n → Fin q)) : (reads stores).length = stores.length * n := by
  induction stores with
  | nil => simp [reads]
  | cons E stores ih =>
    simp only [reads,List.flatMap_cons,List.length_append,List.length_map,List.length_finRange,
      List.length_cons,Nat.succ_mul] at ih ⊢
    omega

/-- **C. From the encoding to its digest.** Over the memories, the n addresses and the D values of H at
    the read's encoding: a prover that retains one of N values and after the address makes t calls, of
    which at most T about the memory, answers with the digest H(s, E_i) on at most
    D·((n − (e+1))·#memories + (e+1)·N·(r^T·t)^n·(n·q+1)^e) + #memories·n executions. So the answered
    share is at most that of a prover who names r^T·t candidates for the encoding, plus 1/D: either a
    call to H was at the encoding, which then is one of the t words hashed in a run that the retained
    value and the at most T answers determine, or the answer does not depend on the digest and is right
    for one digest in D. A count over executions. Hypotheses: the idealized permutation and the
    idealized random function H at a fresh seed; `budget` is the prover's number of calls. -/
theorem hashed (stores : List (Fin n → Fin q)) (unique : stores.Nodup) (seen : (Fin n → Fin q) → Fin N)
    (view : (Fin n → Fin q) → Call → Fin r) (H0 : Fin q → Fin D)
    (ask : Fin N → Fin n → Got r q D → Call ⊕ Fin q) (out : Fin N → Fin n → Got r q D → Fin D)
    (T t e : Nat) (pos : 0 < r)
    (budget : ∀ E i, (play (ask (seen E) i) (view E) H0 t ([],[])).1.length ≤ T) :
    ((reads stores).flatMap fun u => (List.finRange D).map (Prod.mk u)).countP (fun x =>
        x.2 == out (seen x.1.1) x.1.2 (play (ask (seen x.1.1) x.1.2) (view x.1.1)
          (fun y => if y = x.1.1 x.1.2 then x.2 else H0 y) t ([],[]))) ≤
      ((n-(e+1)) * stores.length + (e+1) * (N * (r^T * t)^n * (n*q+1)^e)) * D + stores.length * n := by
  let cand (k : Fin N) (i : Fin n) : List (Fin q) :=
    (lists r T).flatMap fun p => (replay (ask k i) H0 t p ([],[])).2.map Prod.fst
  have short : ∀ k i, (cand k i).length ≤ r^T * t := fun k i => by
    have := length_flatMap_le (fun p => (replay (ask k i) H0 t p ([],[])).2.map Prod.fst) t
      (fun p => by simpa using hashed_le (ask k i) H0 t p ([],[])) (lists r T)
    rwa [length_lists] at this
  refine Nat.le_trans (split (List.finRange D) _
    (fun u : (Fin n → Fin q) × Fin n => (cand (seen u.1) u.2).contains (u.1 u.2)) 1 (fun u no => ?_)
    (reads stores)) ?_
  rotate_left
  · rw [List.length_finRange,length_reads,Nat.mul_one]
    exact Nat.add_le_add_right (Nat.mul_le_mul_right D (listed stores unique seen cand _ short e)) _
  · obtain ⟨p,len,eq⟩ := replays (ask (seen u.1) u.2) (view u.1) H0 t ([],[])
    have fits := budget u.1 u.2
    have miss : u.1 u.2 ∉ (play (ask (seen u.1) u.2) (view u.1) H0 t ([],[])).2.map Prod.fst := by
      intro m
      rw [← eq (List.replicate (T - p.length) ⟨0,pos⟩)] at m
      have : u.1 u.2 ∈ cand (seen u.1) u.2 := List.mem_flatMap.mpr
        ⟨_,mem_lists _ (by simp at len ⊢; omega),m⟩
      simp [this] at no
    have fixed : ∀ v : Fin D, play (ask (seen u.1) u.2) (view u.1) (fun y => if y = u.1 u.2 then v else H0 y)
        t ([],[]) = play (ask (seen u.1) u.2) (view u.1) H0 t ([],[]) :=
      fun v => unasked _ _ H0 _ v t _ miss
    simp only [fixed]
    exact List.nodup_iff_count.mp (List.nodup_finRange D) _

/-- Every execution of a read: a memory, an address and the value of H at the read's encoding. -/
def digests (stores : List (Fin n → Fin q)) (D : Nat) : List (((Fin n → Fin q) × Fin n) × Fin D) :=
  (reads stores).flatMap fun u => (List.finRange D).map (Prod.mk u)

/-- The prover of `hashed` answers the read u with the digest v. -/
def answers (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r) (H0 : Fin q → Fin D)
    (ask : Fin N → Fin n → Got r q D → Call ⊕ Fin q) (out : Fin N → Fin n → Got r q D → Fin D) (t : Nat)
    (x : ((Fin n → Fin q) × Fin n) × Fin D) : Bool :=
  x.2 == out (seen x.1.1) x.1.2 (play (ask (seen x.1.1) x.1.2) (view x.1.1)
    (fun y => if y = x.1.1 x.1.2 then x.2 else H0 y) t ([],[]))

/-- **The missing claim, with the codec's permutation and H idealized.** For a family of at least 2^B
    memories: every prover that retains `space` bits, any function of the memory, and after the read's
    address makes t calls, of which at most T about the memory with one of r answers each (a forward
    call on a part of b bits has 2^b; a decode has two), where r^T·t ≤ 2^a, answers with the digest on
    a share of executions at most 1 − (e+1)/n · (1 − 2^-s) + 1/D, for every e < n and s with
    space + a·n + c·e + s ≤ B. A count over executions: the memories, the addresses, and H at the read's
    encoding. It says that retained bits and the bits of answers after the seed add up to the
    encodings' bits; it is silent about any computation that makes no call, which costs nothing here,
    so it says of a concrete codec only what survives replacing its permutation by a random one. -/
def RegionIdeal (stores : List (Fin n → Fin q)) (D : Nat) : Prop :=
  ∀ (Call : Type) (r space a c s B T t e : Nat) (seen : (Fin n → Fin q) → Fin (2^space))
    (view : (Fin n → Fin q) → Call → Fin r) (H0 : Fin q → Fin D)
    (ask : Fin (2^space) → Fin n → Got r q D → Call ⊕ Fin q)
    (out : Fin (2^space) → Fin n → Got r q D → Fin D), 0 < r →
    (∀ E i, (play (ask (seen E) i) (view E) H0 t ([],[])).1.length ≤ T) →
    r^T * t ≤ 2^a → n*q+1 ≤ 2^c → space + a*n + c*e + s ≤ B → 2^B ≤ stores.length → e+1 ≤ n →
    (digests stores D).countP (answers seen view H0 ask out t) * 2^s +
        D * ((e+1) * (2^s-1) * stores.length) ≤
      D * (n * 2^s * stores.length) + stores.length * n * 2^s

/-- **It holds.** By kind: two idealized primitives, the permutation (error: the share above, which is
    below one exactly when retained and answered bits fall short of the encodings') and H (error 1/D);
    nothing about the prover but its number of calls. -/
theorem region_ideal (stores : List (Fin n → Fin q)) (unique : stores.Nodup) (D : Nat) :
    RegionIdeal stores D := by
  intro Call r space a c s B T t e seen view H0 ask out pos budget cands word sum whole le
  have count := Nat.mul_le_mul_right (2^s) (hashed stores unique seen view H0 ask out T t e pos budget)
  have part := Nat.mul_le_mul_left D
    (share (Nat.le_refl _) (bits (Nat.le_refl (2^space)) cands word sum whole) le)
  unfold digests answers
  generalize List.countP _ _ = A at *
  generalize (n-(e+1)) * stores.length + (e+1) * (2^space * (r^T*t)^n * (n*q+1)^e) = X at *
  rw [Nat.mul_add] at part
  rw [Nat.add_mul] at count
  have : D * (X * 2^s) = X * D * 2^s := by ac_rfl
  omega

/-- **What consumes it**: a prover that answers every execution of a read, with more than 2n digests,
    has retained bits and answered bits a block that reach the encodings' bits. -/
theorem space_or_calls {stores : List (Fin n → Fin q)} {D : Nat} (region : RegionIdeal stores D)
    (some : stores ≠ []) {Call : Type} {r space a c B T t : Nat} (seen : (Fin n → Fin q) → Fin (2^space))
    (view : (Fin n → Fin q) → Call → Fin r) (H0 : Fin q → Fin D)
    (ask : Fin (2^space) → Fin n → Got r q D → Call ⊕ Fin q)
    (out : Fin (2^space) → Fin n → Got r q D → Fin D) (pos : 0 < r)
    (budget : ∀ E i, (play (ask (seen E) i) (view E) H0 t ([],[])).1.length ≤ T)
    (cands : r^T * t ≤ 2^a) (word : n*q+1 ≤ 2^c) (whole : 2^B ≤ stores.length) (one : 0 < n)
    (many : 2 * n < D)
    (all : (digests stores D).countP (answers seen view H0 ask out t) = stores.length * n * D) :
    B < space + a*n + 1 := by
  refine Nat.lt_of_not_le fun sum => ?_
  have := region Call r space a c 1 B T t 0 seen view H0 ask out pos budget cands word
    (by omega) whole (by omega)
  rw [all] at this
  have len := List.length_pos_iff.mpr some
  have e0 : D * ((0+1) * (2^1-1) * stores.length) = D * stores.length := by simp
  have e1 : D * (n * 2^1 * stores.length) = stores.length * n * D * 2^1 := by
    simp only [Nat.pow_one]; ac_rfl
  have e2 : stores.length * n * 2^1 = 2 * n * stores.length := by simp only [Nat.pow_one]; ac_rfl
  rw [e0,e1,e2] at this
  have := Nat.le_of_add_le_add_left this
  exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le many (Nat.le_of_mul_le_mul_right this len))

end Verity.ForcedReads.Ideal
