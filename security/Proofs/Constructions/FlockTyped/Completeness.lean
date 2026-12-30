import Proofs.Constructions.FlockTyped.SessionLaw
import Proofs.Constructions.FlockTyped.Counts.Vanishing

/-! Flock's completeness, from the session's law: the honest session is rejected only on draws with a drawn outer
zerocheck coordinate equal to 1 (`completeness_of_drawn`), and over the uniform draws those are at most 2(m − 13) in
|E| of them (`hits_unlucky`, `completeness`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-! ## The draws the honest prover is run on -/

/-- The tape bits both repetitions read: level 0's salts once, every other level's once a repetition. -/
def tapeBits (saltBits : ℕ) (S : Constraints) : ℕ :=
  let sizes := (schedule S.m).map fun lv => 2 ^ lv.d * saltBits
  sizes.sum + (sizes.sum - sizes.headD 0)

theorem headD_le_sum : ∀ l : List ℕ, l.headD 0 ≤ l.sum
  | [] => le_rfl
  | a :: l => by simp

/-- A tape of `tapeBits` bits holds both repetitions' salts. -/
theorem salted_of_length (saltBits : ℕ) {S : Constraints} (w : Witness S) (long : tapeBits saltBits S ≤ w.tape.length) :
    ∀ r < 2, (w.repetition saltBits r).Salted saltBits := by
  intro r hr
  have first := headD_le_sum ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits)
  unfold tapeBits at long
  unfold Witness.Salted Witness.repetition
  simp only [List.length_append, List.length_take, List.length_drop] at long ⊢
  generalize ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).headD 0 = a at long first ⊢
  generalize ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum = b at long first ⊢
  obtain _ | _ | r := r <;> omega

variable {E : Type}

/-- A draw is well formed: both repetitions' opening coins have the schedule's lengths, and the tape holds both
    repetitions' salts. -/
def SessionDrawn (saltBits : ℕ) (S : Constraints) (d : List Bool × SessionCoins E S) : Prop :=
  d.2.first.opening.Fit S ∧ d.2.second.opening.Fit S ∧ tapeBits saltBits S ≤ d.1.length

/-- A drawn outer zerocheck coordinate is 1, in either repetition. -/
def Unlucky [OfNat E 1] {S : Constraints} (d : List Bool × SessionCoins E S) : Prop :=
  (∃ i, d.2.first.zerocheck.outer i = 1) ∨ ∃ i, d.2.second.zerocheck.outer i = 1


/-! ## The uniform draws -/

section draws
variable (elements : List E)

/-- Every number of the opening's field. -/
def wides : List (Wide E) := (Transfer.pairs elements elements).map fun p => ⟨p.1, p.2⟩

/-- Every query coin tuple of a level. -/
def queryDraws (lv : Level) : List (QueryCoins E) :=
  (seqs elements lv.queries).flatMap fun q => (seqs elements (Nat.log2 (lv.queries - 1) + 1)).flatMap fun a =>
    elements.map fun b => ⟨q, a, b⟩

/-- Every coin tuple of a level below the last, the next level `next`. -/
def foldDraws (lv next : Level) : List (FoldCoins E) :=
  (seqs (wides elements) lv.lanes).flatMap fun r =>
    (seqs ((seqs elements (next.cols + 4)).flatMap fun z => elements.map fun β => (z, β)) 2).flatMap fun sm =>
      (queryDraws elements lv).map fun q => ⟨r, sm, q⟩

/-- Every opening coin tuple of the schedule `sch`'s lengths. -/
def openingDraws (sch : List Level) (S : Constraints) : List (OpeningCoins E) :=
  (seqs elements (S.m - 7)).flatMap fun p => elements.flatMap fun b =>
    (vectors ((List.range (sch.length - 1)).map fun l => foldDraws elements (sch.getD l ⟨0, 0, 0, 0⟩)
      (sch.getD (l + 1) ⟨0, 0, 0, 0⟩))).flatMap fun f =>
      (seqs (wides elements) 4).flatMap fun r => (queryDraws elements (sch.getD (sch.length - 1) ⟨0, 0, 0, 0⟩)).map
        fun q => ⟨p, b, f, r, q⟩

def zerocheckDraws (S : Constraints) : List (ZerocheckCoins E S) :=
  (draws elements (S.m - 13)).flatMap fun o => elements.flatMap fun z => (draws elements (S.m - 6)).map fun ρ => ⟨o, z, ρ⟩

def lincheckDraws (S : Constraints) : List (LincheckCoins E S) :=
  elements.flatMap fun α => elements.flatMap fun β => elements.flatMap fun l =>
    (draws elements (S.kLog - 6)).map fun r => ⟨α, β, l, r⟩

def ringSwitchDraws (S : Constraints) : List (RingSwitchCoins E S) :=
  (draws (draws elements 7) S.claims).flatMap fun p => (draws elements S.claims).map fun b => ⟨p, b⟩

/-- Every coin tuple of a repetition after its zerocheck's, its opening's of the schedule `sch`'s lengths. -/
def laterDraws (sch : List Level) (S : Constraints) : List (LincheckCoins E S × RingSwitchCoins E S × OpeningCoins E) :=
  (lincheckDraws elements S).flatMap fun l => (ringSwitchDraws elements S).flatMap fun r =>
    (openingDraws elements sch S).map fun o => (l, r, o)

def repetitionDraws (sch : List Level) (S : Constraints) : List (RepetitionCoins E S) :=
  (zerocheckDraws elements S).flatMap fun z => (laterDraws elements sch S).map fun x => ⟨z, x.1, x.2.1, x.2.2⟩

def sessionDraws (S : Constraints) : List (SessionCoins E S) :=
  (draws (draws elements (24 + S.blocksLog)) 2).flatMap fun p =>
    (repetitionDraws elements (schedule S.m) S).flatMap fun r₁ =>
      (repetitionDraws elements (schedule S.m) S).map fun r₂ => ⟨p, r₁, r₂⟩

/-- **The uniform draws**: every tape of `tapeBits` bits with every coin tuple of the schedule's lengths. -/
def uniformDraws (saltBits : ℕ) (S : Constraints) : List (List Bool × SessionCoins E S) :=
  Transfer.pairs (seqs [false, true] (tapeBits saltBits S)) (sessionDraws elements S)

end draws


/-! ## The uniform draws are well formed -/

section drawn
variable {elements : List E}

theorem mem_vectors_getElem {A : Type} : ∀ {Xs : List (List A)} {v : List A}, v ∈ vectors Xs →
    ∀ i (h : i < v.length) (h' : i < Xs.length), v[i] ∈ Xs[i]
  | [], v, _, i, _, h' => absurd h' (Nat.not_lt_zero _)
  | X :: Xs, v, mem, i, h, h' => by
    obtain ⟨a, ha, w, hw, rfl⟩ : ∃ a ∈ X, ∃ w ∈ vectors Xs, a :: w = v := by simpa [vectors] using mem
    rcases i with _ | i
    · exact ha
    · exact mem_vectors_getElem hw i (by simpa using h) (by simpa using h')

theorem fits_queryDraws {lv : Level} {q : QueryCoins E} (mem : q ∈ queryDraws elements lv) :
    q.queries.length = lv.queries ∧ q.alpha.length = Nat.log2 (lv.queries - 1) + 1 := by
  simp only [queryDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨x, hx, y, hy, b, -, rfl⟩ := mem
  exact ⟨((mem_seqs _).mp hx).1, ((mem_seqs _).mp hy).1⟩

theorem fits_foldDraws {lv next : Level} {f : FoldCoins E} (mem : f ∈ foldDraws elements lv next) :
    f.rounds.length = lv.lanes ∧ f.samples.length = 2 ∧ (∀ zb ∈ f.samples, zb.1.length = next.cols + 4) ∧
      f.query.queries.length = lv.queries ∧ f.query.alpha.length = Nat.log2 (lv.queries - 1) + 1 := by
  simp only [foldDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨r, hr, sm, hsm, q, hq, rfl⟩ := mem
  refine ⟨((mem_seqs _).mp hr).1, ((mem_seqs _).mp hsm).1, fun zb hzb => ?_, fits_queryDraws hq⟩
  have := ((mem_seqs _).mp hsm).2 zb hzb
  simp only [List.mem_flatMap, List.mem_map] at this
  obtain ⟨z, hz, β, -, rfl⟩ := this
  exact ((mem_seqs _).mp hz).1

theorem fit_openingDraws {sch : List Level} {S : Constraints} {c : OpeningCoins E} (mem : c ∈ openingDraws elements sch S) :
    c.FitAt sch S := by
  simp only [openingDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨p, hp, b, -, f, hf, r, hr, q, hq, rfl⟩ := mem
  have len := length_of_mem_vectors hf
  simp only [List.length_map, List.length_range] at len
  refine ⟨((mem_seqs _).mp hp).1, len, fun l h => ?_, ((mem_seqs _).mp hr).1, fits_queryDraws hq⟩
  have := mem_vectors_getElem hf l h (by simpa using len ▸ h)
  simp only [List.getElem_map, List.getElem_range] at this
  exact fits_foldDraws this

theorem fit_repetitionDraws {sch : List Level} {S : Constraints} {c : RepetitionCoins E S}
    (mem : c ∈ repetitionDraws elements sch S) : c.opening.FitAt sch S := by
  simp only [repetitionDraws, laterDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨z, -, x, ⟨l, -, r, -, o, ho, rfl⟩, rfl⟩ := mem
  exact fit_openingDraws ho

/-- Every uniform draw is well formed. -/
theorem drawn_uniform (saltBits : ℕ) (S : Constraints) : ∀ d ∈ uniformDraws elements saltBits S, SessionDrawn saltBits S d := by
  intro d mem
  simp only [uniformDraws, Transfer.pairs, sessionDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨t, ht, c, ⟨p, -, r₁, h₁, r₂, h₂, rfl⟩, rfl⟩ := mem
  exact ⟨fit_repetitionDraws h₁, fit_repetitionDraws h₂, ((mem_seqs _).mp ht).1.ge⟩

end drawn


/-! ## The count -/

section count
variable {A C : Type}

/-- An event that reads only the outer factor of a product counts as its rows times the inner factor's length. -/
theorem hits_reads (xs : List A) (g : A → List C) (L : ℕ) (P : A → Prop) (Q : C → Prop) (len : ∀ a, (g a).length = L)
    (reads : ∀ a, ∀ c ∈ g a, Q c ↔ P a) : hits (xs.flatMap g) Q = hits xs P * L := by
  rw [hits.flatMap, sum_two P _ L 0 xs (fun a _ h => (hits.all _ fun c m => (reads a c m).mpr h).trans (len a))
    fun a _ h => hits.zero _ fun c m q => h ((reads a c m).mp q)]
  simp

theorem length_flatMap_const (xs : List A) (g : A → List C) (L : ℕ) (len : ∀ a, (g a).length = L) :
    (xs.flatMap g).length = xs.length * L := by
  rw [List.length_flatMap, List.map_congr_left fun a _ => len a, sum_const]

variable {F : Type} [Field F] (elements : List F) (nodup : elements.Nodup)

include nodup in
/-- Some coordinate of a draw of n coins is 1 on at most n·|elements|^(n−1) of the draws. -/
theorem hits_outer (n : ℕ) : hits (draws elements n) (fun o => ∃ i, o i = 1) ≤ n * elements.length ^ (n - 1) := by
  refine Nat.le_trans (hits.mono _ fun o ⟨i, h⟩ => ⟨i, List.mem_finRange i, h⟩)
    (Nat.le_trans (hits.union _ (List.finRange n) (fun i o => o i = 1) (fun _ => 1 * elements.length ^ (n - 1))
      fun i _ => hits_coin elements 1 n i (fun _ e => e = 1) (fun _ _ _ => rfl) fun _ => hits_one_coin elements nodup)
      (by simp))

/-- One repetition's zerocheck is unlucky. -/
def OuterOne {S : Constraints} (c : RepetitionCoins F S) : Prop := ∃ i, c.zerocheck.outer i = 1

include nodup in
/-- **One repetition**: its drawn outer coordinates hold a 1 on at most m − 13 in |elements| of its coin tuples. -/
theorem hits_outerOne (sch : List Level) (S : Constraints) :
    hits (repetitionDraws elements sch S) OuterOne * elements.length ≤
      (S.m - 13) * (repetitionDraws elements sch S).length := by
  set L := elements.length * elements.length ^ (S.m - 6)
  set later := (laterDraws elements sch S).length
  have lz : ∀ o : Fin (S.m - 13) → F, (elements.flatMap fun z => (draws elements (S.m - 6)).map fun ρ =>
      (⟨o, z, ρ⟩ : ZerocheckCoins F S)).length = L := fun o => by
    rw [length_flatMap_const _ _ (elements.length ^ (S.m - 6)) fun _ => by simp [length_draws]]
  have hz : hits (zerocheckDraws elements S) (fun z => ∃ i, z.outer i = 1) =
      hits (draws elements (S.m - 13)) (fun o => ∃ i, o i = 1) * L := by
    refine hits_reads _ _ L _ _ lz fun o z mem => ?_
    simp only [List.mem_flatMap, List.mem_map] at mem
    obtain ⟨_, -, _, -, rfl⟩ := mem
    rfl
  have hr : hits (repetitionDraws elements sch S) OuterOne = hits (zerocheckDraws elements S) (fun z => ∃ i, z.outer i = 1) *
      later := hits_reads _ _ later _ _ (fun _ => List.length_map _) fun z c mem => by
    simp only [List.mem_map] at mem
    obtain ⟨_, -, rfl⟩ := mem
    rfl
  have len : (repetitionDraws elements sch S).length = elements.length ^ (S.m - 13) * L * later := by
    rw [repetitionDraws, length_flatMap_const _ _ later fun _ => List.length_map _, zerocheckDraws,
      length_flatMap_const _ _ L lz, length_draws]
  have pow : ∀ n, n * elements.length ^ (n - 1) * elements.length = n * elements.length ^ n := fun n => by
    rcases n with _ | n
    · simp
    · rw [Nat.add_sub_cancel, pow_succ, Nat.mul_assoc]
  rw [hr, hz, len]
  calc hits (draws elements (S.m - 13)) (fun o => ∃ i, o i = 1) * L * later * elements.length
      = hits (draws elements (S.m - 13)) (fun o => ∃ i, o i = 1) * elements.length * (L * later) := by ring
    _ ≤ (S.m - 13) * elements.length ^ (S.m - 13 - 1) * elements.length * (L * later) :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (hits_outer elements nodup _))
    _ = (S.m - 13) * (elements.length ^ (S.m - 13) * L * later) := by rw [pow]; ring

/-- **Two repetitions**: if an event of one repetition's coins holds on at most k in d of them, then over every tape
    with every link point and two repetitions' coins, the event of either repetition holds on at most 2k in d. -/
theorem hits_either {T P R C : Type} (tapes : List T) (pts : List P) (reps : List R) (mk : P → R → R → C)
    (first second : C → R) (hf : ∀ p a b, first (mk p a b) = a) (hs : ∀ p a b, second (mk p a b) = b) (Bad : R → Prop)
    (k d : ℕ) (rep : hits reps Bad * d ≤ k * reps.length) :
    hits (Transfer.pairs tapes (pts.flatMap fun p => reps.flatMap fun a => reps.map (mk p a)))
      (fun x => Bad (first x.2) ∨ Bad (second x.2)) * d ≤
      2 * k * (Transfer.pairs tapes (pts.flatMap fun p => reps.flatMap fun a => reps.map (mk p a))).length := by
  set H := hits reps Bad
  set coins := pts.flatMap fun p => reps.flatMap fun a => reps.map (mk p a)
  have one : hits coins (fun c => Bad (first c)) = pts.length * (H * reps.length) := by
    rw [hits.flatMap, List.map_congr_left fun p _ => hits_reads reps _ reps.length Bad _
      (fun _ => List.length_map _) fun a c mem => by
        simp only [List.mem_map] at mem
        obtain ⟨_, -, rfl⟩ := mem
        rw [hf], sum_const]
  have two : hits coins (fun c => Bad (second c)) = pts.length * (reps.length * H) := by
    rw [hits.flatMap, List.map_congr_left fun p _ => by
      rw [hits.flatMap, List.map_congr_left fun a _ => hits_map _ _ _,
        List.map_congr_left (g := fun _ => H) fun a _ => by simp only [hs]; rfl, sum_const], sum_const]
  have pairs : ∀ Q : C → Prop, hits (Transfer.pairs tapes coins) (fun x => Q x.2) = tapes.length * hits coins Q :=
    fun Q => by
      rw [Transfer.pairs, hits.rows, List.map_congr_left (g := fun _ => hits coins Q) fun _ _ => rfl, sum_const]
  have len : (Transfer.pairs tapes coins).length = tapes.length * (pts.length * (reps.length * reps.length)) := by
    rw [Transfer.pairs, length_product,
      length_flatMap_const _ _ (reps.length * reps.length) fun _ =>
        length_flatMap_const _ _ reps.length fun _ => List.length_map _]
  have split := hits.split (Transfer.pairs tapes coins) (a := fun x => Bad (first x.2) ∨ Bad (second x.2))
    (b := fun x => Bad (first x.2)) (c := fun x => Bad (second x.2)) fun _ h => h
  rw [pairs (fun c => Bad (first c)), pairs (fun c => Bad (second c)), one, two] at split
  rw [len]
  calc _ ≤ (tapes.length * (pts.length * (H * reps.length)) + tapes.length * (pts.length * (reps.length * H))) * d :=
        Nat.mul_le_mul_right _ split
    _ = 2 * (tapes.length * pts.length * reps.length) * (H * d) := by ring
    _ ≤ 2 * (tapes.length * pts.length * reps.length) * (k * reps.length) := Nat.mul_le_mul_left _ rep
    _ = _ := by ring

include nodup in
/-- **The count**: a drawn outer coordinate is 1 on at most 2(m − 13) in |elements| of the uniform draws, the m − 13
    drawn outer coordinates of each repetition. -/
theorem hits_unlucky (saltBits : ℕ) (S : Constraints) :
    hits (uniformDraws elements saltBits S) Unlucky * elements.length ≤
      2 * (S.m - 13) * (uniformDraws elements saltBits S).length :=
  hits_either _ _ _ (fun p a b => (⟨p, a, b⟩ : SessionCoins F S)) SessionCoins.first SessionCoins.second
    (fun _ _ _ => rfl) (fun _ _ _ => rfl) OuterOne _ _ (hits_outerOne elements nodup (schedule S.m) S)

end count

/-! ## The reduction -/

section reduction
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))

include facts fixed pf in
/-- **The reduction**: on well-formed draws, the honest session is rejected only where a drawn outer coordinate is 1. -/
theorem completeness_of_drawn (correct : EncodeCorrect D eval commit constraints encode) (s : CircuitStatement D commit)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (draws : List (List Bool × SessionCoins F (constraints s))) (drawn : ∀ d ∈ draws, SessionDrawn saltBits _ d) :
    Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s draws
      (hits draws Unlucky) := by
  intro _ a rel
  refine hits.mono_mem draws fun d mem rejected => ?_
  by_contra lucky
  simp only [Unlucky, not_or, not_exists] at lucky
  obtain ⟨f₁, f₂, long⟩ := drawn d mem
  exact rejected (session_correct lagrange skip pinned facts fixed packing pf ω node leaf saltBits low D commit
    constraints encode s a d.1 d.2 (correct s a rel) h1 h2 lucky.1 lucky.2 f₁ f₂
    (salted_of_length saltBits ⟨encode s a, d.1⟩ long))

include facts fixed pf in
/-- **Completeness**: over the uniform draws of a list `elements` of distinct numbers, the honest session is rejected on
    at most 2(m − 13)·N/|elements| of the N draws. -/
theorem completeness (elements : List F) (nodup : elements.Nodup) (nonempty : elements ≠ [])
    (correct : EncodeCorrect D eval commit constraints encode) (s : CircuitStatement D commit)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) :
    Completeness D eval commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s
      (uniformDraws elements saltBits (constraints s))
      (2 * ((constraints s).m - 13) * (uniformDraws elements saltBits (constraints s)).length / elements.length) :=
  fun x a rel => Nat.le_trans (completeness_of_drawn lagrange skip pinned facts fixed packing pf ω node leaf saltBits low D
    eval commit constraints encode correct s h1 h2 _ (drawn_uniform saltBits _) x a rel)
    (hits.of_rate _ (List.length_pos_iff.mpr nonempty) (hits_unlucky elements nodup saltBits _))

end reduction

end Constructions.FlockTyped
