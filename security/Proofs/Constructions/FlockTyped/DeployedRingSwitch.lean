import Proofs.Constructions.FlockTyped.Deployed
import Proofs.Constructions.FlockTyped.RingSwitchPhase
import Proofs.Flock.Soundness.Refine.OpeningConverse

/-! The deployed ring switch (`Flock.ringSwitch`) against the typed check on the same slices and the same recorded coins:
the same equations decide acceptance (`ringSwitch_accepts`, `ringSwitch_of_checks`), and what it hands its opening, the
total and the switched claims, is the typed batched claim's total and the typed coins and points. The deployed packing
is the words' bits and monomials (`packing`), with the facts the law takes (`packing_facts`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 Round Switched)

/-- **The deployed packing**: bit v of a word, and the monomial x^v. -/
def packing : Packing F128 where
  bit e v := e.bit v.val
  basis v := F128.monomial v.val

theorem unpack_bit (a : F128) (u : Fin 128) :
    FlockLevel3.unpack (read a) u = if a.bit u.val then 1 else 0 := unpack_fOf a u

theorem packing_facts : PackingFacts packing where
  bit_add a b u := by
    have h := congrFun (map_add FlockLevel3.unpackHom (read a) (read b)) u
    rw [← map_add read] at h
    change FlockLevel3.unpack (read (a + b)) u = FlockLevel3.unpack (read a) u + FlockLevel3.unpack (read b) u at h
    rw [unpack_bit, unpack_bit, unpack_bit] at h
    change (a + b).bit u.val = (a.bit u.val ^^ b.bit u.val)
    generalize (a + b).bit u.val = x at h ⊢
    generalize a.bit u.val = y at h ⊢
    generalize b.bit u.val = w at h ⊢
    revert h x y w
    decide
  bit_pack b u := by
    have e : read (packing.pack b) = FlockLevel3.pack fun v => if b v then 1 else 0 := by
      rw [pack_eq, map_sum, pack_eq_sum]
      refine Finset.sum_congr rfl fun v _ => ?_
      cases b v
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact map_zero read
      · simp only [↓reduceIte, packing]; rfl
    have h := congrFun (congrArg FlockLevel3.unpack e) u
    rw [unpack_bit, FlockLevel3.unpack_pack] at h
    change (packing.pack b).bit u.val = b u
    cases hb : b u <;> cases hp : (packing.pack b).bit u.val <;> simp_all
  pack_bit e := by
    apply read.injective
    rw [pack_eq, map_sum, ← FlockLevel3.pack_unpack (read e), pack_eq_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [unpack_bit]
    change read (if e.bit v.val then F128.monomial v.val else 0) = _
    cases e.bit v.val
    · simp only [Bool.false_eq_true, ↓reduceIte, zero_ne_one]; exact map_zero read
    · simp only [↓reduceIte]; rfl

/-- The proof's slices, as the typed response. -/
def ringSwitchResponse (S : Constraints) (rs : Array (Array F128)) : RingSwitchResponse F128 S :=
  ⟨fun k v => (rs[k.val]!)[v.val]!⟩

/-- The coins the deployed ring switch reads from the record's rounds, from round k: seven a claim, one round each,
    then the batch coins in one round. -/
def ringSwitchCoins (S : Constraints) (rounds : Array Round) (k : ℕ) : RingSwitchCoins F128 S where
  points i j := (rounds[k + i.val]!).coins[j.val]!
  batch i := (rounds[k + S.claims]!).coins[i.val]!

/-! ## The same numbers -/

/-- A claim's equation is the deployed check's. -/
theorem weights_eq (S : Constraints) (hm : 7 ≤ S.m) {c : _root_.Flock.Claim} {cl : Claim F128 F128 S}
    (h : IsClaim S c cl) (s : Array F128) :
    read (_root_.Flock.dot (wOf c) s) = ∑ v : Fin 128, read s[v.val]! * read (switchWeight cl v) := by
  rw [show read (_root_.Flock.dot (wOf c) s) = fOf (_root_.Flock.dot (wOf c) s) from rfl, fOf_dot _ _ 128 (by simp [wOf])]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [mul_comm]
  congr 1
  have low : c.x[0]! = cl.low := by
    rw [h.point ⟨0, by omega⟩]; unfold Claim.low; rw [dif_pos (by omega)]
  have skip : c.skip[v.val % 64]! = cl.skip ⟨v.val % 64, Nat.mod_lt _ (by decide)⟩ := h.skip ⟨_, _⟩
  simp only [wOf]
  rw [FlockLevel3.getElem!_range_map _ 128 v v.isLt]
  simp only [switchWeight, low, skip, beq_iff_eq]
  rfl

theorem equation_iff (S : Constraints) (hm : 7 ≤ S.m) {c : _root_.Flock.Claim} {cl : Claim F128 F128 S}
    (h : IsClaim S c cl) (s : Array F128) :
    (switchEquation cl (fun v : Fin 128 => s[v.val]!)).1 = (switchEquation cl (fun v : Fin 128 => s[v.val]!)).2 ↔
      _root_.Flock.dot (wOf c) s = c.value := by
  simp only [switchEquation, finRange_foldl, sent_zero, zero_add, h.value]
  rw [← read.injective.eq_iff, ← read.injective.eq_iff (a := _root_.Flock.dot (wOf c) s), weights_eq S hm h, map_sum]
  simp only [map_mul]

/-- Column u of the deployed transpose. -/
theorem tOf_get (s : Array F128) (u : Fin 128) :
    read (tOf s)[u.val]! = ∑ v : Fin 128, if s[v.val]!.bit u.val then read (F128.monomial v.val) else 0 := by
  change fOf (tOf s)[u.val]! = _
  simp only [tOf]
  rw [FlockLevel3.getElem!_range_map _ 128 u u.isLt, ← Array.foldl_toList, Array.toList_range, fOf_foldl_bits, fOf_zero,
    zero_add, ← Fin.sum_univ_eq_sum_range (fun v => if s[v]!.bit u = true then fOf (F128.monomial v) else 0)]
  rfl

/-- **The deployed β of one claim is the typed one.** -/
theorem beta_eq (s r : Array F128) (hr : r.size = 7) :
    read (_root_.Flock.dot (_root_.Flock.eqTable r) (tOf s)) = read ((List.finRange 128).foldl (fun acc u => acc +
      (List.finRange 128).foldl (fun acc v => acc + packing.coordinate u (s[v.val]!) * packing.basis v) 0 *
        eqAt (fun (j : Fin 7) => (r[j.val]!)) u.val) 0) := by
  rw [show read (_root_.Flock.dot (_root_.Flock.eqTable r) (tOf s)) = fOf (_root_.Flock.dot (_root_.Flock.eqTable r) (tOf s)) from rfl,
    fOf_dot _ _ 128 (by rw [FlockLevel3.eqTable_size, hr]; rfl), finRange_foldl, zero_add, map_sum]
  refine Finset.sum_congr rfl fun u _ => ?_
  rw [eqTable_vecOf r 7 hr u.val (by simp), map_mul, mul_comm, read_eqAt, finRange_foldl, zero_add]
  congr 1
  rw [show fOf (tOf s)[u.val]! = read (tOf s)[u.val]! from rfl, tOf_get, map_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  simp only [Packing.coordinate, packing]
  by_cases hb : s[v.val]!.bit u.val <;> simp [hb]

/-! ## The same verdict -/

/-- The deployed ring switch's outputs from round `t.k`, on an accepting run: every claim's check, and the total and
    switched claims at the record's coins, and the record moved past its rounds. -/
theorem ringSwitch_out (m : ℕ) (claims : Array _root_.Flock.Claim) (rs : Array (Array F128)) {t t' : _root_.Flock.Transcript}
    {T : F128} {sws : Array Switched} (hn : 0 < claims.size) (h : _root_.Flock.ringSwitch m claims rs t = .ok ((T, sws), t')) :
    (∀ k < claims.size, RsCheck claims rs k ∧ (t.rounds[t.k + k]!).n = 7) ∧
      (t.rounds[t.k + claims.size]!).n = claims.size ∧
      T = _root_.Flock.dot (t.rounds[t.k + claims.size]!).coins
        ((List.range' 0 claims.size).map fun k => _root_.Flock.dot (_root_.Flock.eqTable (t.rounds[t.k + k]!).coins) (tOf rs[k]!)).toArray ∧
      t'.rounds = t.rounds ∧ t'.k = t.k + claims.size + 1 ∧
      sws = (Array.range claims.size).map fun k =>
        ({ gamma := (t.rounds[t.k + claims.size]!).coins[k]!, rpp := (t.rounds[t.k + k]!).coins,
           z := claims[k]!.x.extract 1 claims[k]!.x.size } : Switched) := by
  unfold _root_.Flock.ringSwitch at h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨s, t₂, hloop, h⟩ := bind_ok h
  obtain ⟨-, hγ, t₃, hr₃, hk₃, h⟩ := sampleVec_bind (by omega) h
  obtain ⟨hout, ht⟩ := pure_ok h
  rw [forIn_range_eq] at hloop
  obtain ⟨hr₂, hk₂, checks, hs⟩ := forIn_roundsQ _ (oStep claims rs) 7 (RsCheck claims rs) (by
      intro k st tt b tt' hb
      obtain ⟨tt₁, kk₁, hb⟩ := label_bind hb
      obtain ⟨tt₂, kk₂, hb⟩ := absorbSlice_bind hb
      obtain ⟨hval, hb⟩ := check_bind hb
      obtain ⟨-, nn, tt₃, rr₃, kk₃, hb⟩ := sampleVec_bind (by omega) hb
      obtain ⟨rfl, rfl⟩ := pure_ok hb
      have e1 : tt₂.rounds = tt.rounds := by rw [kk₂.2, kk₁.2]
      have e2 : tt₂.k = tt.k := by rw [kk₂.1, kk₁.1]
      refine ⟨by rw [← e1, ← e2]; exact nn, by rw [rr₃, e1], by rw [kk₃, e2], ?_, hval⟩
      rw [← e1, ← e2]
      rfl) claims.size 0 t₁.k _ t₁ t₂ s (by omega) hloop
  rw [k₁.1, k₁.2] at checks hs
  have e2 : t₂.rounds[t₂.k]! = t.rounds[t.k + claims.size]! := by rw [hr₂, hk₂, k₁.1, k₁.2]
  rw [e2] at hγ hout
  obtain ⟨hs1, hs2⟩ := oStep_fold claims rs (fun i => (t.rounds[t.k + i]!).coins) (List.range' 0 claims.size) (#[], #[])
  rw [← hs] at hs1 hs2
  simp only [Prod.mk.injEq] at hout
  obtain ⟨rfl, rfl⟩ := hout
  refine ⟨fun k hk => ?_, hγ, ?_, by rw [ht, hr₃, hr₂, k₁.2], by rw [ht, hk₃, hk₂, k₁.1], ?_⟩
  · obtain ⟨a, b⟩ := checks k (List.mem_range'_1.mpr ⟨Nat.zero_le _, by omega⟩)
    exact ⟨b, a⟩
  · rw [hs1]; simp
  · apply Array.ext
    · simp
    · intro k h1 _
      have hk : k < claims.size := by simpa using h1
      have e : ((#[] : Array (Array F128 × Array F128)) ++ ((List.range' 0 claims.size).map
          fun k => ((t.rounds[t.k + k]!).coins, claims[k]!.x.extract 1)).toArray)[k]! =
            ((t.rounds[t.k + k]!).coins, claims[k]!.x.extract 1) := by
        rw [getElem!_pos _ k (by simp [hk])]
        simp
      simp only [Array.getElem_map, Array.getElem_range, hs2, e]

/-- A round of a well-formed record that issues N ≠ 0 coins has N. -/
theorem coins_size {rounds : Array Round} (wf : RoundsWF rounds) {i N : ℕ} (hn : (rounds[i]!).n = N) (hN : N ≠ 0) :
    (rounds[i]!).coins.size = N := by
  by_cases hi : i < rounds.size
  · rw [wf i hi, hn]
  · rw [getElem!_neg rounds i hi] at hn
    exact absurd hn.symm hN

/-- **An accepting deployed ring switch, read by the typed check**, on claims that are the typed ones: every typed
    equation holds, the deployed total is the typed batched claim's, and the switched claims it hands its opening are
    the record's coins with each claim's point past its first coordinate. -/
theorem ringSwitch_accepts (S : Constraints) (hm : 7 ≤ S.m) (claims : Array _root_.Flock.Claim)
    (cs : Fin S.claims → Claim F128 F128 S) (size : claims.size = S.claims)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rs : Array (Array F128))
    (t t' : _root_.Flock.Transcript) (T : F128) (sws : Array Switched) (wf : RoundsWF t.rounds)
    (h : _root_.Flock.ringSwitch S.m claims rs t = .ok ((T, sws), t')) :
    let r := checkRingSwitch packing S cs (ringSwitchResponse S rs) (ringSwitchCoins S t.rounds t.k)
    Hold r.2 ∧ T = r.1.total ∧
      sws = (Array.range S.claims).map fun k =>
        ({ gamma := (t.rounds[t.k + S.claims]!).coins[k]!, rpp := (t.rounds[t.k + k]!).coins,
           z := claims[k]!.x.extract 1 claims[k]!.x.size } : Switched) := by
  intro r
  have pos : 0 < claims.size := by rw [size]; unfold Constraints.claims; omega
  obtain ⟨checks, hγ, hT, -, -, hsws⟩ := ringSwitch_out S.m claims rs pos h
  rw [size] at checks hγ hT hsws
  refine ⟨?_, ?_, hsws⟩
  · intro e he
    simp only [r, checkRingSwitch, List.mem_map, List.mem_finRange, true_and] at he
    obtain ⟨k, rfl⟩ := he
    exact (equation_iff S hm (same k) rs[k.val]!).mpr (beq_iff_eq.mp (checks k k.isLt).1)
  · rw [hT]
    refine read.injective ?_
    rw [show read (_root_.Flock.dot _ _) = fOf (_root_.Flock.dot _ _) from rfl,
      fOf_dot _ _ S.claims (coins_size wf hγ (by unfold Constraints.claims; omega))]
    simp only [r, checkRingSwitch, switchTotal, finRange_foldl, sent_zero, zero_add, map_sum, map_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_comm]
    congr 1
    rw [getElem!_pos _ k.val (by simp), List.getElem_toArray, List.getElem_map, List.getElem_range']
    simp only [Nat.zero_add, Nat.one_mul]
    rw [show fOf (_root_.Flock.dot _ _) = read (_root_.Flock.dot _ _) from rfl,
      beta_eq _ _ (coins_size wf (checks k k.isLt).2 (by decide)), finRange_foldl, zero_add, map_sum]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [map_mul, finRange_foldl, zero_add, map_sum]
    simp only [map_mul]
    rfl

/-- **The two ring switches accept the same slices.** On claims that are the typed ones, slices of 128 numbers each, and
    a record that answers the ring switch's rounds (`RsRounds`), the deployed ring switch accepts exactly when the typed
    equations hold. -/
theorem ringSwitch_accepts_iff (S : Constraints) (hm : 7 ≤ S.m) (claims : Array _root_.Flock.Claim)
    (cs : Fin S.claims → Claim F128 F128 S) (size : claims.size = S.claims)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rs : Array (Array F128)) (hrs : rs.size = claims.size)
    (slices : ∀ k < claims.size, rs[k]!.size = 128) (t : _root_.Flock.Transcript) (wf : RoundsWF t.rounds)
    (answered : RsRounds t rs claims.size (fun k => (t.rounds[t.k + k]!).coins) (t.rounds[t.k + claims.size]!).coins) :
    (∃ out t', _root_.Flock.ringSwitch S.m claims rs t = .ok (out, t')) ↔
      Hold (checkRingSwitch packing S cs (ringSwitchResponse S rs) (ringSwitchCoins S t.rounds t.k)).2 := by
  have pos : 0 < claims.size := by rw [size]; unfold Constraints.claims; omega
  constructor
  · rintro ⟨⟨T, sws⟩, t', h⟩
    exact (ringSwitch_accepts S hm claims cs size same rs t t' T sws wf h).1
  · intro holds
    refine ⟨_, _, ringSwitch_run S.m claims rs t _ _ (by omega) hrs (fun k hk => ?_) (fun k hk => ?_) answered⟩
    · have c := same ⟨k, by omega⟩
      exact ⟨slices k hk, c.skip_size, c.size⟩
    · have c := same ⟨k, by omega⟩
      refine (equation_iff S hm c rs[k]!).mp (holds _ ?_)
      simp only [checkRingSwitch, List.mem_map, List.mem_finRange, true_and]
      exact ⟨⟨k, by omega⟩, rfl⟩

/-! ## The batched basis the deployed opening reads -/

/-- The typed basis entry at y, read as a field element, is the model's sum over the switched claims: each claim's
    Φ at its seven coins of eq(x₁…, y), weighed by its batch coin. -/
theorem basis_read (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (y : Fin (2 ^ (S.m - 7))) :
    read (switchBasis packing S cs (ringSwitchCoins S rounds k₀) y) =
      ∑ k : Fin S.claims, Model.phi execArith (vecOf 7 (rounds[k₀ + k.val]!).coins)
        (Model.eqAt (vecOf (S.m - 7) (claims[k.val]!.x.extract 1 claims[k.val]!.x.size)) y.val) *
          read ((ringSwitchCoins S rounds k₀).batch k) := by
  simp only [switchBasis, finRange_foldl, zero_add, map_sum, map_mul]
  refine Finset.sum_congr rfl fun k _ => congrArg (· * _) ?_
  unfold Model.phi
  refine Finset.sum_congr rfl fun u _ => ?_
  have tail : (fun i => read ((cs k).tail i)) = vecOf (S.m - 7) (claims[k.val]!.x.extract 1 claims[k.val]!.x.size) := by
    funext j
    have hx := (same k).size
    simp only [vecOf]
    rw [FlockLevel3.extract_get! _ 1 _ j.val (by omega) le_rfl, (same k).point ⟨1 + j.val, by omega⟩]
    exact congrArg (fun i => read ((cs k).point i)) (Fin.ext (by simp only; omega))
  rw [mul_comm, read_eqAt]
  refine congrArg₂ (· * ·) ?_ rfl
  rw [← tail, ← read_eqAt, show execArith.unpack = FlockLevel3.unpack from rfl, unpack_bit]
  unfold Packing.coordinate
  by_cases hb : packing.bit (eqAt (cs k).tail y.val) u
  · rw [if_pos hb, if_pos (show (eqAt (cs k).tail y.val).bit u.val = true from hb)]; simp
  · rw [if_neg hb, if_neg (show ¬ (eqAt (cs k).tail y.val).bit u.val = true from hb)]; simp

/-- **The batched basis the deployed opening reads is the typed one.** For the switched claims the deployed ring switch
    hands on (`ringSwitch_accepts`), every prefix point q of K and every e with |q| + e = m − 7, entry y < 2^e of the
    deployed `basis sws q e` is the multilinear extension over K of the typed `Batched.basis` at q ‖ bits(y). -/
theorem basis_eq_typed (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (q : Array _root_.Flock.F256) (e : ℕ)
    (hqe : q.size + e = S.m - 7) (y : ℕ) (hy : y < 2 ^ e) :
    gOf (_root_.Flock.basis ((Array.range S.claims).map fun k =>
        ({ gamma := (rounds[k₀ + S.claims]!).coins[k]!, rpp := (rounds[k₀ + k]!).coins,
           z := claims[k]!.x.extract 1 claims[k]!.x.size } : Switched)) q e)[y]! =
      Model.bHat execArith (S.m - 7) (fun w => if h : w < 2 ^ (S.m - 7) then
        read ((checkRingSwitch packing S cs (ringSwitchResponse S (#[] : Array (Array F128)))
          (ringSwitchCoins S rounds k₀)).1.basis ⟨w, h⟩) else 0)
        (q.toList.map gOf ++ Model.bitsK e y) := by
  unfold _root_.Flock.basis
  rw [← Array.foldl_toList, basis_fold_get q e hy, gOf_foldl_add, getElem!_pos _ y (by simpa using hy),
    Array.getElem_replicate, gOf_zero, zero_add, list_sum_array]
  unfold Model.bHat
  simp only [Array.size_map, Array.size_range]
  have rhs : ∀ w ∈ Finset.range (2 ^ (S.m - 7)), execArith.embed (if h : w < 2 ^ (S.m - 7) then
      read ((checkRingSwitch packing S cs (ringSwitchResponse S (#[] : Array (Array F128)))
        (ringSwitchCoins S rounds k₀)).1.basis ⟨w, h⟩) else 0) * Model.eqList (q.toList.map gOf ++ Model.bitsK e y) w =
      ∑ k ∈ Finset.range S.claims, execArith.embed (fOf (rounds[k₀ + S.claims]!).coins[k]!) *
        (Model.eqList (q.toList.map gOf ++ Model.bitsK e y) w * execArith.embed (Model.phi execArith
          (vecOf 7 (rounds[k₀ + k]!).coins) (Model.eqAt (vecOf (S.m - 7) (claims[k]!.x.extract 1 claims[k]!.x.size)) w))) := by
    intro w hw
    rw [dif_pos (Finset.mem_range.mp hw)]
    change execArith.embed (read (switchBasis packing S cs _ _)) * _ = _
    rw [basis_read S claims cs same rounds k₀, map_sum,
      ← Fin.sum_univ_eq_sum_range (fun k => execArith.embed (fOf (rounds[k₀ + S.claims]!).coins[k]!) *
        (Model.eqList (q.toList.map gOf ++ Model.bitsK e y) w * execArith.embed (Model.phi execArith
          (vecOf 7 (rounds[k₀ + k]!).coins) (Model.eqAt (vecOf (S.m - 7) (claims[k]!.x.extract 1 claims[k]!.x.size)) w))))
        S.claims]
    refine (Finset.sum_mul _ _ _).trans (Finset.sum_congr rfl fun k _ => ?_)
    rw [map_mul, show read ((ringSwitchCoins S rounds k₀).batch k) = fOf (rounds[k₀ + S.claims]!).coins[k.val]! from rfl]
    ring
  rw [Finset.sum_congr rfl rhs, Finset.sum_comm]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Finset.mem_range] at hk
  rw [getElem!_pos _ k (by simpa using hk), Array.getElem_map, Array.getElem_range, gOf_smul,
    bfc_get _ q e (seven ⟨k, hk⟩) y hy, hqe, mul_comm]
  exact Finset.mul_sum _ _ _

/-- **The batched basis's extension at a point of K**, lowest bit first: Σ_{y < 2^n} eq(point, y)·b(y), the sum in
    order over y. This is the opening's `basisAt` on the deployed side's types: K's elements as `GF256`, the table's
    entries embedded. -/
noncomputable def basisAt (n : ℕ) (b : ℕ → F128) (point : List FlockLevel3.GF256) : FlockLevel3.GF256 :=
  (List.range (2 ^ n)).foldl (fun acc y => acc + Model.eqList point y * execArith.embed (read (b y))) 0

/-- **The deployed opening's basis is the typed basis's extension**, entry by entry: for the switched claims
    `ringSwitch_accepts` gives, every prefix q and every e with |q| + e = m − 7, entry y < 2^e of `basis sws q e` is
    `basisAt` of the typed `switchBasis` table (zero past its end) at q ‖ bits(y). -/
theorem basis_at (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (q : Array _root_.Flock.F256) (e : ℕ)
    (hqe : q.size + e = S.m - 7) (y : ℕ) (hy : y < 2 ^ e) :
    gOf (_root_.Flock.basis ((Array.range S.claims).map fun k =>
        ({ gamma := (rounds[k₀ + S.claims]!).coins[k]!, rpp := (rounds[k₀ + k]!).coins,
           z := claims[k]!.x.extract 1 claims[k]!.x.size } : Switched)) q e)[y]! =
      basisAt (S.m - 7) (fun w => if h : w < 2 ^ (S.m - 7) then
          switchBasis packing S cs (ringSwitchCoins S rounds k₀) ⟨w, h⟩ else 0)
        (q.toList.map gOf ++ Model.bitsK e y) := by
  rw [basis_eq_typed S claims cs same rounds k₀ seven q e hqe y hy, basisAt, foldl_add_eq, zero_add, list_sum_range]
  unfold Model.bHat
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [mul_comm]
  congr 2
  beta_reduce
  by_cases h : w < 2 ^ (S.m - 7)
  · rw [dif_pos h, dif_pos h]; rfl
  · rw [dif_neg h, dif_neg h]; exact (map_zero read).symm

end Constructions.FlockTyped.Deployed
