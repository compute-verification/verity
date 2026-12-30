import Proofs.Constructions.FlockTyped.DeployedPhasesConverse
import Proofs.Constructions.FlockTyped.DeployedOpeningBasis
import Proofs.Flock.VBridge.Algebra.LigeritoConverse

/-! **The bridge from the phases' converse to runs over a coin array.** The three phases' converse
(`statement_phases_accept`) runs at a transcript whose record answers the framed messages (`PhasesAnswered`); the
opening's (`RunsT`) runs on every record whose rounds are a coin array's and retained some bytes (`Fits`). The bytes
the phases frame before each of their rounds are `phaseBytes`, which depend on the pending bytes and the proof alone;
a record that fits a coin array with them, of the phases' coin counts (`PhaseCoins`), answers the phases
(`phases_answered`). The typed coins read from such a record are the coin array's (`coinRounds`, `zerocheckCoins_agree`,
`lincheckCoins_agree`, `ringSwitchCoins_agree`), and the switched claims the deployed ring switch hands its opening
depend on its claims only through the typed points they carry (`switched_canonical`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity _root_.Flock.Transcript
open _root_.Flock (F128 Round Transcript Switched)
open _root_.Flock.RecAlgebra (Fits RunsT AnswersL)

/-! ## A coin array as rounds -/

/-- A coin array as a record's rounds, each issuing its coins. -/
def coinRounds (κ : Array (Array F128)) : Array Round := κ.map fun a => { n := a.size, sha := ByteArray.empty, coins := a }

theorem coinRounds_coins (κ : Array (Array F128)) (j : ℕ) : ((coinRounds κ)[j]!).coins = κ[j]! := by
  by_cases h : j < κ.size
  · rw [getElem!_pos (coinRounds κ) j (by simpa [coinRounds] using h), getElem!_pos κ j h]
    simp [coinRounds]
  · rw [getElem!_neg (coinRounds κ) j (by simpa [coinRounds] using h), getElem!_neg κ j h]
    rfl

/-- A record that fits a coin array issues its coins, in number its counts, and answers the bytes it retained. -/
theorem fits_round {κ : Array (Array F128)} {F : ℕ → ByteArray} {rs : Array Round} {k k' j : ℕ}
    (fits : Fits κ F rs k k') (lo : k ≤ j) (hi : j < k') :
    j < rs.size ∧ (rs[j]!).n = (κ[j]!).size ∧ (rs[j]!).coins = κ[j]! ∧ (rs[j]!).answers (F j) := by
  obtain ⟨r, hr, n, coins, bytes⟩ := fits j lo hi
  have hj : j < rs.size := (Array.getElem?_eq_some_iff.mp hr).1
  have e : rs[j]! = r := by rw [getElem!_pos rs j hj]; exact Option.some.inj ((Array.getElem?_eq_getElem hj).symm.trans hr)
  refine ⟨hj, e ▸ n, e ▸ coins, ?_⟩
  rw [e]
  unfold Round.answers
  rw [bytes]

/-- Coins of a record that fits a coin array, as the coin array's rounds. -/
theorem fits_agree {κ : Array (Array F128)} {F : ℕ → ByteArray} {rs : Array Round} {k k' : ℕ}
    (fits : Fits κ F rs k k') : ∀ j, k ≤ j → j < k' → (rs[j]!).coins = ((coinRounds κ)[j]!).coins := fun j lo hi => by
  rw [coinRounds_coins]; exact (fits_round fits lo hi).2.2.1

theorem answersL_of {r : Round} {L : List UInt8} (h : r.answers ⟨L.toArray⟩) : AnswersL r L := by
  intro c hc
  have e : c = ⟨L.toArray⟩ := by obtain ⟨d⟩ := c; rw [← hc]
  rwa [e]

/-! ## The typed coins read where the rounds agree -/

theorem zerocheckCoins_agree (S : Constraints) (rs rs' : Array Round) (k : ℕ)
    (h : ∀ j, k ≤ j → j < k + 3 + (S.m - 6) → (rs[j]!).coins = (rs'[j]!).coins) :
    zerocheckCoins S rs k = zerocheckCoins S rs' k := by
  unfold zerocheckCoins
  rw [h (k + 1) (by omega) (by omega), h (k + 2) (by omega) (by omega)]
  congr 1
  funext i
  rw [h (k + 3 + i.val) (by omega) (by have := i.isLt; omega)]

theorem lincheckCoins_agree (S : Constraints) (rs rs' : Array Round) (k : ℕ)
    (h : ∀ j, k ≤ j → j < k + 2 + (S.kLog - 6) + 1 → (rs[j]!).coins = (rs'[j]!).coins) :
    lincheckCoins S rs k = lincheckCoins S rs' k := by
  unfold lincheckCoins
  rw [h k (by omega) (by omega), h (k + 1) (by omega) (by omega), h (k + 2 + (S.kLog - 6)) (by omega) (by omega)]
  congr 1
  funext i
  rw [h (k + 2 + i.val) (by omega) (by have := i.isLt; omega)]

theorem ringSwitchCoins_agree (S : Constraints) (rs rs' : Array Round) (k : ℕ)
    (h : ∀ j, k ≤ j → j < k + S.claims + 1 → (rs[j]!).coins = (rs'[j]!).coins) :
    ringSwitchCoins S rs k = ringSwitchCoins S rs' k := by
  unfold ringSwitchCoins
  rw [h (k + S.claims) (by omega) (by omega)]
  congr 1
  funext i
  rw [h (k + i.val) (by omega) (by have := i.isLt; omega)]

theorem switched_agree (S : Constraints) (claims : Array _root_.Flock.Claim) (rs rs' : Array Round) (k : ℕ)
    (h : ∀ j, k ≤ j → j < k + S.claims + 1 → (rs[j]!).coins = (rs'[j]!).coins) :
    switched S claims rs k = switched S claims rs' k := by
  unfold switched
  refine Array.map_congr_left fun i hi => ?_
  have hi : i < S.claims := by simpa using hi
  rw [h (k + S.claims) (by omega) (by omega), h (k + i) (by omega) (by omega)]

/-! ## The claims the opening's basis reads -/

/-- A typed claim as the deployed one: its value, its skip weights and its point, in order. -/
def claimOf {S : Constraints} (c : Claim F128 F128 S) : _root_.Flock.Claim :=
  ⟨c.value, Array.ofFn c.skip, Array.ofFn c.point⟩

/-- The typed claims as the deployed ones, in order. -/
def claimsOf {S : Constraints} (cs : Fin S.claims → Claim F128 F128 S) : Array _root_.Flock.Claim :=
  Array.ofFn fun k => claimOf (cs k)

theorem claimsOf_isClaim {S : Constraints} (cs : Fin S.claims → Claim F128 F128 S) (k : Fin S.claims) :
    IsClaim S (claimsOf cs)[k.val]! (cs k) := by
  have e : (claimsOf cs)[k.val]! = claimOf (cs k) := by
    rw [getElem!_pos (claimsOf cs) k.val (by simp [claimsOf])]; simp [claimsOf]
  rw [e]
  refine ⟨rfl, by simp [claimOf], fun s => ?_, by simp [claimOf], fun i => ?_⟩
  · rw [getElem!_pos _ s.val (by simp [claimOf])]; simp [claimOf]
  · rw [getElem!_pos _ i.val (by simp [claimOf])]; simp [claimOf]

/-- **The switched claims read only the typed points**: any deployed claims that are the typed ones switch as the
    canonical ones do. -/
theorem switched_canonical (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rs : Array Round) (k₀ : ℕ) :
    switched S claims rs k₀ = switched S (claimsOf cs) rs k₀ := by
  unfold switched
  refine Array.map_congr_left fun i hi => ?_
  have hi : i < S.claims := by simpa using hi
  have a := same ⟨i, hi⟩
  have b := claimsOf_isClaim cs ⟨i, hi⟩
  have e : claims[i]!.x = (claimsOf cs)[i]!.x := Array.ext (a.size.trans b.size.symm) fun j hj _ => by
    have hj' : j < S.m - 6 := a.size ▸ hj
    have := (a.point ⟨j, hj'⟩).trans (b.point ⟨j, hj'⟩).symm
    rwa [getElem!_pos _ j hj, getElem!_pos _ j (by rw [b.size]; exact hj')] at this
  simp only [e]

/-! ## The bytes the phases frame -/

/-- The bytes the three phases frame before each of their rounds, from round k with `pending` before the first: the
    zerocheck's, the lincheck's (after the zerocheck's last two numbers) and the ring switch's, n claims. -/
def phaseBytes (m kLog n : ℕ) (digest cap : ByteArray) (p : _root_.Flock.Proof) (k : ℕ) (pending : ByteArray)
    (j : ℕ) : ByteArray :=
  if j = k then ⟨(pending.data.toList ++ encs [.label "flock-r1cs-v0".toUTF8, .bytes digest, .bytes cap,
      .label "flock-zerocheck-v0".toUTF8, .sq 2 6]).toArray⟩
  else if j = k + 1 then ⟨(encs [.sq 2 (m - 13)]).toArray⟩
  else if j = k + 2 then ⟨(encs [.vec p.zerocheck.round1ab.toList, .vec p.zerocheck.round1c.toList, .sq 1 1]).toArray⟩
  else if j < k + 3 + (m - 6) then ⟨(encs [.one (p.zerocheck.rounds[j - (k + 3)]!).1,
      .one (p.zerocheck.rounds[j - (k + 3)]!).2, .sq 1 1]).toArray⟩
  else if j = k + 3 + (m - 6) then ⟨((⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩ :
      ByteArray).data.toList ++ encs [.label "flock-lincheck-v0".toUTF8, .sq 1 1]).toArray⟩
  else if j = k + 3 + (m - 6) + 1 then ⟨(encs [.sq 1 1]).toArray⟩
  else if j < k + 3 + (m - 6) + 2 + (kLog - 6) then ⟨(encs [.one (p.lincheck.rounds[j - (k + 3 + (m - 6) + 2)]!).1,
      .one (p.lincheck.rounds[j - (k + 3 + (m - 6) + 2)]!).2, .sq 1 1]).toArray⟩
  else if j = k + 3 + (m - 6) + 2 + (kLog - 6) then ⟨(encs [.vec p.lincheck.zPartial.toList, .sq 1 1]).toArray⟩
  else if j < k + 3 + (m - 6) + 3 + (kLog - 6) + n then
    rsFramed (rsPending ByteArray.empty (j - (k + 3 + (m - 6) + 3 + (kLog - 6)))) p.ringSwitches[j - (k + 3 + (m - 6) + 3 + (kLog - 6))]!
  else ByteArray.empty ++ header 4 2 n

/-- The three phases' coin counts in a coin array, from round k: six, m − 13, one for z and each ρ, one for each of the
    lincheck's rounds, seven for each claim's ring switch, and n batch coins. -/
structure PhaseCoins (m kLog n : ℕ) (κ : Array (Array F128)) (k : ℕ) : Prop where
  first : (κ[k]!).size = 6
  outer : (κ[k + 1]!).size = m - 13
  z : (κ[k + 2]!).size = 1
  rounds : ∀ i < m - 6, (κ[k + 3 + i]!).size = 1
  alpha : (κ[k + 3 + (m - 6)]!).size = 1
  beta : (κ[k + 3 + (m - 6) + 1]!).size = 1
  lin : ∀ j < kLog - 6, (κ[k + 3 + (m - 6) + 2 + j]!).size = 1
  last : (κ[k + 3 + (m - 6) + 2 + (kLog - 6)]!).size = 1
  points : ∀ i < n, (κ[k + 3 + (m - 6) + 3 + (kLog - 6) + i]!).size = 7
  batch : (κ[k + 3 + (m - 6) + 3 + (kLog - 6) + n]!).size = n

/-- **A record that fits a coin array with the framed bytes answers the phases**: on the coin array's counts, from any
    pending bytes. -/
theorem phases_answered (m kLog n : ℕ) (digest cap : ByteArray) (p : _root_.Flock.Proof) (κ : Array (Array F128))
    (k k' : ℕ) (P : ByteArray) (rs : Array Round) (counts : PhaseCoins m kLog n κ k)
    (far : k + 3 + (m - 6) + 3 + (kLog - 6) + n < k')
    (fits : Fits κ (phaseBytes m kLog n digest cap p k P) rs k k') :
    PhasesAnswered m kLog n digest cap p ⟨rs, k, P⟩ := by
  have at_ := fun j (lo : k ≤ j) (hi : j < k') => fits_round fits lo hi
  refine ⟨⟨?_, ?_, ?_, fun i hi => ?_, ?_, ?_, ?_, fun i hi => ?_⟩, ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, fun j hj => ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩,
    ⟨?_, fun i hi => ?_, fun i hi => rfl, fun i hi => ?_, ?_, rfl, ?_⟩⟩
  all_goals dsimp only [afterZerocheck, afterLincheck]
  · rw [(at_ k le_rfl (by omega)).2.1, counts.first]
  · rw [(at_ (k + 1) (by omega) (by omega)).2.1, counts.outer]
  · rw [(at_ (k + 2) (by omega) (by omega)).2.1, counts.z]
  · rw [(at_ (k + 3 + i) (by omega) (by omega)).2.1, counts.rounds i hi]
  · refine answersL_of ?_
    have := (at_ k le_rfl (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_left rfl] at this
  · refine answersL_of ?_
    have := (at_ (k + 1) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_left rfl] at this
  · refine answersL_of ?_
    have := (at_ (k + 2) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl] at this
  · refine answersL_of ?_
    have := (at_ (k + 3 + i) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show k + 3 + i - (k + 3) = i by omega] at this
  · rw [(at_ (k + 3 + (m - 6)) (by omega) (by omega)).2.1, counts.alpha]
  · have := (at_ (k + 3 + (m - 6)) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl] at this
  · rw [(at_ (k + 3 + (m - 6) + 1) (by omega) (by omega)).2.1, counts.beta]
  · have := (at_ (k + 3 + (m - 6) + 1) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left rfl] at this
  · rw [(at_ (k + 3 + (m - 6) + 2 + j) (by omega) (by omega)).2.1, counts.lin j hj]
  · have := (at_ (k + 3 + (m - 6) + 2 + j) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_left (by omega), show k + 3 + (m - 6) + 2 + j - (k + 3 + (m - 6) + 2) = j by omega] at this
  · rw [(at_ (k + 3 + (m - 6) + 2 + (kLog - 6)) (by omega) (by omega)).2.1, counts.last]
  · have := (at_ (k + 3 + (m - 6) + 2 + (kLog - 6)) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl] at this
  · exact (at_ _ (by omega) (by omega)).1
  · rw [(at_ (k + 3 + (m - 6) + 3 + (kLog - 6) + i) (by omega) (by omega)).2.1, counts.points i hi]
  · have := (at_ (k + 3 + (m - 6) + 3 + (kLog - 6) + i) (by omega) (by omega)).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show k + 3 + (m - 6) + 3 + (kLog - 6) + i - (k + 3 + (m - 6) + 3 + (kLog - 6)) = i by omega] at this
  · rw [(at_ (k + 3 + (m - 6) + 3 + (kLog - 6) + n) (by omega) far).2.1, counts.batch]
  · have := (at_ (k + 3 + (m - 6) + 3 + (kLog - 6) + n) (by omega) far).2.2.2
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)] at this

end Constructions.FlockTyped.Deployed
