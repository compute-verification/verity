import Proofs.Constructions.FlockTyped.DeployedInnerRows
import Proofs.Constructions.FlockTyped.DeployedOpeningRun
import Proofs.Constructions.FlockTyped.DeployedOpeningHashes
import Proofs.Flock.VBridge.Algebra.ZerocheckConverse

/-! The deployed inner check (`Flock.Zk.verifyInner`) against the typed `checkInner`, on the same inner proof and the
same recorded coins: the deployed one accepts exactly where the record answers its four coin rounds, τ's salt has 192
bytes and the typed equations and bit hold (`inner_run_iff`); on a record that answers, exactly where the last two do
(`inner_iff`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Round MerkleScheme)
open _root_.Flock.RecAlgebra (AnswersL bind_of_ok label_eq absorbF_eq absorbSlice_eq absorbBytes_eq
  squeeze_of_answers)

/-! ## One step of a run, as an equivalence -/
section steps
variable {β : Type} {t : _root_.Flock.Transcript} {r : β × _root_.Flock.Transcript}

theorem check_iff {c : Bool} {why : String} {f : Unit → TM β} :
    (_root_.Flock.check c why >>= f) t = .ok r ↔ c = true ∧ f () t = .ok r := by
  constructor
  · exact fun h => check_bind h
  · rintro ⟨rfl, h⟩
    exact h

/-- A squeeze of n ≠ 0 coins goes on exactly where its round issued n and answers the framed bytes. -/
theorem squeeze_iff {kind : UInt8} {n : ℕ} (hn : n ≠ 0) {f : Array F128 → TM β} :
    (squeeze kind n >>= f) t = .ok r ↔
      ((t.rounds[t.k]!).n = n ∧ AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq kind n).enc)) ∧
        f (t.rounds[t.k]!).coins ⟨t.rounds, t.k + 1, ByteArray.empty⟩ = .ok r := by
  refine ⟨fun h => ?_, fun ⟨⟨hN, ha⟩, h⟩ => (bind_of_ok (squeeze_of_answers hn hN ha)).trans h⟩
  obtain ⟨cs, t₁, h₁, -⟩ := bind_ok h
  have answers : (t.rounds[t.k]!).n = n ∧
      AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq kind n).enc) := by
    obtain ⟨hlt, hN, -⟩ := squeeze_ok hn h₁
    refine ⟨hN, fun c hc => ?_⟩
    have e : c = framed t kind n := ByteArray.ext (Array.ext' (hc.trans (framed_enc t kind n).symm))
    rw [getElem!_pos t.rounds t.k hlt] at hN ⊢
    unfold squeeze at h₁
    by_contra no
    simp only [Array.getElem?_eq_getElem hlt, hn, ↓reduceIte, hN, ne_eq, not_true_eq_false, ← e, no,
      not_false_eq_true] at h₁
    cases h₁
  exact ⟨answers, (bind_of_ok (squeeze_of_answers hn answers.1 answers.2)).symm.trans h⟩

theorem sample_iff {f : F128 → TM β} :
    (_root_.Flock.Transcript.sample >>= f) t = .ok r ↔
      OneCoin (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq 1 1).enc) ∧
        f ((t.rounds[t.k]!).coins.getD 0 0) ⟨t.rounds, t.k + 1, ByteArray.empty⟩ = .ok r := by
  have e : (_root_.Flock.Transcript.sample >>= f) = squeeze 1 1 >>= fun c => f (c.getD 0 0) := by
    unfold _root_.Flock.Transcript.sample
    simp only [bind_assoc, pure_bind]
  rw [e, squeeze_iff Nat.one_ne_zero]
  refine and_congr_left' (and_congr_right' ⟨fun h => h _ (by simp), fun h c hc => ?_⟩)
  rwa [show c = ⟨(t.pending.data.toList ++ (Frame.sq 1 1).enc).toArray⟩ from
    ByteArray.ext (Array.ext' (by simpa using hc))]

/-- A loop each of whose steps checks P i and keeps the replay returns exactly where every P i holds. -/
theorem loop_iff (body : ℕ → PUnit → TM (ForInStep PUnit)) (P : ℕ → Prop)
    (step : ∀ i s b, body i s t = .ok b ↔ P i ∧ b = (.yield ⟨⟩, t)) (n : ℕ) (b : PUnit × _root_.Flock.Transcript) :
    (forIn [:n] PUnit.unit body : TM PUnit) t = .ok b ↔ (∀ i < n, P i) ∧ b = (⟨⟩, t) := by
  rw [forIn_range_eq]
  have key : ∀ n a, (forIn (List.range' a n) PUnit.unit body : TM PUnit) t = .ok b ↔
      (∀ i, a ≤ i → i < a + n → P i) ∧ b = (⟨⟩, t) := by
    intro n
    induction n with
    | zero =>
      intro a
      refine ⟨fun h => ⟨fun i _ _ => by omega, ?_⟩, fun h => h.2 ▸ rfl⟩
      cases h; rfl
    | succ n ih =>
      intro a
      rw [forIn_range'_cons]
      constructor
      · intro h
        obtain ⟨x, t₁, h₁, h₂⟩ := bind_ok h
        obtain ⟨p, e⟩ := (step a _ _).mp h₁
        cases e
        obtain ⟨all, rfl⟩ := (ih (a + 1)).mp h₂
        refine ⟨fun i lo hi => ?_, rfl⟩
        rcases Nat.eq_or_lt_of_le lo with rfl | lo
        · exact p
        · exact all i lo (by omega)
      · rintro ⟨all, e⟩
        rw [bind_of_ok ((step a _ _).mpr ⟨all a le_rfl (by omega), rfl⟩)]
        exact (ih (a + 1)).mpr ⟨fun i lo hi => all i (by omega) (by omega), e⟩
  rw [key]
  simp
end steps

/-! ## The maps -/

/-- τ's leaf at the deployed scheme, on its packed word and its salt's bytes. -/
def hmTau (w : Word) (salt : List Bool) : ByteArray := _root_.Flock.Zk.tauCommitment (packing.pack w) (saltOf salt)

/-- The point of the pads' code at column j. -/
def innerPoint (j : ℕ) : F128 := ⟨(j + 1).toUInt64, 0⟩

/-- The inner proof's numbers sent before the session's last coin, as the typed response. -/
def innerResponse (pr : _root_.Flock.Zk.InnerProof) (finalC : F128) : InnerResponse F128 ByteArray :=
  ⟨finalC, pr.rho, pr.sigma, pr.tauCommit, pr.y.toList⟩

/-- The coins the deployed inner check reads from the record's rounds, from round k: one round each for the sacrifice
    coin, the batching coins, β and the column coins. -/
def innerCoins (rounds : Array Round) (k : ℕ) : InnerCoins F128 :=
  ⟨oneAt rounds k, (coinsAt rounds (k + 1)).toList, oneAt rounds (k + 2), (coinsAt rounds (k + 3)).toList⟩

/-- The inner proof's openings, as the typed ones. -/
def innerOpenings (pr : _root_.Flock.Zk.InnerProof) : InnerOpenings F128 ByteArray :=
  ⟨pr.tau, saltBits pr.tauSalt, pr.opened.toList, pr.salts.toList.map saltBits, pr.paths.toList.map (·.toList)⟩

/-- **The deployed refusal the typed check cannot see**: τ's salt has 192 bytes. -/
def InnerWidths (pr : _root_.Flock.Zk.InnerProof) : Prop := pr.tauSalt.size = 192

/-- **The record answers the inner check's messages**, for n rows: from round `t.k`, its four rounds issued the coins
    asked for, after the bytes the verifier frames from the proof. -/
structure InnerAnswered (pr : _root_.Flock.Zk.InnerProof) (finalC : F128) (n : ℕ) (t : _root_.Flock.Transcript) :
    Prop where
  sacrifice : OneCoin t.rounds[t.k]! (t.pending.data.toList ++
    encs [.label _root_.Flock.Zk.LABEL_INNER.toUTF8, .one finalC, .sq 1 1])
  batch : (t.rounds[t.k + 1]!).n = n + 3 ∧
    AnswersL t.rounds[t.k + 1]! (encs [.vec [pr.rho, pr.sigma], .sq 2 (n + 3)])
  β : OneCoin t.rounds[t.k + 2]! (encs [.bytes pr.tauCommit, .sq 1 1])
  columns : (t.rounds[t.k + 3]!).n = innerQueries ∧
    AnswersL t.rounds[t.k + 3]! (encs [.vec pr.y.toList, .sq 2 innerQueries])

/-! ## The same leaves -/

/-- A column's typed leaf is the deployed one. -/
theorem columnLeaf_deployed (u v : F128) (salt : ByteArray) :
    hmLeaf [word u, word v] (saltBits salt) =
      _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash (u.toBytes ++ v.toBytes)) salt := by
  refine (hm96_hashes.leaf_eq #[u, v] salt).trans ?_
  change _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash (MerkleScheme.rowBytes #[u, v])) salt = _
  simp [MerkleScheme.rowBytes, F128.pushBytes]

theorem hmTau_deployed (τ : F128) (salt : ByteArray) :
    hmTau (word τ) (saltBits salt) = _root_.Flock.Zk.tauCommitment τ salt := by
  rw [hmTau, pack_word, saltOf_bits]

/-- A property of every entry of a list zipped with another of its length, index by index. -/
theorem forall_zip {α β : Type} [Inhabited α] [Inhabited β] (xs : List α) (ys : List β) (h : ys.length = xs.length)
    (P : α × β → Prop) : (∀ e ∈ xs.zip ys, P e) ↔ ∀ j < xs.length, P (xs[j]!, ys[j]!) := by
  rw [List.forall_mem_iff_getElem]
  simp only [List.length_zip, h, Nat.min_self, List.getElem_zip]
  refine forall_congr' fun j => forall_congr' fun hj => ?_
  rw [getElem!_pos xs j hj, getElem!_pos ys j (by omega)]

/-! ## The same verdict -/

/-- What the deployed inner check tests, at its coins. -/
def InnerChecks (S : Constraints) (pr : _root_.Flock.Zk.InnerProof) (l : _root_.Flock.Zk.Lin) (β : F128)
    (ws : Array F128) : Prop :=
  (pr.y.size = padCount S + innerPadding ∧ pr.opened.size = innerQueries ∧ pr.salts.size = innerQueries ∧
      pr.paths.size = innerQueries ∧ pr.root.size = 64 ∧ pr.tauCommit.size = 64 ∧ pr.tauSalt.size = 192) ∧
    β ≠ 0 ∧ _root_.Flock.Zk.tauCommitment pr.tau pr.tauSalt = pr.tauCommit ∧
    _root_.Flock.dot l.a pr.y = l.c + β * pr.tau ∧
    ∀ k < innerQueries,
      _root_.Flock.Zk.codeAt pr.y (ws[k]!.lo.toNat % 2 ^ innerDepth (padCount S)) =
          (pr.opened[k]!).1 + β * (pr.opened[k]!).2 ∧
        (pr.paths[k]!).size = innerDepth (padCount S) ∧
        _root_.Flock.climb MerkleScheme.hm96Sha512 (_root_.Flock.Hm96.Default512.leaf
            (_root_.Flock.Sha512.hash ((pr.opened[k]!).1.toBytes ++ (pr.opened[k]!).2.toBytes)) pr.salts[k]!)
          (ws[k]!.lo.toNat % 2 ^ innerDepth (padCount S)) (pr.paths[k]!).toList = pr.root

/-- **The typed inner check at the deployed scheme**: its equations and its bit, read from the inner proof and the
    record's rounds from round k. -/
def innerCheck (S : Constraints) (pr : _root_.Flock.Zk.InnerProof) (finalC : F128)
    (rs : List (Equation (Affine F128 (padCount S)))) (rounds : Array Round) (k : ℕ) : List (Equation F128) × Bool :=
  checkInner hmNode hmLeaf hmTau word innerPoint (fun w => w.lo.toNat) pr.root rs (innerResponse pr finalC)
    (innerCoins rounds k) (innerOpenings pr)

/-- **The typed equations and bit are the deployed tests**, on rounds that hold their coins. -/
theorem innerChecks_iff {S : Constraints} (pr : _root_.Flock.Zk.InnerProof) (finalC : F128)
    {cons : Array (String × _root_.Flock.Zk.Lin)} {rs : List (Equation (Affine F128 (padCount S)))}
    (rows : RowsAre cons rs) (rounds : Array Round) (k : ℕ) (hγ : (coinsAt rounds (k + 1)).size = rs.length + 3)
    (hws : (coinsAt rounds (k + 3)).size = innerQueries) :
    InnerChecks S pr (_root_.Flock.Zk.Lin.combo (coinsAt rounds (k + 1))
        ((cons ++ _root_.Flock.Zk.triple (layoutOf S) (oneAt rounds k) pr.rho pr.sigma).map (·.2)) (padCount S))
        (oneAt rounds (k + 2)) (coinsAt rounds (k + 3)) ↔
      InnerWidths pr ∧ Hold (innerCheck S pr finalC rs rounds k).1 ∧ (innerCheck S pr finalC rs rounds k).2 = true := by
  have all : RowsAre (cons ++ _root_.Flock.Zk.triple (layoutOf S) (oneAt rounds k) pr.rho pr.sigma)
      (rs ++ tripleRows (S := S) (oneAt rounds k) pr.rho pr.sigma) := by
    unfold RowsAre
    rw [Array.toList_append]
    exact List.rel_append rows (triple_deployed _ _ _)
  have count : (rs ++ tripleRows (S := S) (oneAt rounds k) pr.rho pr.sigma).length = rs.length + 3 := by
    simp [tripleRows]
  have form := batchRows_deployed all (coinsAt rounds (k + 1)) (hγ.trans count.symm)
  by_cases sizes : pr.y.size = padCount S + innerPadding ∧ pr.opened.size = innerQueries ∧
      pr.salts.size = innerQueries ∧ pr.paths.size = innerQueries
  swap
  · refine ⟨fun h => absurd ⟨h.1.1, h.1.2.1, h.1.2.2.1, h.1.2.2.2.1⟩ sizes, fun ⟨_, _, h⟩ => absurd ?_ sizes⟩
    simp only [innerCheck, checkInner, innerResponse, innerOpenings, List.length_map, Array.length_toList,
      Bool.and_eq_true, beq_iff_eq] at h
    exact ⟨h.1.1.1.1.1.1.1.2, h.1.1.1.1.1.2, h.1.1.1.1.2, h.1.1.1.2⟩
  obtain ⟨hy, ho, hs, hp⟩ := sizes
  obtain ⟨js, hjs⟩ : ∃ js, columnsAt (k := padCount S) (fun w : F128 => w.lo.toNat) (coinsAt rounds (k + 3)).toList =
      js := ⟨_, rfl⟩
  have hj : js.length = innerQueries := by simp [← hjs, columnsAt, hws]
  have jth : ∀ j < innerQueries,
      js[j]! = (coinsAt rounds (k + 3))[j]!.lo.toNat % 2 ^ innerDepth (padCount S) := fun j lt => by
    rw [getElem!_pos js j (by omega), getElem!_pos (coinsAt rounds (k + 3)) j (by omega)]
    simp [← hjs, columnsAt]
  have equations : Hold (innerCheck S pr finalC rs rounds k).1 ↔
      _root_.Flock.dot (_root_.Flock.Zk.Lin.combo (coinsAt rounds (k + 1)) ((cons ++ _root_.Flock.Zk.triple (layoutOf S)
          (oneAt rounds k) pr.rho pr.sigma).map (·.2)) (padCount S)).a pr.y =
        (_root_.Flock.Zk.Lin.combo (coinsAt rounds (k + 1)) ((cons ++ _root_.Flock.Zk.triple (layoutOf S)
          (oneAt rounds k) pr.rho pr.sigma).map (·.2)) (padCount S)).c + oneAt rounds (k + 2) * pr.tau ∧
        ∀ j < innerQueries,
          _root_.Flock.Zk.codeAt pr.y ((coinsAt rounds (k + 3))[j]!.lo.toNat % 2 ^ innerDepth (padCount S)) =
          (pr.opened[j]!).1 + oneAt rounds (k + 2) * (pr.opened[j]!).2 := by
    rw [← padDot_deployed form, form.const]
    simp only [Hold, innerCheck, checkInner, innerResponse, innerCoins, innerOpenings, hjs, List.mem_cons,
      forall_eq_or_imp, List.forall_mem_map]
    refine and_congr Iff.rfl ((forall_zip js pr.opened.toList (by simp [hj, ho]) _).trans ?_)
    rw [hj]
    refine forall_congr' fun j => forall_congr' fun lt => ?_
    rw [jth j lt, getElem!_pos pr.opened.toList j (by simp; omega), getElem!_pos pr.opened j (by omega),
      Array.getElem_toList, _root_.Flock.Zk.codeAt, ← Array.foldr_toList]
    exact Iff.rfl
  have bit : (innerCheck S pr finalC rs rounds k).2 = true ↔
      oneAt rounds (k + 2) ≠ 0 ∧ _root_.Flock.Zk.tauCommitment pr.tau pr.tauSalt = pr.tauCommit ∧
        ∀ j < innerQueries, (pr.paths[j]!).size = innerDepth (padCount S) ∧
          _root_.Flock.climb MerkleScheme.hm96Sha512 (_root_.Flock.Hm96.Default512.leaf
              (_root_.Flock.Sha512.hash ((pr.opened[j]!).1.toBytes ++ (pr.opened[j]!).2.toBytes)) pr.salts[j]!)
            ((coinsAt rounds (k + 3))[j]!.lo.toNat % 2 ^ innerDepth (padCount S)) (pr.paths[j]!).toList = pr.root := by
    have hγ' : (coinsAt rounds (k + 1)).toList.length =
        (rs ++ tripleRows (S := S) (oneAt rounds k) pr.rho pr.sigma).length := by rw [count]; simpa using hγ
    simp only [innerCheck, checkInner, innerResponse, innerCoins, innerOpenings, hγ', hjs, List.length_map,
      Array.length_toList, hy, ho, hs, hp, hws, beq_self_eq_true, Bool.true_and, Bool.and_eq_true, Bool.not_eq_true',
      beq_iff_eq, hmTau_deployed]
    rw [and_assoc]
    refine and_congr decide_eq_false_iff_not (and_congr Iff.rfl ?_)
    refine (all_zip4 js pr.opened.toList (pr.salts.toList.map saltBits) (pr.paths.toList.map (·.toList)) _
      (by simp [hj, ho]) (by simp [hj, hs]) (by simp [hj, hp])).trans ?_
    rw [hj]
    refine forall_congr' fun j => forall_congr' fun lt => ?_
    rw [jth j lt, getElem!_pos pr.opened.toList j (by simp; omega), getElem!_pos pr.opened j (by omega),
      getElem!_pos (pr.salts.toList.map _) j (by simp; omega), getElem!_pos pr.salts j (by omega),
      getElem!_pos (pr.paths.toList.map _) j (by simp; omega), getElem!_pos pr.paths j (by omega)]
    simp only [List.getElem_map, Array.getElem_toList, Array.length_toList, columnLeaf_deployed, Bool.and_eq_true,
      beq_iff_eq, climb_deployed]
  rw [equations, bit, InnerWidths, InnerChecks]
  constructor
  · rintro ⟨⟨-, -, -, -, -, -, salt⟩, hβ, hτ, dot, columns⟩
    exact ⟨salt, ⟨dot, fun j lt => (columns j lt).1⟩, hβ, hτ, fun j lt => (columns j lt).2⟩
  · rintro ⟨salt, ⟨dot, codes⟩, hβ, hτ, paths⟩
    refine ⟨⟨hy, ho, hs, hp, ?_, ?_, salt⟩, hβ, hτ, dot, fun j lt => ⟨codes j lt, paths j lt⟩⟩
    · rw [← (paths 0 (by decide)).2]
      exact climb_size hm96_hashes _ (sha512_size _) _ _
    · rw [← hτ]
      exact sha512_size _

/-! ## The run -/

theorem bytes_beq_iff {a b : ByteArray} : (a == b) = true ↔ a = b :=
  ⟨bytes_eq_of_beq, fun h => by rw [h]; exact beq_self_eq_true b.data⟩

theorem isZero_iff {a : F128} : (!a.isZero) = true ↔ a ≠ 0 := by
  rw [Bool.not_eq_true', ← Bool.not_eq_true]
  exact not_congr ⟨FlockLevel3.F128.isZero_iff a, fun h => by rw [h]; rfl⟩

/-- **The deployed inner check accepts exactly where the typed one does**, on rows that are the typed ones and a record
    whose rounds hold their coins: it returns only on a record that answers its four rounds, having read those four, and
    exactly where τ's salt has its width and the typed equations and bit hold. -/
theorem inner_run_iff (S : Constraints) (pr : _root_.Flock.Zk.InnerProof) (finalC : F128)
    (cons : Array (String × _root_.Flock.Zk.Lin)) (rs : List (Equation (Affine F128 (padCount S))))
    (rows : RowsAre cons rs) (t t' : _root_.Flock.Transcript) (wf : RoundsWF t.rounds) :
    _root_.Flock.Zk.verifyInner (layoutOf S) pr finalC cons t = .ok ((), t') ↔
      t' = ⟨t.rounds, t.k + 4, ByteArray.empty⟩ ∧ InnerAnswered pr finalC rs.length t ∧ InnerWidths pr ∧
        Hold (innerCheck S pr finalC rs t.rounds t.k).1 ∧ (innerCheck S pr finalC rs t.rounds t.k).2 = true := by
  have count : cons.size = rs.length := by simpa using rows.length_eq
  have run : _root_.Flock.Zk.verifyInner (layoutOf S) pr finalC cons t = .ok ((), t') ↔
      t' = ⟨t.rounds, t.k + 4, ByteArray.empty⟩ ∧ InnerAnswered pr finalC rs.length t ∧
        InnerChecks S pr (_root_.Flock.Zk.Lin.combo (coinsAt t.rounds (t.k + 1))
          ((cons ++ _root_.Flock.Zk.triple (layoutOf S) (oneAt t.rounds t.k) pr.rho pr.sigma).map (·.2)) (padCount S))
          (oneAt t.rounds (t.k + 2)) (coinsAt t.rounds (t.k + 3)) := by
    have size : (cons ++ _root_.Flock.Zk.triple (layoutOf S) ((t.rounds[t.k]!).coins.getD 0 0) pr.rho pr.sigma).size =
        rs.length + 3 := by simp [_root_.Flock.Zk.triple, count]
    have pow : ((layoutOf S).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE =
        2 ^ innerDepth (padCount S) := by rw [layoutOf_len]; exact innerDepth_pow (padCount S)
    unfold _root_.Flock.Zk.verifyInner
    dsimp only
    rw [check_iff, bind_of_ok (label_eq _ _), bind_of_ok (absorbF_eq _ _), sample_iff, bind_of_ok (absorbSlice_eq _ _)]
    unfold sampleVec
    rw [squeeze_iff (by simp [_root_.Flock.Zk.triple]), bind_of_ok (absorbBytes_eq _ _), sample_iff, check_iff,
      bind_of_ok (absorbSlice_eq _ _), squeeze_iff (by decide), check_iff, check_iff]
    dsimp only
    have loop : ∀ (u : _root_.Flock.Transcript) (b : Unit × _root_.Flock.Transcript)
        (body : ℕ → PUnit → TM (ForInStep PUnit)),
        ((forIn [:_root_.Flock.Zk.Q] PUnit.unit body : TM PUnit) >>= fun _ => pure ()) u = .ok b ↔
          (forIn [:_root_.Flock.Zk.Q] PUnit.unit body : TM PUnit) u = .ok b := fun u b body => by
      rw [show ((forIn [:_root_.Flock.Zk.Q] PUnit.unit body : TM PUnit) >>= fun _ => pure ()) =
        (forIn [:_root_.Flock.Zk.Q] PUnit.unit body : TM PUnit) from bind_pure _]
    rw [loop, loop_iff _ (fun j => _root_.Flock.Zk.codeAt pr.y ((coinsAt t.rounds (t.k + 3))[j]!.lo.toNat %
          2 ^ innerDepth (padCount S)) = (pr.opened[j]!).1 + oneAt t.rounds (t.k + 2) * (pr.opened[j]!).2 ∧
        (pr.paths[j]!).size = innerDepth (padCount S) ∧
        _root_.Flock.climb MerkleScheme.hm96Sha512 (_root_.Flock.Hm96.Default512.leaf
            (_root_.Flock.Sha512.hash ((pr.opened[j]!).1.toBytes ++ (pr.opened[j]!).2.toBytes)) pr.salts[j]!)
          ((coinsAt t.rounds (t.k + 3))[j]!.lo.toNat % 2 ^ innerDepth (padCount S)) (pr.paths[j]!).toList = pr.root)
      (fun j s b => ?_)]
    · simp only [label_enc, absorbF_enc, absorbSlice_enc, absorbBytes_enc, Bool.and_eq_true, beq_iff_eq, bytes_beq_iff,
        isZero_iff, layoutOf_len, size]
      constructor
      · rintro ⟨⟨⟨⟨⟨⟨⟨hy, ho⟩, hs⟩, hp⟩, hr⟩, hc⟩, salt⟩, h₀, h₁, h₂, hβ, h₃, hτ, hdot, hcol, e⟩
        exact ⟨congrArg Prod.snd e, ⟨by simpa [encs] using h₀, by simpa [encs] using h₁, by simpa [encs] using h₂,
          show (t.rounds[t.k + 1 + 1 + 1]!).n = _root_.Flock.Zk.Q ∧ AnswersL t.rounds[t.k + 1 + 1 + 1]!
            (encs [.vec pr.y.toList, .sq 2 _root_.Flock.Zk.Q]) from by
            simpa [encs] using h₃⟩, ⟨hy, ho, hs, hp, hr, hc, salt⟩, hβ, hτ, hdot, hcol⟩
      · rintro ⟨e, ⟨h₀, h₁, h₂, h₃⟩, ⟨hy, ho, hs, hp, hr, hc, salt⟩, hβ, hτ, hdot, hcol⟩
        replace h₃ : (t.rounds[t.k + 1 + 1 + 1]!).n = _root_.Flock.Zk.Q ∧ AnswersL t.rounds[t.k + 1 + 1 + 1]!
            (encs [.vec pr.y.toList, .sq 2 _root_.Flock.Zk.Q]) := h₃
        exact ⟨⟨⟨⟨⟨⟨⟨hy, ho⟩, hs⟩, hp⟩, hr⟩, hc⟩, salt⟩, by simpa [encs] using h₀, by simpa [encs] using h₁,
          by simpa [encs] using h₂, hβ, by simpa [encs] using h₃, hτ, hdot, hcol, by rw [e]⟩
    · rw [check_iff, check_iff, check_iff, FlockSoundness.Discharge.ZkExec.map_lo_getElem!, pow, Nat.log2_two_pow,
        beq_iff_eq, beq_iff_eq, bytes_beq_iff, and_assoc, and_assoc]
      refine and_congr_right fun _ => and_congr_right fun _ => and_congr_right fun _ => ?_
      exact ⟨fun h => (Except.ok.inj h).symm, fun h => h ▸ rfl⟩
  rw [run]
  refine and_congr_right fun _ => and_congr_right fun answered => ?_
  exact innerChecks_iff pr finalC rows t.rounds t.k ((RoundsWF.get wf _).trans answered.batch.1)
    ((RoundsWF.get wf _).trans answered.columns.1)

/-- **The two inner checks accept the same proofs**, on a record that answers the inner check's rounds. -/
theorem inner_iff (S : Constraints) (pr : _root_.Flock.Zk.InnerProof) (finalC : F128)
    (cons : Array (String × _root_.Flock.Zk.Lin)) (rs : List (Equation (Affine F128 (padCount S))))
    (rows : RowsAre cons rs) (t : _root_.Flock.Transcript) (wf : RoundsWF t.rounds)
    (answered : InnerAnswered pr finalC rs.length t) :
    (∃ t', _root_.Flock.Zk.verifyInner (layoutOf S) pr finalC cons t = .ok ((), t')) ↔
      InnerWidths pr ∧ Hold (innerCheck S pr finalC rs t.rounds t.k).1 ∧
        (innerCheck S pr finalC rs t.rounds t.k).2 = true := by
  simp only [inner_run_iff S pr finalC cons rs rows t _ wf, answered, true_and, exists_eq_left]

end Constructions.FlockTyped.Deployed
