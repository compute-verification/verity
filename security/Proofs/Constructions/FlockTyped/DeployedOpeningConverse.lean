module

public import Proofs.Constructions.FlockTyped.DeployedOpeningLoop
public import Proofs.Flock.VBridge.Algebra.LigeritoConverse

/-! The deployed opening (`Flock.ligerito`) runs where the typed check accepts, piece by piece: the rounds a coin array
makes (`roundsOf`), the coin counts the run reads (`Answered`), a run whose end state is only described
(`RunsL.ex_bind`), the deployed lane rounds on the coins (`lanes_runs`), the level loop (`loop_runs`), and a level's
Merkle check from the typed paths (`merkle_of_paths`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState LM)
open _root_.Flock.RecAlgebra (RunsT RunsL)

/-! ## The coins -/

/-- The rounds of a coin array: round j draws C[j]. -/
def roundsOf (C : Array (Array F128)) : Array Round := C.map fun v => { n := v.size, sha := ByteArray.empty, coins := v }

theorem coinsAt_roundsOf (C : Array (Array F128)) (j : ℕ) : coinsAt (roundsOf C) j = C[j]! := by
  unfold coinsAt roundsOf
  by_cases h : j < C.size
  · rw [getElem!_pos _ j (by simpa using h), getElem!_pos C j h, Array.getElem_map]
  · rw [getElem!_neg _ j (by simpa using h), getElem!_neg C j h]
    rfl

/-- The first round of level l's queries: after its lane coins, and below the last level after its samples' four. -/
def queryAt (m k l : ℕ) : ℕ := startAt m k l + (levelAt m l).lanes + if l + 1 < levelsAt m then 4 else 0

/-- **The coin counts the deployed run reads**, from round k: level 0's point and its batching coin; every level's lane
coins, of K; each level below the last, its next table's two points, of that table's columns' bits and one more, each
with its batching coin; and every level's queries, its consistency coins (log₂(q − 1) + 1) and its batching coin. -/
structure Answered (m : ℕ) (C : Array (Array F128)) (k : ℕ) : Prop where
  point : (C[k]!).size = m - 7
  batch : (C[k + 1]!).size = 1
  lanes : ∀ l < levelsAt m, ∀ i < (levelAt m l).lanes, (C[startAt m k l + i]!).size = 2
  samples : ∀ l, l + 1 < levelsAt m →
    (C[startAt m k l + (levelAt m l).lanes]!).size = (levelAt m l).cols + 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 1]!).size = 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 2]!).size = (levelAt m l).cols + 1 ∧
      (C[startAt m k l + (levelAt m l).lanes + 3]!).size = 1
  queries : ∀ l < levelsAt m, (C[queryAt m k l]!).size = (levelAt m l).queries ∧
    (C[queryAt m k l + 1]!).size = Nat.log2 ((levelAt m l).queries - 1) + 1 ∧ (C[queryAt m k l + 2]!).size = 1

/-! ## Runs described by their end -/

variable {C : Array (Array F128)} {α β : Type}

/-- A run of `x` then a described run of `f` is a described run of `x >>= f`. -/
theorem RunsL.ex_bind {x : LM α} {f : α → LM β} {st st₁ : LState} {k k₁ : ℕ} {a : α}
    {Q : β → LState → ℕ → Prop} (hx : RunsL C x st k k₁ a st₁)
    (hf : ∃ b st₂ k₂, RunsL C (f a) st₁ k₁ k₂ b st₂ ∧ Q b st₂ k₂) :
    ∃ b st₂ k₂, RunsL C (x >>= f) st k k₂ b st₂ ∧ Q b st₂ k₂ := by
  obtain ⟨b, st₂, k₂, h, hq⟩ := hf
  exact ⟨b, st₂, k₂, _root_.Flock.RecAlgebra.RunsL.bind hx h, hq⟩

/-- `RunsL.ex_bind`, the cursor after `x` written as `k₂`. -/
theorem RunsL.ex_bind_at {x : LM α} {f : α → LM β} {st st₁ : LState} {k k₁ : ℕ} {a : α} (k₂ : ℕ)
    {Q : β → LState → ℕ → Prop} (hx : RunsL C x st k k₁ a st₁) (hk : k₁ = k₂)
    (hf : ∃ b st₂ k₃, RunsL C (f a) st₁ k₂ k₃ b st₂ ∧ Q b st₂ k₃) :
    ∃ b st₂ k₃, RunsL C (x >>= f) st k k₃ b st₂ ∧ Q b st₂ k₃ := by
  subst hk
  exact RunsL.ex_bind hx hf

/-- A described run, its end state then any, is a run of `ligerito`'s last step. -/
theorem RunsT.of_ex {y : LM Unit} {st : LState} {k K : ℕ}
    (h : ∃ b st' k', RunsL C y st k k' b st' ∧ k' = K) :
    RunsT C (StateT.run y st >>= fun _ => pure ()) k K () := by
  obtain ⟨b, st', k', h, rfl⟩ := h
  exact _root_.Flock.RecAlgebra.RunsT.bind (a := (b, st')) h (_root_.Flock.RecAlgebra.RunsT.pure ())

theorem RunsL.ex_get {f : LState → LM β} {st : LState} {k : ℕ} {Q : β → LState → ℕ → Prop}
    (hf : ∃ b st₂ k₂, RunsL C (f st) st k k₂ b st₂ ∧ Q b st₂ k₂) :
    ∃ b st₂ k₂, RunsL C ((MonadState.get : LM LState) >>= f) st k k₂ b st₂ ∧ Q b st₂ k₂ :=
  RunsL.ex_bind _root_.Flock.RecAlgebra.RunsL.get' hf

/-- **The level loop runs**: every iteration below the last keeps `Inv` (`hmid`), and the last ends in `Last`. -/
theorem loop_runs {σ : Type} (body : ℕ → σ → LM (ForInStep σ)) (R : ℕ) (Inv : ℕ → σ → LState → ℕ → Prop)
    (Last : σ → LState → ℕ → Prop)
    (hmid : ∀ i v st k, i + 1 < R → Inv i v st k →
      ∃ b st' k', RunsL C (body i v) st k k' b st' ∧ ∃ v', b = .yield v' ∧ Inv (i + 1) v' st' k')
    (hlast : ∀ i v st k, i + 1 = R → Inv i v st k →
      ∃ b st' k', RunsL C (body i v) st k k' b st' ∧ ∃ v', b = .yield v' ∧ Last v' st' k') :
    ∀ (fuel i : ℕ) (v : σ) (st : LState) (k : ℕ), i + fuel = R → 0 < fuel → Inv i v st k →
      ∃ v' st' k', RunsL C (forIn (List.range' i fuel) v body) st k k' v' st' ∧ Last v' st' k'
  | 0, _, _, _, _, _, h0, _ => absurd h0 (lt_irrefl 0)
  | fuel + 1, i, v, st, k, hR, _, hinv => by
    rw [List.range'_succ, List.forIn_cons]
    rcases fuel with _ | fuel
    · obtain ⟨_, st', k', h, v', rfl, hl⟩ := hlast i v st k (by omega) hinv
      refine RunsL.ex_bind h ⟨v', st', k', ?_, hl⟩
      simp only [List.range'_zero, List.forIn_nil]
      exact _root_.Flock.RecAlgebra.RunsL.pure _
    · obtain ⟨_, st', k', h, v', rfl, hi⟩ := hmid i v st k (by omega) hinv
      exact RunsL.ex_bind h (loop_runs body R Inv Last hmid hlast (fuel + 1) (i + 1) v' st' k' (by omega) (by omega) hi)

/-- `loop_runs` over the deployed loop's range. -/
theorem loop_runs_range {σ : Type} (body : ℕ → σ → LM (ForInStep σ)) (R : ℕ) (Inv : ℕ → σ → LState → ℕ → Prop)
    (Last : σ → LState → ℕ → Prop)
    (hmid : ∀ i v st k, i + 1 < R → Inv i v st k →
      ∃ b st' k', RunsL C (body i v) st k k' b st' ∧ ∃ v', b = .yield v' ∧ Inv (i + 1) v' st' k')
    (hlast : ∀ i v st k, i + 1 = R → Inv i v st k →
      ∃ b st' k', RunsL C (body i v) st k k' b st' ∧ ∃ v', b = .yield v' ∧ Last v' st' k')
    (v : σ) (st : LState) (k : ℕ) (hR : 0 < R) (hinv : Inv 0 v st k) :
    ∃ v' st' k', RunsL C (forIn [:R] v body) st k k' v' st' ∧ Last v' st' k' := by
  rw [FlockSoundness.Refine.lforIn_range_eq]
  exact loop_runs body R Inv Last hmid hlast R 0 v st k (by omega) hR hinv

/-- A described run of `x`, each of whose ends runs `f` as described, is a described run of `x >>= f`. -/
theorem RunsL.ex_seq {x : LM α} {f : α → LM β} {st : LState} {k : ℕ} {P : α → LState → ℕ → Prop}
    {Q : β → LState → ℕ → Prop} (hx : ∃ a st₁ k₁, RunsL C x st k k₁ a st₁ ∧ P a st₁ k₁)
    (hf : ∀ a st₁ k₁, P a st₁ k₁ → ∃ b st₂ k₂, RunsL C (f a) st₁ k₁ k₂ b st₂ ∧ Q b st₂ k₂) :
    ∃ b st₂ k₂, RunsL C (x >>= f) st k k₂ b st₂ ∧ Q b st₂ k₂ := by
  obtain ⟨a, st₁, k₁, h, hp⟩ := hx
  exact RunsL.ex_bind h (hf a st₁ k₁ hp)

/-! ## The lane rounds -/

theorem widesFrom_succ (rs : Array Round) (j n : ℕ) :
    widesFrom rs j (n + 1) = wideAt rs j :: widesFrom rs (j + 1) n := by
  simp only [widesFrom, List.range_succ_eq_map, List.map_cons, List.map_map, Function.comp_def, Nat.add_zero]
  congr 1
  exact List.map_congr_left fun i _ => by rw [show j + (i + 1) = j + 1 + i by omega]

theorem msgsFrom_succ (p : LigeritoProof) (a n : ℕ) :
    msgsFrom p a (n + 1) = unsaid p.messages[a]! :: msgsFrom p (a + 1) n := by
  simp only [msgsFrom, List.range_succ_eq_map, List.map_cons, List.map_map, Function.comp_def, Nat.add_zero]
  congr 1
  exact List.map_congr_left fun i _ => by rw [show a + (i + 1) = a + 1 + i by omega]

theorem laneFold_cons (m : Said F128) (ms : List (Said F128)) (r : Wide F128) (rs : List (Wide F128))
    (a : F256 × _root_.Flock.Poly) :
    laneFold (m :: ms) (r :: rs) a = laneFold ms rs (a.2.eval (wide r), _root_.Flock.Poly.ofMsg (said m) (a.2.eval (wide r))) :=
  rfl

theorem wide_wideAt (C : Array (Array F128)) (j : ℕ) :
    wide (wideAt (roundsOf C) j) = (⟨(C[j]!).getD 0 0, (C[j]!).getD 1 0⟩ : F256) := by
  simp only [wide, wideAt, coinsAt_roundsOf]

/-- **The deployed lane rounds run**: n challenges from round k, each a K coin and the next message, when each round
has two coins and the messages last. -/
theorem lanes_runs (p : LigeritoProof) : ∀ (n a : ℕ) (chs : Array F256) (st : LState) (k : ℕ),
    (∀ i < n, (C[k + i]!).size = 2) → st.msg + n ≤ p.messages.size →
    RunsL C (forIn (List.range' a n) chs fun _ chs =>
        _root_.Flock.challenge p >>= fun x => pure (ForInStep.yield (chs.push x))) st k (k + n)
      (chs ++ ((widesFrom (roundsOf C) k n).map wide).toArray)
      { st with s := (laneFold (msgsFrom p st.msg n) (widesFrom (roundsOf C) k n) (st.s, st.q)).1,
                q := (laneFold (msgsFrom p st.msg n) (widesFrom (roundsOf C) k n) (st.s, st.q)).2,
                msg := st.msg + n }
  | 0, a, chs, st, k, _, _ => by
    simp only [List.range'_zero, List.forIn_nil]
    refine _root_.Flock.RecAlgebra.RunsL.cast (_root_.Flock.RecAlgebra.RunsL.pure _) rfl (by simp [widesFrom]) ?_
    cases st
    simp [laneFold, msgsFrom, widesFrom]
  | n + 1, a, chs, st, k, hc, hm => by
    have hlt : st.msg < p.messages.size := by omega
    rw [List.range'_succ, List.forIn_cons]
    refine _root_.Flock.RecAlgebra.RunsL.bind (_root_.Flock.RecAlgebra.RunsL.bind
      (_root_.Flock.RecAlgebra.challenge_runs (hc 0 (by omega)) (Array.getElem?_eq_getElem hlt))
      (_root_.Flock.RecAlgebra.RunsL.pure _)) ?_
    refine _root_.Flock.RecAlgebra.RunsL.cast (lanes_runs p n (a + 1) _ _ (k + 1)
      (fun i hi => by rw [show k + 1 + i = k + (i + 1) by omega]; exact hc _ (by omega)) (by simp only; omega))
      (by omega) ?_ ?_
    · rw [widesFrom_succ, List.map_cons, wide_wideAt]
      simp
    · rw [widesFrom_succ, msgsFrom_succ, laneFold_cons, wide_wideAt, getElem!_pos p.messages st.msg hlt,
        said_unsaid]
      cases st
      simp only [LState.mk.injEq, and_true, true_and]
      omega

/-! ## A level's Merkle check -/

theorem getElem!_eq {γ : Type} [Inhabited γ] (a : Array γ) {i j : ℕ} (h : i = j) (hj : j < a.size) :
    a[i]! = a[j]'hj := by
  subst h
  exact getElem!_pos a i hj

/-- A level's deployed query positions are the typed ones. -/
theorem pos_deployed (m : ℕ) (C : Array (Array F128)) (k l : ℕ) (dl : _root_.Flock.Level)
    (hd : dl.d = (levelAt m l).d) (hs : dl.strata.toList = (levelAt m l).strata) (hq : dl.q = (levelAt m l).queries)
    (hn : (C[queryAt m k l]!).size = dl.q) :
    (_root_.Flock.positions dl C[queryAt m k l]!).toList = posOf m (roundsOf C) k l := by
  have hpos := positions_deployed (levelAt m l) dl (by rw [hs]) hd.symm (C[queryAt m k l]!).toList (by
    simp only [Array.length_toList]; omega)
  simp only [Array.toArray_toList] at hpos
  rw [← hpos]
  unfold posOf
  rw [coinsAt_roundsOf]
  rfl

section paths
variable {ms : _root_.Flock.MerkleScheme} {word : F128 → Word}
  {leaf : List Word → List Bool → ByteArray} (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)

open FlockSoundness.Refine in
include hh salted in
/-- **A level's deployed Merkle check passes where its typed paths verify**, at a level matching the typed one, on the
level's cap, opened rows and query coins, with the digests' widths the typed paths cannot see. -/
theorem merkle_of_paths (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k l : ℕ)
    (hl : l < levelsAt m) (dl : _root_.Flock.Level) (hq : dl.q = (levelAt m l).queries)
    (hla : dl.lanes = (levelAt m l).lanes) (hd : dl.d = (levelAt m l).d) (hc : dl.cap = (levelAt m l).cap)
    (hs : dl.strata.toList = (levelAt m l).strata) (hseam : LevelSeam dl)
    (rows : Array (Array F128)) (sibs salts : Array ByteArray) (ho : openedAt m p l = (rows, sibs, salts))
    (coins : Array F128) (hco : coins = coinsAt rs (queryAt m k l)) (hn : coins.size = dl.q)
    (hw : Widths m cap p l) (hp : PathsAt m ms.node leaf (8 * ms.saltBytes) word cap p rs k l) :
    _root_.Flock.merkleCheck ms (capOf cap p l) dl.cap dl.d (_root_.Flock.positions dl coins) rows sibs salts
      (2 ^ dl.lanes) = .ok () := by
  have hpos := positions_deployed (levelAt m l) dl (by rw [hs]) hd.symm coins.toList (by
    simp only [Array.length_toList]; omega)
  simp only [Array.toArray_toList] at hpos
  have hsz := positions_size dl hseam coins
  have hpos' : (_root_.Flock.positions dl coins).toList = posOf m rs k l := by subst hco; exact hpos.symm
  have e : _root_.Flock.positions dl coins = (posOf m rs k l).toArray := by rw [← hpos']
  have hpl : (posOf m rs k l).length = (levelAt m l).queries := by
    rw [← hpos', Array.length_toList, hsz, hq]
  rw [hc, hd, hla, e]
  refine (merkleCheck_iff hh salted (levelAt m l) _ _ rows sibs salts).mpr ⟨⟨hw.1, ?_, ?_⟩, ?_⟩
  · have := hw.2.1
    rw [ho] at this
    exact this
  · have := hw.2.2
    rw [ho] at this
    simp only [List.size_toArray, hpl]
    exact this
  · unfold PathsAt openingsOf at hp
    rw [getD_range_map _ hl, ho] at hp
    simp only [List.size_toArray, hpl]
    exact hp

end paths

end Constructions.FlockTyped.Deployed.Converse
