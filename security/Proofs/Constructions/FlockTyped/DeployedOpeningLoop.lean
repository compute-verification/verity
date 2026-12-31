module

public import Proofs.Constructions.FlockTyped.DeployedOpeningRun

/-! The deployed opening's run, piece by piece, beside the typed check's: its lane rounds (`challenges_run`), a level's
claim (`level_eq`, `level_tracks`), queries and paths (`merkle_level`, `enforced_level`), what the run carries between
levels (`Sim`, `LoopInv`) and the level loop beside the typed fold (`loop_run`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round)

/-! ## The deployed lane rounds -/

open FlockSoundness.Refine in
theorem getElem!_of_some {α : Type} [Inhabited α] {a : Array α} {i : ℕ} {x : α} (h : a[i]? = some x) : a[i]! = x := by
  rw [getElem!_def, h]

theorem zip_map_map {α β γ : Type} (l : List α) (f : α → β) (g : α → γ) :
    (l.map f).zip (l.map g) = l.map fun x => (f x, g x) := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [ih]

/-- The deployed lane rounds' fold: each coin's evaluation of the polynomial, then the next message's polynomial. -/
def laneFold (ms : List (Said F128)) (rs : List (Wide F128)) (a : F256 × _root_.Flock.Poly) : F256 × _root_.Flock.Poly :=
  (ms.zip rs).foldl (fun (a : F256 × _root_.Flock.Poly) (mr : Said F128 × Wide F128) =>
    (a.2.eval (wide mr.2), _root_.Flock.Poly.ofMsg (said mr.1) (a.2.eval (wide mr.2)))) a

/-- The messages from a, and the coins from round j, of n lane rounds. -/
def msgsFrom (p : LigeritoProof) (a n : ℕ) : List (Said F128) := (List.range n).map fun i => unsaid p.messages[a + i]!
def widesFrom (rs : Array Round) (j n : ℕ) : List (Wide F128) := (List.range n).map fun i => wideAt rs (j + i)

open FlockSoundness.Refine _root_.Flock in
/-- **The deployed lane rounds**: n challenges from round t.k, each a K coin and the next message. -/
theorem challenges_run (p : LigeritoProof) : ∀ (n a : ℕ) (chs chs' : Array F256) (st st' : LState) (t t' : Transcript),
    forIn (List.range' a n) chs (fun _ chs => challenge p >>= fun x => pure (ForInStep.yield (chs.push x))) st t =
      .ok ((chs', st'), t') →
    t'.rounds = t.rounds ∧ t'.k = t.k + n ∧ (∀ j < n, (t.rounds[t.k + j]!).n = 2) ∧ (∀ j < n, st.msg + j < p.messages.size) ∧
      chs' = chs ++ ((widesFrom t.rounds t.k n).map wide).toArray ∧
      st' = { st with s := (laneFold (msgsFrom p st.msg n) (widesFrom t.rounds t.k n) (st.s, st.q)).1,
                      q := (laneFold (msgsFrom p st.msg n) (widesFrom t.rounds t.k n) (st.s, st.q)).2,
                      msg := st.msg + n }
  | 0, a, chs, chs', st, st', t, t', h => by
    simp only [List.range'_zero, List.forIn_nil] at h
    obtain ⟨rfl, rfl, rfl⟩ := lpure_ok h
    exact ⟨rfl, rfl, fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => absurd hj (Nat.not_lt_zero _),
      by simp [widesFrom], by
      simp [laneFold, msgsFrom, widesFrom]⟩
  | n + 1, a, chs, chs', st, st', t, t', h => by
    rw [List.range'_succ, List.forIn_cons] at h
    obtain ⟨step, st₁, t₁, h₁, h₂⟩ := lbind_ok h
    obtain ⟨hlt, hn, m, t₂, hm, hr₂, hk₂, h₁⟩ := challenge_bind h₁
    obtain ⟨e₁, e₂, e₃⟩ := lpure_ok h₁
    subst e₁ e₂ e₃
    obtain ⟨er, ek, hns, hmsg, hchs, hst⟩ := challenges_run p n (a + 1) _ chs' _ st' _ t' h₂
    have hmsz : st.msg < p.messages.size := by
      by_contra hc
      rw [Array.getElem?_eq_none_iff.mpr (by omega)] at hm
      cases hm
    refine ⟨er.trans hr₂, by rw [ek, hk₂]; omega, fun j hj => ?_, fun j hj => ?_, ?_, ?_⟩
    · rcases j with _ | j
      · exact hn
      · have := hns j (by omega)
        rwa [hr₂, hk₂, show t.k + 1 + j = t.k + (j + 1) by omega] at this
    · rcases j with _ | j
      · simpa using hmsz
      · have := hmsg j (by omega)
        simp only at this
        omega
    · rw [hchs, hr₂, hk₂]
      apply Array.toList_inj.mp
      simp only [widesFrom, List.range_succ_eq_map, List.map_cons, List.map_map, Array.toList_append,
        Array.toList_push, List.append_assoc, List.cons_append, List.nil_append,
        Function.comp_def, Nat.add_zero, Nat.succ_eq_add_one, show ∀ x, t.k + 1 + x = t.k + (x + 1) from fun x => by omega]
      rfl
    · rw [hst, hr₂, hk₂]
      simp only [msgsFrom, widesFrom, laneFold, List.range_succ_eq_map, List.map_cons, List.map_map,
        List.zip_cons_cons, zip_map_map, List.foldl_cons, Function.comp_def, Nat.add_zero, Nat.succ_eq_add_one,
        getElem!_of_some hm, said_unsaid]
      simp only [show ∀ x, st.msg + 1 + x = st.msg + (x + 1) from fun x => by omega,
        show ∀ x, t.k + 1 + x = t.k + (x + 1) from fun x => by omega]
      rfl

/-! ## The typed level -/

section level
variable (pack : Word → F128) (low : F128 → ℕ)

/-- A level below the last, its two samples written out. -/
theorem level_eq (l : ℕ) (lv : Level) (f : Fold ByteArray F128) (c : FoldCoins F128) (o : Queried ByteArray) (s : Carried F128 F128)
    (y₁ y₂ : F128) (m₁ m₂ : Said F128) (z₁ z₂ : List F128) (β₁ β₂ : F128)
    (hf : f.samples = [(y₁, m₁), (y₂, m₂)]) (hc : c.samples = [(z₁, β₁), (z₂, β₂)]) :
    level pack low l lv f c o s =
      (⟨join (join (join (lanes s.claim f.rounds c.rounds) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
          (Wide.lift (enforced pack c.rounds c.query.alpha o.rows)) f.batch c.query.batch,
        if l = 0 then s.levels else s.levels ++ [c.rounds], s.samples ++ [⟨z₁, β₁, some l⟩, ⟨z₂, β₂, some l⟩],
        s.cons ++ [⟨lv.cols, positions low lv c.query.queries, c.query.alpha, c.query.batch, l⟩]⟩,
        positions low lv c.query.queries) := by
  unfold level query
  rw [hf, hc]
  simp only [List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil, List.append_assoc,
    List.cons_append, List.nil_append]

/-- A level's claim tracks the deployed one: its lane rounds, two samples and its queries' batch. -/
theorem level_tracks {s : Wide F128 × Said F128} {sum : F256} {q : _root_.Flock.Poly} (h : Tracks s sum q)
    (ms : List (Said F128)) (rs : List (Wide F128)) (hl : ms.length = rs.length) (y₁ y₂ : F128) (m₁ m₂ : Said F128)
    (β₁ β₂ : F128) (e : Wide F128) (mq : Said F128) (βq : F128) :
    let a := laneFold ms rs (sum, q)
    let s₂ := a.1 + (F256.ofF y₁).smul β₁ + (F256.ofF y₂).smul β₂
    let q₂ := (a.2.addScaled (_root_.Flock.Poly.ofMsg (said m₁) (F256.ofF y₁)) β₁).addScaled
      (_root_.Flock.Poly.ofMsg (said m₂) (F256.ofF y₂)) β₂
    Tracks (join (join (join (lanes s ms rs) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
        (Wide.lift e) mq βq)
      (s₂ + (wide e).smul βq) (q₂.addScaled (_root_.Flock.Poly.ofMsg (said mq) (wide e)) βq) := by
  intro a s₂ q₂
  have t₁ := lanes_tracks ms rs s sum q hl h
  have t₄ := join_tracks (join_tracks (join_tracks t₁ ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
    (Wide.lift e) mq βq
  rwa [wide_lift] at t₄

end level

/-! ## The level loop -/

open FlockSoundness.Refine _root_.Flock in
/-- **The deployed level loop beside the typed fold**: iteration i of the deployed loop is the typed level i + 1 below
the last (`hmid`, which steps the typed fold `g`), and the last iteration ends in `Last` (`hlast`). -/
theorem loop_run {σ α : Type} (body : ℕ → σ → LM (ForInStep σ)) (R : ℕ)
    (Inv : ℕ → σ → LState → Transcript → α → Prop) (Last : σ → LState → Transcript → α → Prop) (g : α → ℕ → α)
    (hmid : ∀ i v st t b st' t' a, i + 1 < R → Inv i v st t a → body i v st t = .ok ((b, st'), t') →
      ∃ v', b = .yield v' ∧ Inv (i + 1) v' st' t' (g a (i + 1)))
    (hlast : ∀ i v st t b st' t' a, i + 1 = R → Inv i v st t a → body i v st t = .ok ((b, st'), t') →
      ∃ v', b = .yield v' ∧ Last v' st' t' a) :
    ∀ (fuel i : ℕ) (v : σ) (st st' : LState) (t t' : Transcript) (out : σ) (a : α), i + fuel = R → 0 < fuel →
      Inv i v st t a → forIn (List.range' i fuel) v body st t = .ok ((out, st'), t') →
      Last out st' t' ((List.range' (i + 1) (fuel - 1)).foldl g a)
  | 0, _, _, _, _, _, _, _, _, _, h0, _, _ => absurd h0 (lt_irrefl 0)
  | fuel + 1, i, v, st, st', t, t', out, a, hR, _, hinv, h => by
    rw [List.range'_succ, List.forIn_cons] at h
    obtain ⟨b, st₁, t₁, h₁, h₂⟩ := lbind_ok h
    rcases fuel with _ | fuel
    · obtain ⟨v', rfl, hl⟩ := hlast i v st t b st₁ t₁ a (by omega) hinv h₁
      simp only [List.range'_zero, List.forIn_nil] at h₂
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok h₂
      exact hl
    · obtain ⟨v', rfl, hi⟩ := hmid i v st t b st₁ t₁ a (by omega) hinv h₁
      have := loop_run body R Inv Last g hmid hlast (fuel + 1) (i + 1) v' st₁ st' t₁ t' out _ (by omega) (by omega) hi h₂
      rw [show fuel + 1 + 1 - 1 = fuel + 1 by omega, List.range'_succ, List.foldl_cons]
      rwa [show fuel + 1 - 1 = fuel by omega] at this

section forward
variable {ms : _root_.Flock.MerkleScheme} {word : F128 → Word}
  {leaf : List Word → List Bool → ByteArray} (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0)
  (pack : Word → F128) (hpw : ∀ x, pack (word x) = x)

/-! ## A level's queries -/

theorem getD_range_map {α : Type} (f : ℕ → α) {n l : ℕ} (hl : l < n) (d : α) :
    ((List.range n).map f).getD l d = f l := by
  rw [List.getD_eq_getElem _ _ (by simpa using hl), List.getElem_map, List.getElem_range]

/-- **The deployed proof's folds send their levels' lane messages**: level l's has `(levelAt m l).lanes`, level 0's
    among them. -/
theorem openingResponse_sends (m : ℕ) (p : LigeritoProof) :
    ((((List.range (levelsAt m - 1)).map (foldAt m p)).zipIdx.drop 1).all fun x =>
        Fold.Sends (schedule m) x.1 x.2) = true ∧
      ((((List.range (levelsAt m - 1)).map (foldAt m p)).zipIdx.take 1).all fun x =>
        Fold.Sends (schedule m) x.1 x.2) = true := by
  have h : ∀ l (hl : l < ((List.range (levelsAt m - 1)).map (foldAt m p)).length),
      Fold.Sends (schedule m) ((List.range (levelsAt m - 1)).map (foldAt m p))[l] l = true := fun l hl => by
    simp only [List.length_map, List.length_range] at hl
    rw [Fold.Sends, schedule, getD_range_map _ (by omega)]
    simp [foldAt]
  exact ⟨zipIdx_all_drop_of _ _ 1 fun l hl _ => h l hl, zipIdx_all_take_of _ _ 1 fun l hl _ => h l hl⟩

open FlockSoundness.Refine in
include hh salted in
/-- **A level's deployed queries are the typed ones**: a passed Merkle check at a level matching the typed one, on the
level's cap, opened rows and query coins, verifies the typed paths and gives the digests' widths; its positions are
the typed ones, and its rows have the level's lanes. -/
theorem merkle_level (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k l : ℕ)
    (hl : l < levelsAt m) (dl : _root_.Flock.Level) (hseam : LevelSeam dl) (hq : dl.q = (levelAt m l).queries)
    (hla : dl.lanes = (levelAt m l).lanes) (hd : dl.d = (levelAt m l).d) (hc : dl.cap = (levelAt m l).cap)
    (hs : dl.strata.toList = (levelAt m l).strata) (cap' : Array ByteArray) (hcap : cap' = capOf cap p l)
    (rows : Array (Array F128)) (sibs salts : Array ByteArray) (ho : openedAt m p l = (rows, sibs, salts))
    (coins : Array F128) (hco : coins = coinsAt rs (startAt m k l + (levelAt m l).lanes +
      if l + 1 < levelsAt m then 4 else 0)) (hn : coins.size = dl.q)
    (hmc : _root_.Flock.merkleCheck ms cap' dl.cap dl.d (_root_.Flock.positions dl coins) rows sibs salts
      (2 ^ dl.lanes) = .ok ()) :
    Widths m cap p l ∧ PathsAt m ms.node leaf (8 * ms.saltBytes) word cap p rs k l ∧
      (_root_.Flock.positions dl coins).toList = posOf m rs k l ∧ rows.size = dl.q ∧
      ∀ j < dl.q, rows[j]!.size = 2 ^ dl.lanes := by
  have hpos := positions_deployed (levelAt m l) dl (by rw [hs]) hd.symm coins.toList (by
    simp only [Array.length_toList]; omega)
  simp only [Array.toArray_toList] at hpos
  have hsz := positions_size dl hseam coins
  have hpos' : (_root_.Flock.positions dl coins).toList = posOf m rs k l := by subst hco; exact hpos.symm
  obtain ⟨hrw, hrl⟩ := merkleCheck_rows hmc
  rw [hc, hd, hla] at hmc
  have e : _root_.Flock.positions dl coins = (posOf m rs k l).toArray := by rw [← hpos']
  rw [e] at hmc
  obtain ⟨⟨w₁, w₂, w₃⟩, hp⟩ := (merkleCheck_iff hh salted (levelAt m l) cap' _ rows sibs salts).mp hmc
  have hpl : (posOf m rs k l).length = (levelAt m l).queries := by
    rw [← hpos', Array.length_toList, hsz, hq]
  refine ⟨⟨hcap ▸ w₁, by rw [ho]; exact w₂, by rw [ho]; simp only at w₃ ⊢; rw [w₃, List.size_toArray, hpl]⟩, ?_,
    hpos', by rw [hrw, hsz], fun j hj => by rw [hrl j (by omega), hla]⟩
  unfold PathsAt openingsOf
  rw [getD_range_map _ hl, ho, ← hcap]
  simp only [List.size_toArray, hpl] at hp
  exact hp

include hpw in
/-- **A level's queries' sum is the deployed one**, on the level's rows and lane coins. -/
theorem enforced_level (fold : List (Wide F128)) (alpha : List F128) (rows : Array (Array F128)) (q : ℕ)
    (hq : rows.size = q) (hrows : ∀ j < q, rows[j]!.size = 2 ^ fold.length) (halpha : q ≤ 2 ^ alpha.length) :
    FlockSoundness.Refine.consE rows q alpha.toArray (fold.toArray.map wide) =
      wide (Wide.lift (A := F128) (enforced pack fold alpha (rows.toList.map (·.toList.map word)))) := by
  rw [wide_lift, enforced_deployed pack word hpw fold alpha rows q hq hrows halpha]

/-! ## The forward direction -/

/-- What the loop carries before its iteration i, the typed fold having done levels 0, …, i: `Sim` at level i + 1,
the caps and positions the typed fold has listed, and the levels whose paths have verified. -/
def LoopInv (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (saltBits : ℕ)
    (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k i : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : _root_.Flock.LState) (t : _root_.Flock.Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) : Prop :=
  Sim m p rs k (i + 1) v st t a.1 ∧ a.2.1 = (List.range (i + 2)).map (fun l => (capOf cap p l).toList) ∧
    a.2.2 = (List.range (i + 1)).map (posOf m rs k) ∧
    (∀ l < i + 1, Widths m cap p l ∧ PathsAt m node leaf saltBits word cap p rs k l) ∧
    ∀ cs ∈ st.conss.toList, cs.pos.size ≤ 2 ^ cs.alpha.size


/-- `LoopInv` with level 0's positions `pos0` and its paths' facts `zero` as given: the masked opening's level 0 is
not the plain one, its levels above are. -/
def LoopFrom (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray)
    (saltBits : ℕ) (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k i : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : _root_.Flock.LState) (t : _root_.Flock.Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) (pos0 : List ℕ) (zero : Prop) : Prop :=
  Sim m p rs k (i + 1) v st t a.1 ∧ a.2.1 = (List.range (i + 2)).map (fun l => (capOf cap p l).toList) ∧
    a.2.2 = pos0 :: (List.range' 1 i).map (posOf m rs k) ∧ zero ∧
    (∀ l < i + 1, 1 ≤ l → Widths m cap p l ∧ PathsAt m node leaf saltBits word cap p rs k l) ∧
    ∀ cs ∈ st.conss.toList, cs.pos.size ≤ 2 ^ cs.alpha.size

theorem range_map_cons {α : Type} (f : ℕ → α) (n : ℕ) :
    (List.range (n + 1)).map f = f 0 :: (List.range' 1 n).map f := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map, List.range'_eq_map_range, List.map_map]
  congr 2
  funext j
  simp [Nat.add_comm]

theorem forall_lt_succ {P : ℕ → Prop} (n : ℕ) : (∀ l < n + 1, P l) ↔ P 0 ∧ ∀ l < n + 1, 1 ≤ l → P l :=
  ⟨fun h => ⟨h 0 (by omega), fun l hl _ => h l hl⟩, fun h l hl => by
    rcases Nat.eq_zero_or_pos l with rfl | hp
    · exact h.1
    · exact h.2 l hl hp⟩

/-- Flock's loop invariant is `LoopFrom` at its own level 0. -/
theorem loopInv_iff (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray)
    (saltBits : ℕ) (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k i : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : _root_.Flock.LState) (t : _root_.Flock.Transcript)
    (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)) :
    LoopInv m node leaf saltBits word cap p rs k i v st t a ↔
      LoopFrom m node leaf saltBits word cap p rs k i v st t a (posOf m rs k 0)
        (Widths m cap p 0 ∧ PathsAt m node leaf saltBits word cap p rs k 0) := by
  unfold LoopInv LoopFrom
  rw [range_map_cons (posOf m rs k), forall_lt_succ]
  tauto

end forward

end Constructions.FlockTyped.Deployed
