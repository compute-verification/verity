module

public import Proofs.Constructions.FlockTyped.DeployedHiddenLanes
public import Proofs.Constructions.FlockTyped.DeployedHiddenLevel
public import Proofs.Constructions.FlockTyped.DeployedSteps
public import Proofs.Constructions.FlockTyped.OpeningHiddenLaw

/-! Masked Flock's level 0 as the typed check reads the deployed proof: its start (`hiddenStartT`), its level 0
(`hiddenLevel0T`, unfolded by `hiddenLevel0T_eq`), its paths (`Paths0`), its claim beside the deployed one
(`hidden_tracks`), and the deployed final check's facts with the record it returns (`finalProgZ_left`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

/-- **Level 0's claim tracks the deployed one**: from the blinded claim with the pair's and the padding's sum `more`
batched at the queries' coin, the typed level 0's two samples and queries' batch is the deployed claim, which starts
from the blinded word's claim alone and adds `more` to the queries' sum. -/
theorem hidden_tracks (blinded more e : Wide F128) (after m₁ m₂ mq : Said F128) (y₁ y₂ β₁ β₂ βq : F128) :
    Tracks (join (join (join (blinded + more * βq, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
        (Wide.lift (A := F128) e) mq βq)
      (wide blinded + (F256.ofF y₁).smul β₁ + (F256.ofF y₂).smul β₂ + (wide e + wide more).smul βq)
      ((((Poly.ofMsg (said after) (wide blinded)).addScaled (Poly.ofMsg (said m₁) (F256.ofF y₁)) β₁).addScaled
        (Poly.ofMsg (said m₂) (F256.ofF y₂)) β₂).addScaled (Poly.ofMsg (said mq) (wide e + wide more)) βq) := by
  have t := join_tracks (join_tracks (join_tracks (s := (blinded, after)) ⟨rfl, rfl⟩ ⟨y₁, Sent.zero F128⟩ m₁ β₁)
    ⟨y₂, Sent.zero F128⟩ m₂ β₂) (Wide.lift (A := F128) e + more) mq βq
  rw [wide_add, wide_lift] at t
  have e₁ : join (join (join (blinded + more * βq, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁) ⟨y₂, Sent.zero F128⟩ m₂ β₂)
      (Wide.lift (A := F128) e) mq βq = join (join (join (blinded, after) ⟨y₁, Sent.zero F128⟩ m₁ β₁)
        ⟨y₂, Sent.zero F128⟩ m₂ β₂) (Wide.lift (A := F128) e + more) mq βq := by
    simp only [join, Prod.mk.injEq, and_true]
    ext <;> simp only [Constructions.FlockTyped.wide_add, Constructions.FlockTyped.wide_smul] <;> ring
  rw [e₁]
  exact t

/-- The masked check's start, read from the deployed proof and the record's rounds from round k: the blinded claim
with the pair's and the padding's sum batched at level 0's queries' coin, and level 0's out-of-domain sample. -/
def hiddenStartT (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (rs : Array Round)
    (k rep : ℕ) : Carried F128 F128 :=
  let more := blindSum omega packing.pack _root_.Flock.Zk.PAD_C (hiddenLevel0 m) rep (hiddenCoins m rs k).pair
    (z.ybar.toList.map unwide) (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m)
      (coinsAt rs (k + 8 + firstLanes m)).toList) (coinsAt rs (k + 9 + firstLanes m)).toList
    (p.initialProof.rows.toList.map (·.toList.map word))
  ⟨(unwide z.tPrime + more * oneAt rs (k + 10 + firstLanes m), unsaid p.messages[firstLanes m]!), [],
    [⟨(coinsAt rs k).toList, oneAt rs (k + 1), none⟩], []⟩

/-- The masked check's level 0 on the deployed proof: its lane rounds spent, on the rows cut to its lanes. -/
def hiddenLevel0T (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs)
    (rs : Array Round) (k rep : ℕ) : Carried F128 F128 × List ℕ :=
  level packing.pack (fun c : F128 => c.lo.toNat) 0 (hiddenLevel0 m) { foldAt m p 0 with rounds := [] }
    { foldCoinsAt rs (firstLanes m) (k + 4) with rounds := widesFrom rs (k + 2) (firstLanes m) }
    { (hiddenOpenings m word p).headD ⟨[], [], []⟩ with
      rows := (p.initialProof.rows.toList.map (·.toList.map word)).map (·.take (2 ^ firstLanes m)) }
    (hiddenStartT m word p z rs k rep)

/-- Level 0's paths as the masked check reads them, on rows of `extraLanes` words more, with the digests' widths. -/
def Paths0 (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray)
    (saltBits : ℕ) (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (pos : List ℕ) : Prop :=
  ((∀ e ∈ cap, e.size = 64) ∧ (∀ s ∈ p.initialProof.siblings, s.size = 64) ∧
    p.initialProof.siblings.size = hiddenQueries m * ((hiddenLevel0 m).d - (hiddenLevel0 m).cap)) ∧
  pathsAt node leaf saltBits (2 ^ (hiddenLevel0 m).lanes + extraLanes) (hiddenLevel0 m) cap.toList pos
    ((hiddenOpenings m word p).headD ⟨[], [], []⟩) = true

open FlockSoundness.Discharge.ZkExec (finalProgZ) in
/-- The deployed masked final check (`finalProgZ`) passed: `finalProg_left`'s facts, and the record it returns. -/
theorem finalProgZ_left {p : LigeritoProof} {basisAt : Array F256 → ℕ → Array F256} {n : ℕ} {T : F128}
    {initCh : Array F256} {rho : F256 × F256} {levels : Array (Array F256)} {ext : ℕ} {st st' : LState}
    {tr tr' : Transcript} {rec : _root_.Flock.Zk.L0Rec}
    (h : finalProgZ p basisAt n T initCh rho levels ext st tr = .ok ((rec, st'), tr')) :
    (origE initCh levels).size + ext = n ∧ (basisAt (origE initCh levels) ext).size = 2 ^ ext ∧
      lhsE p.finalProof.yr ext (resE basisAt n initCh levels ext st) = st.s ∧ st.ood = p.oodValues.size ∧
      st.qn = p.queryNonces.size ∧ st.cn = p.consistencyNonces.size ∧ st.cbn = p.claimNonces.size ∧
      rec = { target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := initCh, rho } := by
  obtain ⟨-, -, h1, h2, -, -, h3⟩ := FlockSoundness.Discharge.ZkExec.finalProgZ_facts h
  refine ⟨h1, h2, h3, ?_⟩
  have hrec := FlockSoundness.Discharge.ZkExec.finalProgZ_rec h
  unfold finalProgZ at h
  have h1 := lget_bind h
  clear h
  dsimp only at h1
  change ((if ((origE initCh levels).size + ext != n) = true then _ else _ : _root_.Flock.LM _) st tr) = _ at h1
  by_cases c1 : ((origE initCh levels).size + ext != n) = true
  · rw [ite_eq_left c1] at h1; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h1; cases h0
  rw [ite_eq_right c1] at h1
  change ((if ((basisAt (origE initCh levels) ext).size != 2 ^ ext) = true then _ else _ : _root_.Flock.LM _) st tr) = _
    at h1
  by_cases c2 : ((basisAt (origE initCh levels) ext).size != 2 ^ ext) = true
  · rw [ite_eq_left c2] at h1; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h1; cases h0
  rw [ite_eq_right c2] at h1
  obtain ⟨res₁, st₁, tr₁, hl₁, h2⟩ := lbind_ok h1
  clear h1
  rw [← Array.forIn_toList] at hl₁
  obtain ⟨-, rfl, rfl, -⟩ := forIn_yield_fold _
    (fun res o => oodStep ext (oodFixed levels (origE initCh levels) o) o res)
    (fun o => o.z.size = (oodFixed levels (origE initCh levels) o).1.size + ext) (by
      intro o s st tr b st' tr' hb
      change ((if (o.z.size != (oodFixed levels (origE initCh levels) o).1.size + ext) = true then _ else _ :
        _root_.Flock.LM (ForInStep (Array F256))) st tr) = _ at hb
      by_cases cz : (o.z.size != (oodFixed levels (origE initCh levels) o).1.size + ext) = true
      · rw [ite_eq_left cz] at hb; obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
      rw [ite_eq_right cz] at hb
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb
      simp only [bne_iff_ne, ne_eq, not_not] at cz
      exact ⟨rfl, rfl, rfl, cz⟩) _ _ _ _ _ _ _ hl₁
  obtain ⟨res₂, st₂, tr₂, hl₂, h3⟩ := lbind_ok h2
  clear h2
  rw [← Array.forIn_toList] at hl₂
  obtain ⟨-, rfl, rfl, -⟩ := forIn_yield_fold _ (consStep (_root_.Flock.svTable (n + 1)) ext levels)
    (fun cs => (consFixed levels cs.start).size + ext = cs.cols) (by
      intro cs s st tr b st' tr' hb
      change ((if ((consFixed levels cs.start).size + ext != cs.cols) = true then _ else _ :
        _root_.Flock.LM (ForInStep (Array F256))) st tr) = _ at hb
      by_cases cz : ((consFixed levels cs.start).size + ext != cs.cols) = true
      · rw [ite_eq_left cz] at hb; obtain ⟨_, _, _, h0, _⟩ := lbind_ok hb; cases h0
      rw [ite_eq_right cz] at hb
      obtain ⟨add, st₃, tr₃, hadd, hb'⟩ := lbind_ok hb
      clear hb
      rw [lforIn_range_eq, List.forIn_pure_yield_eq_foldl] at hadd
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hadd
      obtain ⟨rfl, rfl, rfl⟩ := lpure_ok hb'
      simp only [bne_iff_ne, ne_eq, not_not] at cz
      exact ⟨rfl, rfl, rfl, cz⟩) _ _ _ _ _ _ _ hl₂
  change ((if (lhsE p.finalProof.yr ext res₂ != st₂.s) = true then _ else _ : _root_.Flock.LM _) st₂ tr₂) = _ at h3
  by_cases c3 : (lhsE p.finalProof.yr ext res₂ != st₂.s) = true
  · rw [ite_eq_left c3] at h3; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h3; cases h0
  rw [ite_eq_right c3] at h3
  by_cases c4 : (st₂.ood != p.oodValues.size || st₂.qn != p.queryNonces.size ||
      st₂.cn != p.consistencyNonces.size || st₂.cbn != p.claimNonces.size) = true
  · rw [ite_eq_left c4] at h3; obtain ⟨_, _, _, h0, _⟩ := lbind_ok h3; cases h0
  simp only [bne_iff_ne, ne_eq, not_not, Bool.or_eq_true, not_or] at c4
  exact ⟨c4.1.1.1, c4.1.1.2, c4.1.2, c4.2, hrec⟩

/-- The typed masked level 0, unfolded: the start's claim joined with its two samples and its queries' batch. -/
theorem hiddenLevel0T_eq (m : ℕ) (word : F128 → Word) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs)
    (rs : Array Round) (k rep : ℕ) :
    let lv := hiddenLevel0 m
    let pos := positions (fun c : F128 => c.lo.toNat) lv (coinsAt rs (k + 8 + firstLanes m)).toList
    let s := hiddenStartT m word p z rs k rep
    hiddenLevel0T m word p z rs k rep =
      (⟨join (join (join s.claim ⟨p.oodValues[1]!, Sent.zero F128⟩ (unsaid p.messages[firstLanes m + 1]!)
          (oneAt rs (k + 5 + firstLanes m))) ⟨p.oodValues[2]!, Sent.zero F128⟩ (unsaid p.messages[firstLanes m + 2]!)
          (oneAt rs (k + 7 + firstLanes m)))
        (Wide.lift (enforced packing.pack (widesFrom rs (k + 2) (firstLanes m))
          (coinsAt rs (k + 9 + firstLanes m)).toList
          ((p.initialProof.rows.toList.map (·.toList.map word)).map (·.take (2 ^ firstLanes m)))))
        (unsaid p.messages[firstLanes m + 3]!) (oneAt rs (k + 10 + firstLanes m)),
        [], s.samples ++ [⟨(coinsAt rs (k + 4 + firstLanes m)).toList, oneAt rs (k + 5 + firstLanes m), some 0⟩,
          ⟨(coinsAt rs (k + 6 + firstLanes m)).toList, oneAt rs (k + 7 + firstLanes m), some 0⟩],
        [⟨lv.cols, pos, (coinsAt rs (k + 9 + firstLanes m)).toList, oneAt rs (k + 10 + firstLanes m), 0⟩]⟩, pos) := by
  intro lv pos s
  unfold hiddenLevel0T
  rw [level_eq packing.pack _ 0 _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl]
  simp only [lanes, ↓reduceIte, foldAt, foldCoinsAt, queryCoinsAt, msgAt, lanes_at, hiddenStartT, s, pos, lv]
  rw [show k + 4 + firstLanes m + 1 = k + 5 + firstLanes m by omega,
    show k + 4 + firstLanes m + 3 = k + 7 + firstLanes m by omega,
    show k + 4 + firstLanes m + 2 = k + 6 + firstLanes m by omega,
    show k + 4 + firstLanes m + 4 = k + 8 + firstLanes m by omega,
    show k + 8 + firstLanes m + 1 = k + 9 + firstLanes m by omega,
    show k + 8 + firstLanes m + 2 = k + 10 + firstLanes m by omega,
    show 1 + firstLanes m = firstLanes m + 1 by omega]
  rfl

end Constructions.FlockTyped.Deployed
