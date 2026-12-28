import Proofs.Flock.Argument.Prover.Rep
import Proofs.Flock.Claims.Complete.ZkTables.Pass
import Proofs.Flock.Claims.Complete.Json.Session

/-!
# The deployed masked session is the analysis's

`sessionFw`: the deployed server's session from its own parts, in the order it runs them: each table's `--zk` schedule,
its level-0 commitment (`ZkServer.Finish.commit0`), the link, then each rep's pads commitment
(`ZkServer.Finish.innerCommitP`), the rep (`repFwAt` at `commitFw`) and its proof file (`ZkServer.Finish.encZk`).

`sessionFw_same`: with one table, on one tape and at one list of coins, it and `FlockComplete.sessionPZk` send the same
bodies, and return the same record and proof files or both stop. It takes an honest host at every rep, a rank stop that
is the session's rank check, and outer coins that are not `1`.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript With FlockComplete FlockComplete.Replay FlockDeploy

/-- **Two runs that send the same bodies and end alike, up to `R`**: they return values `R` relates, or both stop. -/
def SameR {α β : Type} (R : α → β → Prop) (x : Except String α × Array Hash.Msg) (y : Except String β × Array Hash.Msg) :
    Prop :=
  x.2 = y.2 ∧ ((∃ a b, x.1 = .ok a ∧ y.1 = .ok b ∧ R a b) ∨ ∃ e e', x.1 = .error e ∧ y.1 = .error e')

theorem SameR.bind {α γ β : Type} {R : α → γ → Prop} {x : PS α} {y : PS γ} {f : α → PS β} {g : γ → PS β}
    {l : Array Hash.Msg} (hxy : SameR R (x.go l) (y.go l))
    (hfg : ∀ a b l', x.go l = (.ok a, l') → y.go l = (.ok b, l') → R a b → Same ((f a).go l') ((g b).go l')) :
    Same ((x >>= f).go l) ((y >>= g).go l) := by
  rw [go_bind, go_bind]
  rcases hx : x.go l with ⟨rx, lx⟩
  rcases hy : y.go l with ⟨ry, ly⟩
  rw [hx, hy] at hxy
  obtain ⟨h1, h2⟩ := hxy
  dsimp only at h1 h2
  subst h1
  rcases h2 with ⟨a, b, rfl, rfl, hR⟩ | ⟨e, e', rfl, rfl⟩
  · exact hfg a b lx hx hy hR
  · exact ⟨rfl, .inr ⟨e, e', rfl, rfl⟩⟩

/-! ## The deployed session -/

/-- The masked prover's pads as the deployed rep takes them. -/
def padsFw (tape : TapeZk) (i r : ℕ) (lay : Zk.PadLayout) : ZkServer.Finish.PadsZk :=
  let p := padsOf tape i r lay
  ⟨p.h, p.mu, p.padH, p.padMu, p.tauSalt⟩

theorem padsFw_toC (tape : TapeZk) (i r : ℕ) (lay : Zk.PadLayout) : (padsFw tape i r lay).toC = padsOf tape i r lay := rfl

/-- Table `i`'s level 0 on the packed table `g`, its hiding from the tape. -/
def linkIn (tape : TapeZk) (st : Setup) (g : Array F128) (i : ℕ) : ZkServer.Link.In :=
  ⟨st.wideLeaf, st.m, g, tape.extra i, tape.lanePad i, tape.salt i 0 0⟩

/-- **The deployed masked session** on the packed tables `gs`, answered by `resp`. `host i r L` is what the host passes
for table `i`'s rep `r`, whose first round is round `L`; `stop i prior` is the frame's rank stop for table `i` after the
claim points `prior` of its earlier reps. -/
def sessionFw (host : ℕ → ℕ → ℕ → Array F128) (stop : ℕ → Array (List F128) → Array Round → Bool)
    (resp : ℕ → Hash.Msg) (spec : SessionSpec) (tabs : Array Setup) (gs : Array (Array F128)) (tape : TapeZk) :
    PS (String × Array ByteArray) := do
  let schs ← tabs.mapM fun st => (monadLift (Zk.schedule st.wideLeaf st.m) : PS (Schedule × Nat))
  let cms := (Array.range tabs.size).map fun i =>
    ZkServer.Finish.commit0 (schs[i]!.1.levels.getD 0 default) schs[i]!.2 (linkIn tape tabs[i]! gs[i]! i)
  let rootB := cms.map fun c => ZkServer.Finish.flat c.cap
  let c1 ← (asksFw resp).link rootB (tabs.map fun _ => ByteArray.empty)
  let points := (Array.range spec.points).map fun p => (Array.range spec.mPts).map fun j => c1 (p * spec.mPts + j)
  let mut streams : Array (Array Round) := #[]
  let mut proofs : Array ByteArray := #[]
  for (i, r, _) in spec.repStreams do
    let st := tabs[i]!
    let sch := schs[i]!.1
    let extras ← (monadLift (st.extra points) : PS _)
    let pads := padsFw tape i r (Zk.PadLayout.new st.m st.kLog sch.k0)
    let ic ← ZkServer.Finish.innerCommitP (Hashes.ofSha512 Sha512.hash) pads (tape.innerSalt i r)
    let dom := (spec.domain spec.tables[i]! r).toUTF8
    let l ← get
    let (p, t) ← (repFwAt (stop i (priorOf st streams r)) (asksFw resp) (Hashes.ofSha512 Sha512.hash)
      (fun lv g s => pure (ZkServer.Finish.commitFw lv g s)) st sch schs[i]!.2 r dom gs[i]! cms[i]! extras pads ic
      (host i r l.size) (tape.extra i) (tape.lanePad i) (tape.salt i r)).run (Transcript.init #[] dom)
    streams := streams.push t.rounds
    proofs := proofs.push (ZkServer.Finish.encZk (ZkServer.Finish.shapeZk st sch extras.size) p)
  let record ← recordJson (Hashes.ofSha512 Sha512.hash) spec rootB points streams proofs
  return (record, proofs)

/-- The deployed proof file's bytes are the analysis's. -/
theorem encZk_eq (st : Setup) (sch : Flock.Schedule) (n : ℕ) (p : Zk.ZkProof) :
    ZkServer.Finish.encZk (ZkServer.Finish.shapeZk st sch n) p =
      FlockSoundness.Discharge.ZkView.encZk (shapeZk st sch n) p := rfl

/-- The deployed pads commitment is the analysis's. -/
theorem innerCommitP_sameR (p : ZkServer.Finish.PadsZk) (salt : ℕ → ByteArray) (l : Array Hash.Msg) :
    SameR (fun a b => a.toC = b)
      ((ZkServer.Finish.innerCommitP (Hashes.ofSha512 Sha512.hash) p salt : PS _).go l)
      ((innerCommitP (Hashes.ofSha512 Sha512.hash) p.toC salt : PS _).go l) := by
  rw [← ZkServer.Finish.innerCommitP_eq, map_eq_pure_bind, go_bind]
  rcases (ZkServer.Finish.innerCommitP (Hashes.ofSha512 Sha512.hash) p salt : PS _).go l with ⟨_ | a, l'⟩
  · exact ⟨rfl, .inr ⟨_, _, rfl, rfl⟩⟩
  · exact ⟨rfl, .inl ⟨a, a.toC, rfl, rfl, rfl⟩⟩

/-- **A returned rep ends where the next one starts.** -/
theorem repPZk_ends {resp : ℕ → Hash.Msg} {st : Flock.Stmt} {v : Flock.Schedule × ℕ}
    (hv : Zk.schedule st.wideLeaf st.m = .ok v) (hk6 : 6 ≤ st.c.kLog) {spec : SessionSpec}
    {pts : Array (Array F128)} (hp : pts.size = spec.points) {e : Array Claim} (he : st.extraClaims pts = .ok e)
    {rep : ℕ} {dom : ByteArray} {tr : Trace} {tb : Array F128} {cm0 : Commit} {pads : PadsZk} {ic : InnerCommit}
    {extra lanePad : ℕ → ℕ → F128} {salt : ℕ → ℕ → ByteArray} {nonce : ℕ → ℕ → UInt64} {prior : Array (List F128)}
    {words : List ℕ} {t t' : Transcript} {l l' : Array Hash.Msg} {P : Zk.ZkProof}
    (h : ((repPZk (asksS resp) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit st) v.1 v.2 rep dom tr tb cm0 e pads ic
      extra lanePad salt nonce prior words).run t).go l = (.ok (P, t'), l')) :
    l'.size = l.size + repRounds true spec st := by
  obtain ⟨h25, -, hsm, hk0, -, hdim, hlv, -, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ st.m v.1 v.2 hv
  obtain ⟨hn7, h2, -, -, -, -, -⟩ := hdim
  obtain ⟨hl, -⟩ := repPZk_exact (sch := v.1) (hm := show 14 ≤ st.m by omega) (hn := by rw [hn7, hsm]; omega)
    (hk0 := hk0) (hL := h2) (hq := fun i hi => (hlv i hi).q_ne_zero) (h := h)
  have hx : e.size = spec.points * st.regions.size := by
    rw [JsonRT.extraClaims_size he, hp, Nat.mul_comm]
  rw [← ZkTables.repRoundsT_eq hv hx, hl]
  have e6 : (Setup.ofCircuit st).fold.kLog = st.c.kLog := rfl
  have e7 : (Setup.ofCircuit st).m = st.m := rfl
  unfold ZkTables.repRoundsT piopZk
  rw [e6, e7]
  omega

/-- **The deployed masked session is the analysis's**, for one table. -/
theorem sessionFw_same {host : ℕ → ℕ → ℕ → Array F128} {stop : ℕ → Array (List F128) → Array Round → Bool}
    (resp : ℕ → Hash.Msg) {spec : SessionSpec} {tb : String} (ht : spec.tables = #[tb]) {st : Flock.Stmt} {tr : Trace}
    (hT : ZkTables.TableM st tr) (hpt : spec.mPts = st.mPts) (words : Array (List ℕ)) (tape : TapeZk)
    (hc1 : ∀ q < 2, ∀ k < st.m - 13, coinOf (resp (repStartZk spec #[st] q + 1)) k ≠ 1)
    (hs : ∀ prior R, stop 0 prior R = !MaskRank.maskRankOk (prior ++ MaskRank.roundPoints st.m st.c.kLog R) words[0]!)
    (hh : ∀ v, Zk.schedule st.wideLeaf st.m = .ok v → ∀ r L, HostHonest (fun k => coinOf (resp k)) (Setup.ofCircuit st)
      (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0) tr L (host 0 r L)) :
    Same ((sessionFw host stop resp spec #[Setup.ofCircuit st] #[packed tr (Setup.ofCircuit st).m] tape).go #[])
      ((sessionPZk (asksS resp) (Hashes.ofSha512 Sha512.hash) spec #[Setup.ofCircuit st] words #[tr] tape).go #[]) := by
  have hk6 : 6 ≤ st.c.kLog := by
    obtain ⟨w, hwf, -⟩ := hT.model
    exact hwf.hk6
  have hmerk : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  unfold sessionFw sessionPZk
  refine Same.bind (.refl _) fun schs l e₀ _ => ?_
  obtain ⟨v, hv, rfl, rfl⟩ : ∃ v, Zk.schedule st.wideLeaf st.m = .ok v ∧ schs = #[v] ∧ l = #[] := by
    have hm : (Array.mapM (fun st => (monadLift (Zk.schedule st.wideLeaf st.m) : PS (Schedule × Nat)))
        #[Setup.ofCircuit st]) = (fun v => #[v]) <$> (monadLift (Zk.schedule st.wideLeaf st.m) : PS _) := by
      simp [Setup.ofCircuit]
      rfl
    rw [hm, map_eq_pure_bind] at e₀
    obtain ⟨v, l₁, e1, e2⟩ := JsonRT.go_bind_ok e₀
    rw [JsonRT.monadLift_go] at e1
    simp only [Prod.mk.injEq] at e1
    simp only [JsonRT.go_pure, Prod.mk.injEq, Except.ok.injEq] at e2
    exact ⟨v, e1.1, e2.1.symm, by rw [← e2.2, ← e1.2]⟩
  dsimp only
  set cm := ZkServer.Finish.commit0 (v.1.levels.getD 0 default) v.2
    (linkIn tape (Setup.ofCircuit st) (packed tr (Setup.ofCircuit st).m) 0) with hcm
  have hcms : (Array.range (#[Setup.ofCircuit st] : Array Setup).size).mapM (fun i =>
      (commitPZk (Hashes.ofSha512 Sha512.hash) (#[Setup.ofCircuit st] : Array Setup)[i]!.merkle
        ((#[v] : Array (Schedule × ℕ))[i]!.1.levels.getD 0 default) (#[v] : Array (Schedule × ℕ))[i]!.2
        ((Array.range (#[Setup.ofCircuit st] : Array Setup).size).map fun i =>
          packed (#[tr] : Array Trace)[i]! (#[Setup.ofCircuit st] : Array Setup)[i]!.m)[i]!
        (tape.extra i) (tape.lanePad i) (tape.salt i 0 0) : PS Commit)) = pure #[cm.toC] := by
    have h1 : Array.range (#[Setup.ofCircuit st] : Array Setup).size = #[0] := rfl
    rw [h1]
    simp only [List.mapM_toArray, List.mapM_cons, List.mapM_nil, List.map_toArray, List.map_cons, List.map_nil,
      List.getElem!_toArray, List.getElem!_cons_zero, hmerk]
    have := ZkServer.Finish.commitPZk_eq (M := PS) (v.1.levels.getD 0 default) v.2
      (linkIn tape (Setup.ofCircuit st) (packed tr (Setup.ofCircuit st).m) 0)
    simp only [linkIn] at this
    rw [this]
    simp [hcm, linkIn]
  rw [hcms, pure_bind]
  have hcmF : (Array.range (#[Setup.ofCircuit st] : Array Setup).size).map (fun i =>
      ZkServer.Finish.commit0 ((#[v] : Array (Schedule × ℕ))[i]!.1.levels.getD 0 default)
        (#[v] : Array (Schedule × ℕ))[i]!.2 (linkIn tape (#[Setup.ofCircuit st] : Array Setup)[i]!
          (#[packed tr (Setup.ofCircuit st).m] : Array (Array F128))[i]! i)) = #[cm] := by
    rw [show Array.range (#[Setup.ofCircuit st] : Array Setup).size = #[0] from rfl]
    simp [hcm]
  have hroot : (#[cm] : Array ZkServer.Finish.Commit).map (fun c => ZkServer.Finish.flat c.cap) =
      (#[cm.toC] : Array Commit).map fun c => flat c.cap := by
    simp [ZkServer.Finish.flat_eq, ZkServer.Finish.Commit.toC_cap]
  rw [hcmF, hroot]
  refine Same.bind (.of_eq rfl) fun c1 l₀ e₁ _ => ?_
  have hl₀ : l₀.size = 1 := by
    have e : ∀ a b, ((asksFw resp).link a b).go #[] =
      (.ok (coinOf (resp 0)), #[].push (linkBody a.toList b.toList)) := fun _ _ => rfl
    rw [e] at e₁
    rw [← (Prod.mk.inj e₁).2]
    rfl
  set pts := (Array.range spec.points).map fun p => (Array.range spec.mPts).map fun j => c1 (p * spec.mPts + j)
    with hpts
  have hptsz : pts.size = spec.points := by simp [hpts]
  have hptm : ∀ a ∈ pts, a.size = st.mPts := by
    intro a ha
    obtain ⟨p, -, rfl⟩ := Array.mem_map.1 ha
    simp [hpt]
  -- one pass of the loop
  have body : ∀ q < 2, ∀ (s : Array (Array Round) × Array ByteArray) (l : Array Hash.Msg),
      l.size = repStartZk spec #[st] q →
      Same ((do
        let extras ← (monadLift ((Setup.ofCircuit st).extra pts) : PS _)
        let ic ← ZkServer.Finish.innerCommitP (Hashes.ofSha512 Sha512.hash)
          (padsFw tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
          (tape.innerSalt 0 q)
        let l ← get
        let (p, t) ← (repFwAt (stop 0 (priorOf (Setup.ofCircuit st) s.1 q)) (asksFw resp) (Hashes.ofSha512 Sha512.hash)
          (fun lv g s => pure (ZkServer.Finish.commitFw lv g s)) (Setup.ofCircuit st) v.1 v.2 q
          (spec.domain spec.tables[0]! q).toUTF8 (packed tr (Setup.ofCircuit st).m) cm extras
          (padsFw tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic
          (host 0 q l.size) (tape.extra 0) (tape.lanePad 0) (tape.salt 0 q)).run
            (Transcript.init #[] (spec.domain spec.tables[0]! q).toUTF8)
        pure (ForInStep.yield (s.1.push t.rounds,
          s.2.push (ZkServer.Finish.encZk (ZkServer.Finish.shapeZk (Setup.ofCircuit st) v.1 extras.size) p))) :
          PS _).go l)
      ((do
        let extras ← (monadLift ((Setup.ofCircuit st).extra pts) : PS _)
        let ic ← innerCommitP (Hashes.ofSha512 Sha512.hash)
          (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
          (tape.innerSalt 0 q)
        let (p, t) ← (repPZk (asksS resp) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit st) v.1 v.2 q
          (spec.domain spec.tables[0]! q).toUTF8 tr (packed tr (Setup.ofCircuit st).m) cm.toC extras
          (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic
          (tape.extra 0) (tape.lanePad 0) (tape.salt 0 q) (tape.nonce 0 q) (priorOf (Setup.ofCircuit st) s.1 q)
          words[0]!).run (Transcript.init #[] (spec.domain spec.tables[0]! q).toUTF8)
        pure (ForInStep.yield (s.1.push t.rounds,
          s.2.push (FlockSoundness.Discharge.ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 extras.size) p))) :
          PS (ForInStep (Array (Array Round) × Array ByteArray))).go l) ∧
      ∀ (s' : ForInStep (Array (Array Round) × Array ByteArray)) (l' : Array Hash.Msg), ((do
        let extras ← (monadLift ((Setup.ofCircuit st).extra pts) : PS _)
        let ic ← innerCommitP (Hashes.ofSha512 Sha512.hash)
          (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
          (tape.innerSalt 0 q)
        let (p, t) ← (repPZk (asksS resp) (Hashes.ofSha512 Sha512.hash) (Setup.ofCircuit st) v.1 v.2 q
          (spec.domain spec.tables[0]! q).toUTF8 tr (packed tr (Setup.ofCircuit st).m) cm.toC extras
          (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic
          (tape.extra 0) (tape.lanePad 0) (tape.salt 0 q) (tape.nonce 0 q) (priorOf (Setup.ofCircuit st) s.1 q)
          words[0]!).run (Transcript.init #[] (spec.domain spec.tables[0]! q).toUTF8)
        pure (ForInStep.yield (s.1.push t.rounds,
          s.2.push (FlockSoundness.Discharge.ZkView.encZk (shapeZk (Setup.ofCircuit st) v.1 extras.size) p))) :
          PS (ForInStep (Array (Array Round) × Array ByteArray))).go l) = (.ok s', l') →
        (∃ b, s' = .yield b) ∧ l'.size = repStartZk spec #[st] (q + 1) := by
    intro q hq s l hl
    constructor
    · refine Same.bind (.refl _) fun e l₁ he _ => ?_
      rw [JsonRT.monadLift_go] at he
      have hx := (Prod.mk.inj he).1
      obtain rfl := (Prod.mk.inj he).2
      clear he
      refine SameR.bind (innerCommitP_sameR _ _ _) fun ic ic' l₂ hic hic' hR => ?_
      have hl₂ : l₂ = l := JsonRT.Still.go (JsonRT.Still.of_pureS (JsonRT.innerCommitP_pureS _ _ _)) hic'
      subst hl₂ hR
      rw [show ∀ {β : Type} (f : Array Hash.Msg → PS β), ((get : PS _) >>= f).go l₂ = (f l₂).go l₂ from fun _ => rfl]
      refine Same.bind (repFwAt_same resp hT hv (stop 0 (priorOf (Setup.ofCircuit st) s.1 q)) q _ cm pts hptm e hx tape 0
        _ (padsFw_toC ..) ic (priorOf (Setup.ofCircuit st) s.1 q) words[0]! _ l₂ (by rw [hl]; exact hc1 q hq)
        (hs _) (hh v hv q _)) fun pt l₃ _ _ => ?_
      exact .of_eq rfl
    · intro s' l' h
      obtain ⟨e, l₁, he, hA⟩ := JsonRT.go_bind_ok h
      rw [JsonRT.monadLift_go] at he
      have hx := (Prod.mk.inj he).1
      obtain rfl := (Prod.mk.inj he).2
      clear he
      obtain ⟨ic, l₂, hic, hB⟩ := JsonRT.go_bind_ok (y := (innerCommitP (Hashes.ofSha512 Sha512.hash)
        (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0))
        (tape.innerSalt 0 q) : PS InnerCommit)) hA
      have hl₂ : l₂ = l := JsonRT.Still.go (JsonRT.Still.of_pureS (JsonRT.innerCommitP_pureS _ _ _)) hic
      subst hl₂
      obtain ⟨⟨p, t⟩, l₃, hr, hC⟩ := JsonRT.go_bind_ok (y := (repPZk (asksS resp) (Hashes.ofSha512 Sha512.hash)
        (Setup.ofCircuit st) v.1 v.2 q (spec.domain spec.tables[0]! q).toUTF8 tr (packed tr (Setup.ofCircuit st).m)
        cm.toC e (padsOf tape 0 q (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0)) ic
        (tape.extra 0) (tape.lanePad 0) (tape.salt 0 q) (tape.nonce 0 q) (priorOf (Setup.ofCircuit st) s.1 q)
        words[0]!).run (Transcript.init #[] (spec.domain spec.tables[0]! q).toUTF8)) hB
      dsimp only at hC
      rw [JsonRT.go_pure] at hC
      obtain ⟨h₁, h₂⟩ := Prod.mk.inj hC
      refine ⟨⟨_, (Except.ok.inj h₁).symm⟩, ?_⟩
      rw [← h₂]
      rw [ZkTables.repStart_succ, ← hl, show (#[st] : Array Flock.Stmt)[q / 2]! = st by interval_cases q <;> rfl]
      exact repPZk_ends (spec := spec) hv hk6 hptsz hx hr
  rw [JsonRT.repStreams_one ht, ← Array.forIn_toList, ← Array.forIn_toList]
  refine Same.bind ?_ fun b l' _ _ => .of_eq rfl
  have h1 : ∀ {α : Type} [Inhabited α] (a : α), (#[a] : Array α)[0]! = a := fun _ => rfl
  have htb : (Array.range (#[Setup.ofCircuit st] : Array Setup).size).map (fun i =>
      packed (#[tr] : Array Trace)[i]! (#[Setup.ofCircuit st] : Array Setup)[i]!.m) =
      #[packed tr (Setup.ofCircuit st).m] := by
    rw [show Array.range (#[Setup.ofCircuit st] : Array Setup).size = #[0] from rfl]
    simp
  simp only [List.forIn_cons, List.forIn_nil, htb, h1]
  have hl0 : l₀.size = repStartZk spec #[st] 0 := by rw [hl₀]; simp [repStartZk]
  obtain ⟨b0, k0⟩ := body 0 (by decide) (#[], #[]) l₀ hl0
  refine Same.bind b0 fun s₁ l₁ _ h₁ => ?_
  obtain ⟨⟨b₁, hb₁⟩, hl₁⟩ := k0 _ _ h₁
  subst hb₁
  refine Same.bind (body 1 (by decide) b₁ l₁ hl₁).1 fun s₂ l₂ _ h₂ => ?_
  exact .refl _

end FlockArgument.Prover
