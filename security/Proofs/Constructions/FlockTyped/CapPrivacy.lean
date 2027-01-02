module

public import Proofs.Constructions.FlockTyped.TranscriptSimulation
public import Proofs.Constructions.FlockTyped.ZkWindowSplits
public import Proofs.Flock.Soundness.ZK.RealLeaves

/-! The first masked commitment, before the verifier opens a challenge.
The event may depend on all randomness outside the level-zero salts. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Game Common
open FlockSoundness.ZK (ideal_leaves_swap_fintype real_leaves_swap_fintype prCoin_congr_equiv)
open scoped ENNReal

variable {D : Type} [Inhabited D] (node : D → D → D) (leaf : List Word → List Bool → D)
  (saltBits : ℕ)

theorem cap_of_digests (lv : Level) (row : ℕ → List Word) (ss : List (List Bool))
    (dig : Fin (2 ^ lv.d) → D)
    (atRow : ∀ i : Fin (2 ^ lv.d), leaf (row i.val) (ss.getD i.val []) = dig i) :
    (commitRows node leaf lv row ss).2 =
      (Merkle.layersUp node (lv.d - lv.cap) (List.ofFn dig)).getLastD [] := by
  simp only [commitRows, Merkle.publish, Merkle.Tree.cap, List.length_map, List.length_range]
  apply congrArg (fun ds => (Merkle.layersUp node (lv.d - lv.cap) ds).getLastD [])
  apply List.ext_getElem (by simp)
  intro i hi _
  have lt : i < 2 ^ lv.d := by simpa using hi
  simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, List.getD_eq_getElem?_getD,
    List.getElem?_map, List.getElem?_range lt, Option.map_some, Option.getD_some]
  exact atRow ⟨i, lt⟩

omit [Inhabited D] in
/-- After replacing salted leaves by independent digests, the matching of tapes
may depend on the entire digest vector, hence also on any challenge derived from it. -/
theorem LeafHides.compare {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    {ι : Type} [Fintype ι] [DecidableEq ι] {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (x y : Ω → ι → List Word) (E G : Ω → (ι → D) → Prop)
    (perm : (ι → D) → Equiv.Perm Ω) (eq : ∀ ds ω, E ω ds = G (perm ds ω) ds) :
    prCoin (fun p : Ω × (ι → SaltBits saltBits) => E p.1 fun i => leaf (x p.1 i) (p.2 i).bits) ≤
      prCoin (fun p : Ω × (ι → SaltBits saltBits) => G p.1 fun i => leaf (y p.1 i) (p.2 i).bits) +
        2 * (Fintype.card ι : ℝ≥0∞) * δ := by
  obtain ⟨M, h⟩ := hide
  simp only [M.leaf_eq]
  have l := ideal_leaves_swap_fintype M.My M.cs h M.H (fun w i => M.dig (x w i)) E
  have r := real_leaves_swap_fintype M.My M.cs h M.H (fun w i => M.dig (y w i)) G
  let ideal := fun u : ι → M.B × SaltBits saltBits => fun i => M.H ((u i).1, M.cs (u i).2)
  let e : Equiv.Perm (Ω × (ι → M.B × SaltBits saltBits)) :=
    (Equiv.prodComm _ _).trans (((Equiv.refl _).prodShear (fun u => perm (ideal u))).trans
      (Equiv.prodComm _ _))
  have mid : prCoin (fun p : Ω × (ι → M.B × SaltBits saltBits) => E p.1 (ideal p.2)) = prCoin (fun p : Ω × (ι → M.B × SaltBits saltBits) => G p.1 (ideal p.2)) := by
    rw [← prCoin_congr_equiv e (fun p => G p.1 (ideal p.2))]
    exact congrArg prCoin (funext fun p => eq (ideal p.2) p.1)
  apply l.trans
  refine (add_le_add (mid.le.trans r) (le_refl _)).trans ?_
  rw [two_mul, add_mul, add_assoc]

/-- Replacing every row costs at most twice the per-leaf error per row.
Both tables can depend on the same independent side information. -/
theorem commitRows_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (lv : Level) {Ω : Type} [Fintype Ω] [Nonempty Ω] (row other : Ω → ℕ → List Word)
    (salts : Ω → (Fin (2 ^ lv.d) → SaltBits saltBits) → List (List Bool))
    (layout : ∀ ω ys (i : Fin (2 ^ lv.d)), (salts ω ys).getD i.val [] = (ys i).bits)
    (E : Ω → List D → Prop) :
    let prob := fun f : Ω → ℕ → List Word =>
      prCoin (fun p : Ω × (Fin (2 ^ lv.d) → SaltBits saltBits) =>
        E p.1 (commitRows node leaf lv (f p.1) (salts p.1 p.2)).2)
    prob row ≤ prob other + 2 * (2 ^ lv.d : ℕ) * δ := by
  let view := fun (ω : Ω) (ds : Fin (2 ^ lv.d) → D) =>
    E ω ((Merkle.layersUp node (lv.d - lv.cap) (List.ofFn ds)).getLastD [])
  let x := fun (f : Ω → ℕ → List Word) ω (i : Fin (2 ^ lv.d)) => f ω i.val
  have eq (f : Ω → ℕ → List Word) (p : Ω × (Fin (2 ^ lv.d) → SaltBits saltBits)) :
      E p.1 (commitRows node leaf lv (f p.1) (salts p.1 p.2)).2 =
        view p.1 (fun i => leaf (x f p.1 i) (p.2 i).bits) := by
    apply congrArg (E p.1)
    apply cap_of_digests
    intro i
    rw [layout]
  dsimp only
  simp_rw [eq]
  simpa only [Fintype.card_fin] using LeafHides.compare leaf saltBits hide (x row) (x other) view view
    (fun _ => Equiv.refl _) (fun _ _ => rfl)

variable (S : Constraints)

local notation "N" => 2 ^ Level.d (hiddenLevel0 S.m)
local notation "TailBits" => Fin (2 * aboveTapeLength saltBits S.m) → Bool
local notation "Salts" => Fin (N) → SaltBits saltBits
local notation "BitsAt" => Fin (maskedTapeLength saltBits S.m) → Bool

/-- Split off the salts before any query positions are known. -/
def levelZeroSalts : (TailBits) × (Salts) ≃ (BitsAt) :=
  (Equiv.prodComm _ _).trans <|
    (Equiv.prodCongr ((Equiv.arrowCongr (Equiv.refl _) (bitsEquiv saltBits)).trans
      (flatEquiv _ _)) (Equiv.refl _)).trans <|
    (Fin.appendEquiv _ _).trans
      (Equiv.arrowCongr (finCongr (maskedTapeLength_eq saltBits S)) (Equiv.refl _))

theorem levelZeroSalts_read (t : TailBits) (ys : Salts) (i : Fin (N)) :
    (saltsAt saltBits (hiddenSchedule S.m) (List.ofFn (levelZeroSalts saltBits S (t, ys))) 0).getD i.val [] =
      (ys i).bits := by
  let σ := extendFin [] (fun j => (ys j).bits)
  have blocks : ∀ q < N, (σ q).length = saltBits := by
    intro q h
    simp [σ, extendFin, h, SaltBits.bits]
  have flat : List.ofFn (flatEquiv (N) saltBits fun j => bitsEquiv saltBits (ys j)) =
      (List.range (N)).flatMap σ := by
    have e : List.range (N) = (List.finRange (N)).map Fin.val :=
      List.ext_getElem (by simp) fun j _ _ => by simp
    rw [flat_ofFn, e, List.flatMap_map]
    apply List.flatMap_congr
    intro p _
    simp [σ, extendFin, ofFn_bitsEquiv]
  have e : List.ofFn (levelZeroSalts saltBits S (t, ys)) =
      List.ofFn (Fin.append (flatEquiv (N) saltBits fun j => bitsEquiv saltBits (ys j)) t) := by
    rw [List.ofFn_congr (maskedTapeLength_eq saltBits S).symm]
    rfl
  rw [e, List.ofFn_fin_append, flat, saltsAt_blocks saltBits S σ blocks _ _ i.isLt]
  simp [σ, extendFin]

variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [Inv F]
  (ω : ℕ → F) (padding : F) (pack : Word → F) (unpack : F → Word)

/-- Any two tables and blinding choices, with independent fresh salts.
In particular a challenge chosen after reading the cap is postprocessing. -/
theorem hiddenCommitment_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    {Ω : Type} [Fintype Ω] [Nonempty Ω] (table other : Ω → Table S)
    (bl bl' : Ω → Blinds F) (E : Ω → List D → Prop) :
    let prob := fun (z : Ω → Table S) (b : Ω → Blinds F) => prCoin (fun p : (BitsAt) × Ω =>
      E p.2 (hiddenCommitment ω padding node leaf saltBits pack unpack S
        ⟨z p.2, List.ofFn p.1⟩ (b p.2)))
    prob table bl ≤ prob other bl' + 2 * (N : ℕ) * δ := by
  let e : ((Ω × (TailBits)) × (Salts)) ≃ ((BitsAt) × Ω) :=
    (Equiv.prodAssoc _ _ _).trans <| (Equiv.prodComm _ _).trans
      (Equiv.prodCongr (levelZeroSalts saltBits S) (Equiv.refl _))
  let rows := fun (z : Ω → Table S) (b : Ω → Blinds F) (p : Ω × (TailBits)) =>
    hiddenRow ω padding unpack (hiddenLevel0 S.m) (b p.1) (packed pack (S := S) ⟨z p.1, []⟩)
  let ss := fun (p : Ω × (TailBits)) (ys : Salts) =>
    saltsAt saltBits (hiddenSchedule S.m) (List.ofFn (levelZeroSalts saltBits S (p.2, ys))) 0
  dsimp only
  rw [← prCoin_congr_equiv e, ← prCoin_congr_equiv e]
  simp only [hiddenCommitment, hiddenCommit_eq]
  exact commitRows_hides node leaf saltBits hide (hiddenLevel0 S.m)
    (rows table bl) (rows other bl') ss (fun p => levelZeroSalts_read saltBits S p.2) (fun p => E p.1)

/-- The actual masked commitment on the uniform prover window. No
validity condition on either table or on the dummy opening is required. -/
theorem window_cap_hides [Fintype F] [Nonempty F] {δ : ℝ≥0∞}
    (hide : LeafHides leaf saltBits δ) (sl : MaskSlot) (z z' : Table S)
    (E : (Fin 2 → Pads F (padCount S)) → List D → Prop) :
    let prob := fun v => prCoin (fun r : Window F S sl saltBits =>
      E (window r).pads (hiddenCommitment ω padding node leaf saltBits pack unpack S
        ⟨fillSlot sl (window r).slot v, (window r).salts⟩ (window r).blinds))
    prob z ≤ prob z' + 2 * (N : ℕ) * δ := by
  let e := (Window.equiv (E := F) (S := S) (sl := sl) (saltBits := saltBits)).symm
  let rest := fun q => window (e (fun _ => false, q))
  let table := fun (v : Table S) q => fillSlot (S := S) sl (rest q).slot v
  let bl := fun q => (rest q).blinds
  let _ : Nonempty (PadsWindow F (padCount S) saltBits) :=
    ⟨(Classical.ofNonempty : Window F S sl saltBits).pads 0⟩
  dsimp only
  rw [← prCoin_congr_equiv e, ← prCoin_congr_equiv e]
  exact hiddenCommitment_hides node leaf saltBits S ω padding pack unpack hide
    (table z) (table z') bl bl (fun q => E (rest q).pads)

open Rounds
variable [Extension F] [DecidableEq F]
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (desc : CircuitDescription Op)
  (commit : Commitment Blind width) (setup : DecidedStatement desc commit → Constraints)
  (encode : (s : DecidedStatement desc commit) → Opening desc (Blind := Blind) → Table (setup s))
  (slot : DecidedStatement desc commit → MaskSlot)
  (coin : Codec F) (bits : ℕ) (digest : Codec D) (size : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (tauLeaf : Word → List Bool → D) (point : ℕ → F) (low : F → ℕ)
  (s : DecidedStatement desc commit)

local notation "logOf" => maskedLog coin bits digest size desc commit setup encode slot lagrange
  skip pinned packing ω padding node leaf tauLeaf saltBits point low s
local notation "Tape" => Window F (setup s) (slot s) saltBits

omit [Inv F] [Extension F] in
private theorem first_sent (c : MaskedSessionCoins F (setup s)) :
    0 < sentBefore (maskedSessionTurns (setup s) bits) (c.stopsAt pinned packing (slot s) bits) := by
  let ts := maskedSessionTurns (setup s) bits
  have start : ts = .send :: ts.tail := rfl
  change 0 < sentBefore ts _
  rw [start, sentBefore]
  simp [MaskedSessionCoins.stopsAt, Move.isDraw]

theorem maskedLog_first (a : Opening desc (Blind := Blind)) (c : FitCoins (E := F) (setup s))
    (r : Tape) :
    (logOf a c r).take 1 =
      [(prover, (Format.fixedList digest size).write
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit (setup s)
          (maskedWitness desc commit setup encode slot s a (window r)) (window r).blinds))] := by
  let ts := maskedSessionTurns (setup s) bits
  have start : ts = .send :: ts.tail := rfl
  unfold maskedLog maskedPeer
  dsimp only
  rw [show maskedSessionTurns (setup s) bits = .send :: ts.tail from start,
    Phase.blankRequest, Phase.request, Endpoint.answerTo, maskedHonestReply]
  simp only [first_sent, ↓reduceIte]
  rfl

/-- The first delivery is hidden even if the next challenge is chosen
from it or never sent. The dummy may be any opening of the right type. -/
theorem first_delivery_hides [Fintype F] {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (a dummy : Opening desc (Blind := Blind)) (c : FitCoins (E := F) (setup s)) :
    let first := fun v => (PMF.uniformOfFintype (Tape)).map fun r => (logOf v c r).take 1
    StatClose (2 * (2 ^ (hiddenLevel0 (setup s).m).d : ℕ) * δ) (first a) (first dummy) := by
  apply StatClose.of_prCoin
  intro E
  simp only [maskedLog_first]
  let event := fun (_ : Fin 2 → Pads F (padCount (setup s))) cap => E [(prover, (Format.fixedList digest size).write cap)]
  exact ⟨window_cap_hides node leaf saltBits (setup s) ω padding packing.pack packing.bit hide
    (slot s) (encode s a) (encode s dummy) event,
    window_cap_hides node leaf saltBits (setup s) ω padding packing.pack packing.bit hide
      (slot s) (encode s dummy) (encode s a) event⟩

omit [Inv F] [Extension F] in
private theorem pads_sent (c : MaskedSessionCoins F (setup s)) :
    1 < sentBefore (maskedSessionTurns (setup s) bits) (c.stopsAt pinned packing (slot s) bits) := by
  let ts := maskedSessionTurns (setup s) bits
  have start : ts = .send :: .draw (2 * (24 + (setup s).blocksLog) * bits) :: .send :: ts.drop 3 := rfl
  have rank : 0 < rankMove (setup s) bits := by
    unfold rankMove
    apply Nat.add_pos_left
    exact List.length_pos_of_ne_nil (by intro h; cases h)
  have go : ∀ i < 3, c.stopsAt pinned packing (slot s) bits i = false := by
    intro i hi
    interval_cases i
    · simp [MaskedSessionCoins.stopsAt]
    · simp [MaskedSessionCoins.stopsAt, show ∀ n, ¬ 2 + n ≤ 1 by omega]
    · have more : ¬ 2 + (maskedRepetitionTurns (setup s) bits).length ≤ 2 := by
        have pos : 0 < (maskedRepetitionTurns (setup s) bits).length :=
          List.length_pos_of_ne_nil (by intro h; cases h)
        omega
      have pair : 0 ≠ pairMove (setup s) bits := by unfold pairMove; omega
      have beta : 0 ≠ betaMove (setup s) bits := by unfold betaMove; omega
      simp only [MaskedSessionCoins.stopsAt, more, decide_false, Bool.false_and, Bool.or_false,
        Nat.sub_self, MaskedCoins.stopsAt, beq_eq_false_iff_ne.mpr rank.ne,
        beq_eq_false_iff_ne.mpr pair, beq_eq_false_iff_ne.mpr beta]
      rfl
  change 1 < sentBefore ts _
  rw [start, sentBefore, sentBefore, sentBefore]
  simp [Move.isDraw, go 0 (by decide), go 1 (by decide), go 2 (by decide)]

/-- The first challenge can be any bit string chosen from the cap.
Returning none stops before the pads commitment. -/
def linkPeer (answer : Message → Option Message) : Endpoint Party Message Unit :=
  .recv prover fun cap =>
    match answer cap with
    | none => .done ()
    | some d => .send prover d (.recv prover fun _ => .done ())

private theorem link_log (f : ℕ → Message → Option Message) (w : ℕ) (ts : List Move)
    (cap pads : Message) (answer : Message → Option Message) (h : f 0 [] = some cap)
    (k : ∀ d, f 1 d = some pads) :
    (Endpoint.connect prover verifier (Endpoint.answerTo verifier
      (fun i cs => (f i cs.flatten).map (fun m => [m]))
      (Phase.blankRequest (.send :: .draw w :: .send :: ts) [([] : Message)]) 0 [])
      (linkPeer answer)).1 =
      (prover,cap) :: (answer cap).elim [] (fun d => [(verifier,d), (prover,pads)]) := by
  simp only [Phase.blankRequest,drawCount_send,drawCount_draw,List.replicate_succ,Phase.request,
    Endpoint.answerTo,List.flatten_nil,h,Option.map_some,Endpoint.sendAll,
    List.length_cons,List.length_nil,Endpoint.receiveFixed,Bind.bind,Endpoint.bind,linkPeer,Endpoint.connect,and_self]
  cases answer cap with
  | none => rfl
  | some d =>
    simp only [Endpoint.connect,and_self,List.nil_append,k,Option.map_some,Endpoint.sendAll,Endpoint.bind]
    generalize Endpoint.answerTo _ _ _ _ _ = rest
    cases rest <;> rfl

local notation "peerOf" => maskedPeer coin bits digest size desc commit setup encode slot lagrange
  skip pinned packing ω padding node leaf tauLeaf saltBits point low s

def linkLog (answer : Message → Option Message) (a : Opening desc (Blind := Blind)) (r : Tape) :=
  (Endpoint.connect prover verifier (peerOf a r) (linkPeer answer)).1

def linkMessages (answer : Message → Option Message) (ps : Fin 2 → Pads F (padCount (setup s)))
    (root : List D) : List (Party × Message) :=
  let cap := (Format.fixedList digest size).write root
  let p := ps 0
  let pads := padsRoot node leaf packing.bit point { p with h := closePads (setup s) p.h }
  (prover,cap) :: (answer cap).elim [] (fun d => [(verifier,d), (prover,(Format.fixed digest size).write pads)])

local notation "exchange" => linkLog node leaf saltBits ω padding desc commit setup encode slot
  coin bits digest size lagrange skip pinned packing tauLeaf point low s
local notation "sent" => linkMessages node leaf desc commit setup digest size packing point s

theorem linkLog_eq (answer : Message → Option Message) (a : Opening desc (Blind := Blind)) (r : Tape) :
    exchange answer a r = sent answer (window r).pads
      (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit (setup s)
        (maskedWitness desc commit setup encode slot s a (window r)) (window r).blinds) := by
  let ts := maskedSessionTurns (setup s) bits
  have start : ts = .send :: .draw (2 * (24 + (setup s).blocksLog) * bits) :: .send :: ts.drop 3 := rfl
  unfold linkLog maskedPeer linkMessages
  dsimp only
  rw [show maskedSessionTurns (setup s) bits = _ from start]
  apply link_log
  · unfold maskedHonestReply
    simp only [first_sent, ↓reduceIte]
    rfl
  · intro d
    unfold maskedHonestReply
    simp only [pads_sent, ↓reduceIte]
    rfl

/-- No additional loss for an arbitrary first challenge, including
malformed strings or a refusal, and the resulting pads commitment. -/
theorem linkLog_hides [Fintype F] {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (answer : Message → Option Message) (a dummy : Opening desc (Blind := Blind)) :
    let view := fun v => (PMF.uniformOfFintype (Tape)).map (exchange answer v)
    StatClose (2 * (2 ^ (hiddenLevel0 (setup s).m).d : ℕ) * δ) (view a) (view dummy) := by
  apply StatClose.of_prCoin
  intro E
  simp only [linkLog_eq]
  let event := fun ps cap => E (sent answer ps cap)
  exact ⟨window_cap_hides node leaf saltBits (setup s) ω padding packing.pack packing.bit hide
    (slot s) (encode s a) (encode s dummy) event,
    window_cap_hides node leaf saltBits (setup s) ω padding packing.pack packing.bit hide
      (slot s) (encode s dummy) (encode s a) event⟩

end Constructions.FlockTyped
