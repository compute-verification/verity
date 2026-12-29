import evidence.Constructions.Flock.Prover.OpenEval
import evidence.Constructions.Flock.Prover.OpenMasked

/-! Masked level 0's start as a Core dataflow, and the masked opening: the
    one opening graph (`openingFlowFrom`) from this start. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0Msgs L0Rec)
open Verity.Local
open Verifier (lvl)

variable (mk : Masking) {C : Type} (ch : Channel C)

section Graph
/-- What level 0's masked lane rounds pass on. -/
inductive StartedWire where
  | word | weight | live | coins | rho | hidden
  deriving DecidableEq

def started (r : (Started × Sent) × C) : StartedWire → Val (Kind.type C)
  | .word => ⟨.words,r.1.1.front.word⟩
  | .weight => ⟨.words,r.1.1.front.weight⟩
  | .live => ⟨.live,after_ r⟩
  | .coins => ⟨.words,r.1.1.coins⟩
  | .rho => ⟨.wordMessage,r.1.1.rho⟩
  | .hidden => ⟨.hidden,r.1.1.msgs⟩

def startedCarry : StartedWire → OpenWire
  | .word => .word
  | .weight => .weight
  | .live => .live
  | .coins => .laneCoins
  | .rho => .rho
  | .hidden => .hidden

def startedLeaves : OpenWire → Option StartedWire
  | .word => some .word
  | .weight => some .weight
  | .live => some .live
  | .laneCoins => some .coins
  | .rho => some .rho
  | .hidden => some .hidden
  | _ => none

/-- The end of level 0's last lane round. Dependent coins of the pair are refused. -/
def blindFlow {O : Type} (lanes : Nat) (rest : Flow (Kind.type C) OpenWire O) : Flow (Kind.type C) OpenWire O :=
  Flow.bind .message (.binary "pair sums" .words .words .wordMessage fun w v => pure (pairSums mk w v)) #v[.word,.weight] <|
  sendFlow "send sums" .wordMessage .message sendSums <|
  drawFlow ch "pair coin 0" 2 2 .coin <|
  drawFlow ch "pair coin 1" 2 2 .b <|
  Flow.bind .rho (.binary "pair coins" .elements .elements .wordMessage fun a b => pairCoins a b) #v[.coin,.b] <|
  Flow.bind .hidden (.quinary "hiding messages" .words .wordMessage .wordMessage .words .words .hidden
    fun coins e rho w v => pure (hidingMsgs mk lanes coins e rho w v)) #v[.laneCoins,.message,.rho,.word,.weight] <|
  sendFlow "send hiding" .hidden .hidden sendHiding <|
  Flow.bind .word (.binary "blind word" .wordMessage .words .words fun rho w => pure (embedF (splitK (blinded mk rho w))))
    #v[.rho,.word] <|
  Flow.bind .weight (.unary "lift weight" .words .words fun v => pure (liftU v)) #v[.weight] <|
  Flow.bind .message (.binary "round message" .words .words .wordMessage fun w v => pure (roundPoly w v))
    #v[.word,.weight] <|
  sendFlow "send" .wordMessage .message sendMessage rest

/-- Lane round j of masked level 0. -/
def maskedLaneFlow (lanes : Nat) (last : Bool) (j : Nat) : Flow (Kind.type C) OpenWire StartedWire :=
  drawFlow ch "lane coin" 2 2 .coin <|
  Flow.bind .laneCoins (.binary "add coin" .words .elements .words fun (cs : Array F256) c => pure (cs.push (coinOf c)))
    #v[.laneCoins,.coin] <|
  if last then
    Flow.bind .word (.binary "fold word" .elements .words .words fun c w => pure (foldK (coinOf c) w)) #v[.coin,.word] <|
    Flow.bind .weight (.binary "fold weight" .elements .words .words fun c w => pure (foldK (coinOf c) w)) #v[.coin,.weight] <|
    blindFlow mk ch lanes <| .ret startedCarry
  else foldLaneFlow (maskMsg mk.lay mk.h (j + 1)) false <| .ret startedCarry

/-- Masked level 0's lane rounds, the last of which blinds, then the lane phase's record. -/
def maskedLanesFlow (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire OpenWire :=
  Flow.bind .laneCoins (.const "no coins" .words (pure #[])) #v[] <|
  Flow.bind .rho (.const "no pair" .wordMessage (pure ((0 : F256),(0 : F256)))) #v[] <|
  Flow.bind .hidden (.const "nothing hidden" .hidden (pure (default : Level0Msgs))) #v[] <|
  Flow.rounds (n := sch.k0) (fun j => maskedLaneFlow mk ch (2 ^ (lvl sch 0).lanes) (j.val + 1 == sch.k0) j.val)
    (fed startedLeaves) startedCarry startedLeaves <|
  Flow.bind .laneRecord (.quinary "lane record" .element .elements .element .words .wordMessage .laneRecord
    fun T (b : Array F128) y coins rho => pure (recordOf T (b.getD 0 0) y coins rho)) #v[.statement,.b,.value,.laneCoins,.rho] <|
  .ret id

/-- **Masked level 0's start**: the sample, then the lane rounds. -/
def maskedStartFlow (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire OpenWire :=
  (beginFlow ch sch mk.cover).pipe (maskedLanesFlow mk ch sch)

/-- What the masked opening leaves: the proof, level 0's hiding messages, the lane phase's record, and what was sent. -/
inductive MaskedOpened where
  | proof | hidden | laneRecord | live
  deriving DecidableEq

def maskedOpenedWire : MaskedOpened → OpenWire
  | .proof => .proof
  | .hidden => .hidden
  | .laneRecord => .laneRecord
  | .live => .live

/-- **Masked Flock's opening**: plain Flock's, from masked level 0's start. -/
def maskedOpeningFlow (ms : MerkleScheme) (sch : _root_.Flock.Schedule) : Flow (Kind.type C) OpenWire MaskedOpened :=
  openingFlowFrom ch ms sch (maskedStartFlow mk ch sch) maskedOpenedWire
end Graph

section Evaluates
variable (x : OpenWire → Val (Kind.type C)) (s : Sent × C)

theorem maskedLane_eval (lanes : Nat) (last : Bool) (j : Nat) (r : (Started × Sent) × C) :
    Flow.eval truth (maskedLaneFlow mk ch lanes last j) (Sum.elim (started r) x ∘ fed startedLeaves) =
      started <$> go (maskedLane mk ch lanes last j r.1.1) (after_ r) := by
  cases last
  · evaluate [maskedLaneFlow,foldLaneFlow,drawFlow,sendFlow,Flow.eval_bind2,fed,startedLeaves,started,Sum.elim_inl,maskedLane,
      foldLane,go_bind,go_pure,Bool.false_eq_true]
    refine bind_congr fun _ => bind_congr fun _ => congrArg Except.ok ?_
    funext w
    cases w <;> rfl
  · evaluate [maskedLaneFlow,blindFlow,drawFlow,sendFlow,Flow.eval_bind2,fed,startedLeaves,started,Sum.elim_inl,maskedLane,
      blind,go_bind,go_pure,go_lift]
    refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
      bind_congr fun _ => bind_congr fun _ => congrArg Except.ok ?_
    funext w
    cases w <;> rfl

theorem maskedLanes_agree (sch : _root_.Flock.Schedule) (T y : F128) (b : Array F128) (r : (Front × Sent) × C)
    (hT : x .statement = ⟨.element,T⟩) (hb : x .b = ⟨.elements,b⟩) (hy : x .value = ⟨.element,y⟩)
    (hx : ∀ w, x (frontCarry w) = fronted r w) :
    Agree (fun d y => (∀ w, y (frontCarry w) = fronted ((d.1.1.1.front,d.1.2),d.2) w) ∧
        y .hidden = ⟨.hidden,d.1.1.1.msgs⟩ ∧ y .laneRecord = ⟨.laneRecord,d.1.1.2⟩)
      (go (do
        let s ← steps (fun j => maskedLane mk ch (2 ^ (lvl sch 0).lanes) (j + 1 == sch.k0) j) sch.k0 { front := r.1.1 }
        return (s,recordOf T (b.getD 0 0) y s.coins s.rho)) (after_ r)) (Flow.eval truth (maskedLanesFlow mk ch sch) x) := by
  have word := hx .word
  have weight := hx .weight
  have live := hx .live
  simp only [frontCarry,fronted] at word weight live
  rw [go_bind,go_steps]
  evaluate [maskedLanesFlow]
  generalize 2 ^ (lvl sch 0).lanes = lanes
  rw [Flow.eval_rounds truth started (fun j (r : (Started × Sent) × C) =>
      go (maskedLane mk ch lanes (j + 1 == sch.k0) j r.1.1) (after_ r)) _ _ _ _ _ _
    (((⟨r.1.1,#[],(0,0),default⟩ : Started),r.1.2),r.2)
    (funext fun w => by cases w <;> first | exact word | exact weight | exact live | rfl)
    fun j r => maskedLane_eval mk ch _ lanes (j.val + 1 == sch.k0) j.val r]
  refine .bind fun r _ => ?_
  evaluate [startedLeaves,started,hT,hy,hb]
  exact ⟨fun w => by cases w <;> rfl,rfl,rfl⟩

/-- **Masked level 0's start** leaves its front, its hiding messages and the lane phase's record. -/
theorem maskedStart_agree (sch : _root_.Flock.Schedule) (T : F128) (cm : Committed) (g basis : Array F128)
    (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩) (hg : x .table = ⟨.elements,g⟩)
    (hb : x .basis = ⟨.elements,basis⟩) (hl : x .live = ⟨.live,s⟩) :
    Agree (fun d y => (∀ w, y (frontCarry w) = fronted ((d.1.1.1.front,d.1.2),d.2) w) ∧
        y .hidden = ⟨.hidden,d.1.1.1.msgs⟩ ∧ y .laneRecord = ⟨.laneRecord,d.1.1.2⟩)
      (go (maskedStart mk ch sch T cm.cap g basis) s) (Flow.eval truth (maskedStartFlow mk ch sch) x) := by
  rw [maskedStart,go_bind]
  refine (begin_agree ch x s sch mk.cover T cm g basis hT hh hg hb hl).pipe fun d y _ ⟨f,hy,b,hb,eb⟩ k => ?_
  rw [eb]
  exact maskedLanes_agree mk ch y sch T _ b ((d.1.1.1,d.1.2),d.2)
    ((k .statement (begin_keeps ch sch _ (by decide))).trans hT) hb hy f

theorem maskedStart_keeps (sch : _root_.Flock.Schedule) {w : OpenWire} (kept : w ∈ [.salts,.held]) :
    Flow.source (maskedStartFlow mk ch sch) w = some w := by
  cases w <;> first | exact absurd kept (by decide) |
    kept [maskedStartFlow,maskedLanesFlow,startedLeaves,beginFlow,drawFlow,sendFlow,tellFlow]

def maskedOpened (r : ((LigeritoProof × Level0Msgs × L0Rec) × Sent) × C) : MaskedOpened → Val (Kind.type C)
  | .proof => ⟨.opening,r.1.1.1⟩
  | .hidden => ⟨.hidden,r.1.1.2.1⟩
  | .laneRecord => ⟨.laneRecord,r.1.1.2.2⟩
  | .live => ⟨.live,after_ r⟩

/-- **The masked opening's graph is its program**, at every schedule. -/
theorem maskedOpening_eval (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (T : F128)
    (cm : Committed) (g basis : Array F128) (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩)
    (hg : x .table = ⟨.elements,g⟩) (hb : x .basis = ⟨.elements,basis⟩) (hs : x .salts = ⟨.layers,salts⟩)
    (hl : x .live = ⟨.live,s⟩) :
    Flow.eval truth (maskedOpeningFlow mk ch ms sch) x =
      maskedOpened <$> go (maskedOpening mk ch sch ms salts T cm g basis) s := by
  rw [maskedOpening,go_bind,map_bind]
  refine (openingFrom_eval ch ms x sch salts cm (maskedStartFlow mk ch sch) maskedOpenedWire _
    (fun d : ((Started × L0Rec) × Sent) × C => ((d.1.1.1.front,d.1.2),d.2))
    (fun d y => y .hidden = ⟨.hidden,d.1.1.1.msgs⟩ ∧ y .laneRecord = ⟨.laneRecord,d.1.1.2⟩)
    (fun d r => maskedOpened (((r.1.1,d.1.1.1.msgs,d.1.1.2),r.1.2),r.2)) hh hs (fun w => maskedStart_keeps mk ch sch)
    (maskedStart_agree mk ch x s sch T cm g basis hT hh hg hb hl) fun d r y z more p l same => ?_).trans ?_
  · funext w
    cases w
    · exact p
    · exact (same .hidden (by decide)).trans more.1
    · exact (same .laneRecord (by decide)).trans more.2
    · exact l
  · simp only [go_bind,go_pure,map_eq_pure_bind,bind_assoc,pure_bind]
    rfl
end Evaluates

end Verity.Flock.Argument.Prover
