import evidence.Constructions.Flock.Prover.RingSwitchGraph
import evidence.Constructions.Flock.Prover.OpenMaskedGraph
import evidence.Constructions.Flock.Prover.InnerGraph
import evidence.Constructions.Flock.Prover.Repetition

/-! One repetition of the prover as one Core dataflow: the graphs of its
    phases composed. Plain and masked Flock share the phases before the
    opening and the proof's assembly. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0Msgs L0Rec PadLayout Lin ZkProof InnerProof)
open Verity.Local
open Verifier (maskedReducing)

variable {C : Type} (ch : Channel C) (st : Setup) (sch : _root_.Flock.Schedule)

inductive RepWire where
  | talk | table | packed | held | prior | extras | salts | pads | padded
  | reduced | switched | statement | basis | live | opening | proof
  | hidden | laneRecord | constraints | finalC | inner | maskedProof | unit
  deriving DecidableEq

section Parts
def reduceReads : ReduceWire → RepWire
  | .talk => .talk
  | .table => .table
  | _ => .unit

def reduceOut : RepWire → Option Settled
  | .reduced => some .reduced
  | .talk => some .talk
  | _ => none

def switchReads : SwitchWire → RepWire
  | .talk => .talk
  | .table => .table
  | .reduced => .reduced
  | .extras => .extras
  | .prior => .prior
  | _ => .unit

def switchOut : RepWire → Option SwitchedWire
  | .switched => some .switched
  | .talk => some .talk
  | _ => none

/-- The reduce phase and the ring switch, then what the opening starts from. -/
def phasesFlow (send : Sends) (root : Option ByteArray) (test : RankTest) (cap : ByteArray) (links : Nat) :
    Flow (Kind.type C) RepWire RepWire :=
  Flow.sub (reduceFlow ch send (maskedReducing st) root cap) reduceReads reduceOut <|
  Flow.sub (switchFlow ch send (maskedReducing st) test links) switchReads switchOut <|
  Flow.bind .statement (.unary "batched claim" .switched .element fun (s : Batched) => pure s.2.1) #v[.switched] <|
  Flow.bind .basis (.unary "basis" .switched .elements fun (s : Batched) => pure (basisVals s.2.2 (st.m - 7))) #v[.switched] <|
  Flow.bind .live (.unary "nothing sent" .talk .live fun (a : Talk C) => pure (({ transcript := a.1 } : Sent),a.2)) #v[.talk] <|
  .ret id

def openingReads : OpenWire → RepWire
  | .live => .live
  | .table => .packed
  | .basis => .basis
  | .held => .held
  | .salts => .salts
  | .statement => .statement
  | _ => .unit

/-- The proof both variants send, from what the phases left. -/
def assembleFlow {O : Type} (rest : Flow (Kind.type C) RepWire O) : Flow (Kind.type C) RepWire O :=
  Flow.bind .talk (.unary "transcript" .live .talk fun (s : Sent × C) => pure (s.1.transcript,s.2)) #v[.live] <|
  Flow.bind .proof (.quaternary "proof" .committed .reduced .switched .opening .proof
    fun (cm : Commit) (r : Reduced) (s : Batched) (lg : LigeritoProof) => pure (proofFrom st.merkle sch cm r s lg))
    #v[.held,.reduced,.switched,.opening] rest
end Parts

section Variants
inductive RepOut where
  | proof | talk
  deriving DecidableEq

def openedHome : RepWire → Option Opened
  | .opening => some .proof
  | .live => some .live
  | _ => none

/-- **Flock's repetition.** -/
def plainRepetition (cap : ByteArray) (links : Nat) : Flow (Kind.type C) RepWire RepOut :=
  (phasesFlow ch st clear none none cap links).pipe <|
  Flow.sub (openingFlow ch st.merkle sch) openingReads openedHome <|
  assembleFlow st sch <|
  .ret fun | .proof => .proof | .talk => .talk

def maskedHome : RepWire → Option MaskedOpened
  | .opening => some .proof
  | .live => some .live
  | .hidden => some .hidden
  | .laneRecord => some .laneRecord
  | _ => none

def innerReads : InnerWire → RepWire
  | .talk => .talk
  | .pads => .pads
  | .padded => .padded
  | .finalC => .finalC
  | .constraints => .constraints
  | _ => .unit

def innerOut : RepWire → Option Proved
  | .inner => some .proof
  | .talk => some .talk
  | _ => none

/-- **Masked Flock's repetition**: the constraints on the pads and the inner proof come after. -/
def maskedRepetition (mk : Masking) (words : Array (List F128) → Bool) (root dom cap : ByteArray) (links : Nat) :
    Flow (Kind.type C) RepWire RepOut :=
  (phasesFlow ch st (behind mk.lay mk.h) (some root) (some words) cap links).pipe <|
  Flow.sub (maskedOpeningFlow mk ch st.merkle sch) openingReads maskedHome <|
  assembleFlow st sch <|
  Flow.bind .constraints (.quaternary "constraints" .talk .proof .hidden .laneRecord .constraints
    fun (a : Talk C) (p : _root_.Flock.Proof) (zl : Level0Msgs) (rec : L0Rec) =>
      constraintsOf st mk.lay root dom a.1.rounds p zl rec) #v[.talk,.proof,.hidden,.laneRecord] <|
  Flow.bind .finalC (.unary "masked final value" .proof .element fun (p : _root_.Flock.Proof) => pure p.zerocheck.finalC)
    #v[.proof] <|
  Flow.sub (innerFlow ch mk.lay) innerReads innerOut <|
  Flow.bind .maskedProof (.ternary "masked proof" .proof .hidden .innerProof .maskedProof
    fun (p : _root_.Flock.Proof) (zl : Level0Msgs) (inner : InnerProof) => pure (⟨p,zl,inner⟩ : ZkProof))
    #v[.proof,.hidden,.inner] <|
  .ret fun | .proof => .maskedProof | .talk => .talk
end Variants

section Evaluates
variable (x : RepWire → Val (Kind.type C)) (s : Talk C) (tr : Trace) (g : Array F128) (cm : Commit)
  (prior : Array (List F128)) (extras : Array Claim) (salts : Array (Array ByteArray))

/-- What a repetition starts from. -/
structure Given : Prop where
  talk : x .talk = ⟨.talk,s⟩
  table : x .table = ⟨.table,tr⟩
  packed : x .packed = ⟨.elements,g⟩
  held : x .held = ⟨.committed,cm⟩
  prior : x .prior = ⟨.points,prior⟩
  extras : x .extras = ⟨.claims,extras⟩
  salts : x .salts = ⟨.layers,salts⟩

theorem go_bare {α : Type} (y : OM C α) (s : Talk C) :
    go (bare y) s = go y ({ transcript := s.1 },s.2) >>= fun r => pure ((r.1.1,r.1.2.transcript),r.2) := by
  simp only [go,bare,StateT.run,Functor.map,StateT.map,bind,pure]

theorem phases_agree {E P : Type} (side : Side C E P) (cap : ByteArray)
    (given : Given x s tr g cm prior extras salts) :
    Agree (fun d y => y .reduced = ⟨.reduced,d.1.1.1⟩ ∧ y .switched = ⟨.switched,d.1.1.2⟩ ∧
        y .statement = ⟨.element,d.1.1.2.2.1⟩ ∧ y .basis = ⟨.elements,basisVals d.1.1.2.2.2 (st.m - 7)⟩ ∧
        y .live = ⟨.live,({ transcript := d.1.2 } : Sent),d.2⟩)
      (go (phases ch st side cap tr prior extras) s)
      (Flow.eval truth (phasesFlow ch st side.send side.root side.test cap extras.size) x) := by
  simp only [phases,go_bind,go_pure]
  rw [phasesFlow,Flow.eval_sub,reduceFlow_eval ch side.send truth (maskedReducing st) side.root cap tr s _ given.table given.talk]
  simp only [map_eq_pure_bind,bind_assoc,pure_bind]
  refine .bind fun d _ => ?_
  rw [Flow.eval_sub,switchFlow_eval ch side.send truth (maskedReducing st) side.test prior tr d.1.1 extras (after_ d) _
    given.prior given.table rfl given.extras rfl]
  simp only [map_eq_pure_bind,bind_assoc,pure_bind]
  refine .bind fun d _ => ?_
  evaluate [switchOut,switchedOut,reduceOut,settled]
  exact ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem phases_keeps (send : Sends) (root : Option ByteArray) (test : RankTest) (cap : ByteArray) (links : Nat) {w : RepWire}
    (kept : w ∈ [.packed,.held,.salts,.pads,.padded]) :
    Flow.source (phasesFlow ch st send root test cap links) w = some w := by
  cases w <;> first | exact absurd kept (by decide) | kept [phasesFlow,reduceOut,switchOut]

/-- What a repetition leaves: its proof, and what the prover holds after it. -/
def repeated (k : Kind) (r : (k.type C × Transcript) × C) : RepOut → Val (Kind.type C)
  | .proof => ⟨k,r.1.1⟩
  | .talk => ⟨.talk,after_ r⟩

/-- **Plain Flock's repetition's graph is its program**, for every statement. -/
theorem plainRepetition_eval (given : Given x s tr g cm prior extras salts) :
    Flow.eval truth (plainRepetition ch st sch (flat cm.cap) extras.size) x =
      repeated .proof <$> go (repetition ch st sch (plainSide ch st sch salts) tr g cm prior extras) s := by
  refine Agree.eq ?_
  rw [repetition,go_bind]
  refine (phases_agree ch st x s tr g cm prior extras salts (plainSide ch st sch salts) (flat cm.cap) given).pipe
    fun d y _ ⟨hr,hw,hT,hb,hl⟩ k => ?_
  replace k := fun w out => k w (phases_keeps ch st _ _ _ _ _ out)
  rw [Flow.eval_sub,opening_eval ch st.merkle _ _ sch salts _ cm g _ hT ((k .held (by decide)).trans given.held)
    ((k .packed (by decide)).trans given.packed) hb ((k .salts (by decide)).trans given.salts) hl]
  evaluate [plainSide,go_bare,go_bind,go_pure]
  refine .bind fun l _ => ?_
  evaluate [assembleFlow,openedHome,opened,(k .held (by decide)).trans given.held,hr,hw]
  funext w
  cases w <;> rfl

/-- **Masked Flock's repetition's graph is its program**, for the pads on
    `.pads` committed as `.padded`. -/
theorem maskedRepetition_eval (mk : Masking) (words : Array (List F128) → Bool) (dom : ByteArray) (pads : PadsZk) (ic : InnerCommit)
    (given : Given x s tr g cm prior extras salts) (hp : x .pads = ⟨.pads,pads⟩) (hi : x .padded = ⟨.padded,ic⟩) :
    Flow.eval truth (maskedRepetition ch st sch mk words ic.root dom (flat cm.cap) extras.size) x =
      repeated .maskedProof <$>
        go (repetition ch st sch (maskedSide ch st sch salts mk words dom pads ic) tr g cm prior extras) s := by
  refine Agree.eq ?_
  rw [repetition,go_bind]
  refine (phases_agree ch st x s tr g cm prior extras salts (maskedSide ch st sch salts mk words dom pads ic) (flat cm.cap)
    given).pipe fun d y _ ⟨hr,hw,hT,hb,hl⟩ k => ?_
  replace k := fun w out => k w (phases_keeps ch st _ _ _ _ _ out)
  rw [Flow.eval_sub,maskedOpening_eval mk ch _ _ st.merkle sch salts _ cm g _ hT ((k .held (by decide)).trans given.held)
    ((k .packed (by decide)).trans given.packed) hb ((k .salts (by decide)).trans given.salts) hl]
  have get_ : ∀ s : Talk C, go (get : PM C Transcript) s = pure ((s.1,s.1),s.2) := fun _ => rfl
  evaluate [maskedSide,closing,go_bare,go_bind,go_pure,go_lift,get_]
  refine .bind fun l _ => ?_
  evaluate [assembleFlow,maskedHome,maskedOpened,(k .held (by decide)).trans given.held,hr,hw]
  refine .bind fun cons _ => ?_
  rw [Flow.eval_sub,innerFlow_eval ch truth mk.lay pads ic _ cons (after_ ((l.1.1,l.1.2.transcript),l.2)) _
    ((k .pads (by decide)).trans hp) ((k .padded (by decide)).trans hi) rfl rfl rfl]
  simp only [map_eq_pure_bind,bind_assoc,pure_bind]
  refine .bind fun i _ => ?_
  evaluate [innerOut,proved]
  funext w
  cases w <;> rfl
end Evaluates

end Verity.Flock.Argument.Prover
