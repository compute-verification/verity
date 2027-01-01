module

public import Proofs.Constructions.FlockTyped.ProjectedSession
public import Proofs.Constructions.FlockTyped.OracleReads
public import Proofs.Constructions.FlockTyped.CapOrder
public import Proofs.Constructions.FlockTyped.ConversationRoot
public import Proofs.Constructions.FlockTyped.PhaseDomain

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
variable {A : Type} (limit : Nat) (p : Endpoint Party Bool A)

local notation "Coins" => SessionCoins F128 shape
local notation "Reply" => SessionResponse (ByteDigest 64) F128 F128 shape

private theorem exchange_response (c : Coins) (fit : c.Fit) :
    response numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) c =
      projectedExchange C s least limit p c := by
  rw [projectedExchange, projectedReplies_eq C s least limit p c fit]
  exact bitStrategy_response C s least limit p c fit

/-- Both repetitions share the initial commitment. Each later commitment
can depend on the challenges already received, including earlier repetitions. -/
def history {S : Constraints} (c : SessionCoins F128 S) (w : Fin 2) :
    Nat → Option (Fin 2 × Nat × List Message)
  | 0 => none
  | i+1 => some (w,i,coinsBefore numberCodec 128 c (closeMove S 128 w i))

def accepted (c : Coins) (m : Reply) : Prop :=
  c.Fit ∧ projectedExchange C s least limit p c = some m ∧
  Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low shape m c = true

/-- Restrict agreement to a specified family of runs. This lets a reduction
charge the excluded challenges separately. -/
def projectedBatches (keep : Coins → Prop) : IOP.Batches (Option (Fin 2 × Nat × List Message)) (ByteDigest 64) :=
  fun h lv cap is o => ∃ (c : Coins) (m : Reply) (w : Fin 2) (i : Nat),
    keep c ∧ accepted C s least limit p c m ∧
    ((lv,cap,is),i) ∈ (checkedLevels low (schedule (shape).m) m.root
      (m.rep w).opening.folds (c.rep w).opening).zipIdx ∧
    h = history c w i ∧ o = (m.opened w).getD i ⟨[],[],[]⟩

private theorem covered {keep : Coins → Prop} {c : Coins} (hc : keep c)
    {m : Reply} (ok : accepted C s least limit p c m) (w : Fin 2) :
    IOP.Covered (projectedBatches C s least limit p keep) (history c w)
      (checkedLevels low (schedule (shape).m) m.root (m.rep w).opening.folds (c.rep w).opening)
      (m.opened w) := fun e he => ⟨c,m,w,e.2,hc,ok,he,rfl,rfl⟩

private theorem folds_length {c : Coins} {m : Reply}
    (ok : accepted C s least limit p c m) (w : Fin 2) :
    (m.rep w).opening.folds.length = levelsAt (shape).m - 1 := by
  have h := ok.2.1
  unfold projectedExchange at h
  obtain ⟨ms,_,read⟩ := Option.bind_eq_some_iff.mp h
  have sh := (sessionPhase_shaped numberCodec 128 digestCodec 512 shape m).mp
    (Phase.reply_shaped (sessionPhase numberCodec 128 digestCodec 512 shape) read)
  unfold SessionResponse.rep
  split
  · exact sh.1.1
  · exact sh.2.1

private def capAt {S : Constraints} (m : SessionResponse (ByteDigest 64) F128 F128 S)
    (w : Fin 2) : Nat → List (ByteDigest 64)
  | 0 => m.root
  | i+1 => ((m.rep w).opening.folds.map (·.cap)).getD i []

private theorem map_cap (fs : List (Fold (ByteDigest 64) F128)) (i : Nat) :
    (fs.map (·.cap)).getD i [] = (fs.getD i ⟨[],[],[],(0,0)⟩).cap := by
  simp only [List.getD_eq_getElem?_getD,List.getElem?_map]
  cases fs[i]? <;> rfl

private theorem fixed_caps :
    ∃ cap : Option (Fin 2 × Nat × List Message) → List (ByteDigest 64),
      ∀ (c : Coins) (m : Reply), accepted C s least limit p c m →
        ∀ w i, cap (history c w i) = capAt m w i := by
  let r := fun h xs => ∃ (c : Coins) (m : Reply) (w : Fin 2) (i : Nat),
    accepted C s least limit p c m ∧ history c w i = h ∧ capAt m w i = xs
  suffices ∃ f : Option (Fin 2 × Nat × List Message) → List (ByteDigest 64), ∀ h xs, r h xs → f h = xs by
    obtain ⟨f,hf⟩ := this
    exact ⟨f,fun c m ok w i => hf _ _ ⟨c,m,w,i,ok,rfl,rfl⟩⟩
  apply Oracle.select_unique r
  rintro _ _ _ ⟨c,m,w,i,ok,rfl,rfl⟩ ⟨d,n,v,j,good,eq,rfl⟩
  have hm := (exchange_response C s least limit p c ok.1).trans ok.2.1
  have hn := (exchange_response C s least limit p d good.1).trans good.2.1
  cases i <;> cases j <;> simp only [history,Option.some.injEq,Prod.mk.injEq] at eq
  · exact response_rooted numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) c d m n hm hn
  · cases eq
  · cases eq
  · rename_i i j
    obtain ⟨hw,hi,before⟩ := eq
    subst w
    subst i
    simp only [capAt]
    by_cases h : j < levelsAt (shape).m - 1
    · rw [map_cap,map_cap]
      exact cap_fixed numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) v j h c d before.symm m n hm hn
    · simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none (show (m.rep v).opening.folds.length ≤ j by
        rw [folds_length C s least limit p ok v]; omega),
        List.getElem?_eq_none (show (n.rep v).opening.folds.length ≤ j by
        rw [folds_length C s least limit p good v]; omega)]

/-- The actual replies pass the IOP verifier with one shared initial
table and later tables indexed only by the history before their queries. -/
def oracleReplay (initial : IOP.Codeword) (next : Fin 2 → Nat → List Message → IOP.Codeword)
    (c : Coins) : Prop :=
  ∃ m : Reply, projectedExchange C s least limit p c = some m ∧
    let tables := fun w i => next w i (coinsBefore numberCodec 128 c (closeMove shape 128 w i))
    IOP.accepts lagrange skip pinned packing omega low shape
      ⟨initial, IOP.interpret (tables 0) m.first, IOP.interpret (tables 1) m.second⟩ c = true

/-- For a fixed arbitrary bit prover, agreement of authenticated answers
on overlapping queries suffices to choose all tables before their queries.
The root table is common to both repetitions and all retained challenges.
This is an existence theorem for accepting runs, with no time bound. -/
theorem projected_oracles (keep : Coins → Prop)
    (agree : IOP.Consistent sizedNode sizedLeaf 1536 (projectedBatches C s least limit p keep)) :
    ∃ (initial : IOP.Codeword) (next : Fin 2 → Nat → List Message → IOP.Codeword),
      ∀ (c : Coins), keep c → c.Fit →
      (Endpoint.runAgainst verifier prover (projectedVerifier C s least limit c) p).any Prod.fst = true →
      oracleReplay C s least limit p initial next c := by
  obtain ⟨table,real⟩ := (IOP.consistent_iff sizedNode sizedLeaf 1536 _).mp agree
  obtain ⟨cap,fixed⟩ := fixed_caps C s least limit p
  let sch := schedule (shape).m
  let next := fun (w : Fin 2) (i : Nat) (bs : List Message) =>
    table (some (w,i,bs)) (sch.getD (i+1) noLevel) (cap (some (w,i,bs)))
  refine ⟨table none (sch.getD 0 noLevel) (cap none), next, ?_⟩
  intro c hc fit pass
  rw [projectedVerifier_replay] at pass
  cases run : projectedExchange C s least limit p c with
  | none => simp [run] at pass
  | some m =>
    rw [run,Option.any_some] at pass
    have ok : accepted C s least limit p c m := ⟨fit,run,pass⟩
    have root : cap none = m.root := fixed c m ok 0 0
    have later (w : Fin 2) :
        (fun i => next w i (coinsBefore numberCodec 128 c (closeMove shape 128 w i))) =
          IOP.after table (history c w) sch (m.rep w).opening.folds := by
      funext i
      exact congrArg (table (history c w (i+1)) (sch.getD (i+1) noLevel)) (fixed c m ok w (i+1))
    refine ⟨m,run,?_⟩
    dsimp only
    rw [root,later 0,later 1]
    exact IOP.accepts_of_replay low sizedNode sizedLeaf 1536 _ table real lagrange skip pinned packing omega
      m c (history c 0) (history c 1) rfl (covered C s least limit p hc ok 0) (covered C s least limit p hc ok 1) pass

end Constructions.FlockTyped.Deployed
