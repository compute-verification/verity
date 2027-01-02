module

import Proofs.Constructions.Lists
public import Proofs.Constructions.FlockTyped.WireReplay
public import Proofs.Constructions.FlockTyped.OracleReads
public import constructions.FlockTyped.Extractor

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Common
open _root_.Flock (F128)
variable (S : Constraints) {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
local notation "Coins" => SessionCoins F128 S
local notation "Reply" => SessionResponse (ByteDigest 64) F128 F128 S

/-- Both repetitions share the initial commitment. Each later commitment
can depend on the challenges already received, including earlier repetitions. -/
def history {S : Constraints} (c : SessionCoins F128 S) (w : Fin 2) :
    Nat → Option (Fin 2 × Nat × Message)
  | 0 => none
  | i+1 => some (w,i,capHistory S w (i+1) c)

def accepted (c : Coins) (m : Reply) : Prop :=
  c.Fit ∧ projectedExchange S limit p c = some m ∧
  Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c = true

/-- Restrict agreement to a specified family of runs. This lets a reduction
charge the excluded challenges separately. -/
def projectedBatches (keep : Coins → Prop) : IOP.Batches (Option (Fin 2 × Nat × Message)) (ByteDigest 64) :=
  fun h lv cap is o => ∃ (c : Coins) (m : Reply) (w : Fin 2) (i : Nat),
    keep c ∧ accepted S limit p c m ∧
    ((lv,cap,is),i) ∈ (checkedLevels low (schedule S.m) m.root
      ((m.rep w).opening.folds.map (·.cap)) (c.rep w).opening).zipIdx ∧
    h = history c w i ∧ o = (m.opened w).getD i ⟨[],[],[]⟩

private theorem covered {keep : Coins → Prop} {c : Coins} (hc : keep c)
    {m : Reply} (ok : accepted S limit p c m) (w : Fin 2) :
    IOP.Covered (projectedBatches S limit p keep) (history c w)
      (checkedLevels low (schedule S.m) m.root ((m.rep w).opening.folds.map (·.cap)) (c.rep w).opening)
      (m.opened w) := fun e he => ⟨c,m,w,e.2,hc,ok,he,rfl,rfl⟩

def capAt {S : Constraints} (m : SessionResponse (ByteDigest 64) F128 F128 S)
    (w : Fin 2) : Nat → List (ByteDigest 64)
  | 0 => m.root
  | i+1 => ((m.rep w).opening.folds.map (·.cap)).getD i []

/-- The commitment at a table address is determined by the challenge
bits released before that frame. This uses only successful parsing.
Neither prover honesty nor a positive verifier decision is required. -/
theorem projected_cap_fixed {S : Constraints} {c d : SessionCoins F128 S}
    {m n : SessionResponse (ByteDigest 64) F128 F128 S}
    (fc : c.Fit) (fd : d.Fit)
    (hm : projectedExchange S limit p c = some m)
    (hn : projectedExchange S limit p d = some n)
    (w v : Fin 2) (i j : Nat) (same : history c w i = history d v j) :
    capAt m w i = capAt n v j := by
  obtain ⟨xs,hx,rx⟩ := Option.bind_eq_some_iff.mp hm
  obtain ⟨ys,hy,ry⟩ := Option.bind_eq_some_iff.mp hn
  have atFrame := (Network.request_layout numberCodec 128 number_length S fc fd).readFrames_get
    verifier prover (fun _ f => f) ((plainFraming S).tests.map (Frame.receiveChecked prover limit))
    p hx hy
  obtain ⟨lx,root,folds,_⟩ := plainIndices_spec rx w
  obtain ⟨ly,root',folds',_⟩ := plainIndices_spec ry v
  cases i <;> cases j <;> simp only [history,Option.some.injEq,Prod.mk.injEq] at same
  · have eq : xs.headD [] = ys.headD [] := by
      simp only [List.headD_eq_head?_getD,List.head?_eq_getElem?,atFrame 0 rfl]
    rw [eq] at root
    exact Option.some.inj (root.symm.trans root')
  · cases same
  · cases same
  · rename_i i j
    obtain ⟨rfl,rfl,before⟩ := same
    have sent : xs[capFrame S w i]? = ys[capFrame S w i]? := by
      by_cases h : capFrame S w i < (plainFraming S).tests.length
      · apply atFrame
        have released := capHistory_released w i c fc (xs := xs.take (capFrame S w i))
          (by simp [lx,Nat.min_eq_left h.le])
        exact (released.trans before).trans (capHistory_released w i d fd
          (xs := ys.take (capFrame S w i)) (by simp [ly,Nat.min_eq_left h.le])).symm
      · simp [List.getElem?_eq_none (show xs.length ≤ capFrame S w i by omega),
          List.getElem?_eq_none (show ys.length ≤ capFrame S w i by omega)]
    rw [List.mapM_map] at folds folds'
    obtain ⟨len,atX⟩ := Verity.Constructions.mapM_eq_some_iff.mp folds
    obtain ⟨len',atY⟩ := Verity.Constructions.mapM_eq_some_iff.mp folds'
    rw [capAt,capAt,SessionResponse.rep,SessionResponse.rep,
        List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
    by_cases hi : i < (capSlots S w).length
    · rw [List.getElem?_eq_getElem (len.symm ▸ hi),List.getElem?_eq_getElem (len'.symm ▸ hi)]
      have msg : Frame.messageAt xs (capSlots S w)[i] = Frame.messageAt ys (capSlots S w)[i] := by
        rw [capFrame,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some] at sent
        cases e : (capSlots S w)[i] with
        | zero => rfl
        | succ j =>
          rw [e,Nat.add_sub_cancel] at sent
          simp [Frame.messageAt,List.getD_eq_getElem?_getD,sent]
      exact Option.some.inj ((atX i hi).symm.trans
        ((congrArg decodeFold msg).trans (atY i hi)))
    · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]

private theorem fixed_caps :
    ∃ cap : Option (Fin 2 × Nat × Message) → List (ByteDigest 64),
      ∀ (c : Coins) (m : Reply), accepted S limit p c m →
        ∀ w i, cap (history c w i) = capAt m w i := by
  let r := fun h xs => ∃ (c : Coins) (m : Reply) (w : Fin 2) (i : Nat),
    accepted S limit p c m ∧ history c w i = h ∧ capAt m w i = xs
  suffices ∃ f : Option (Fin 2 × Nat × Message) → List (ByteDigest 64), ∀ h xs, r h xs → f h = xs by
    obtain ⟨f,hf⟩ := this
    exact ⟨f,fun c m ok w i => hf _ _ ⟨c,m,w,i,ok,rfl,rfl⟩⟩
  apply Oracle.select_unique r
  rintro _ _ _ ⟨c,m,w,i,ok,rfl,rfl⟩ ⟨d,n,v,j,good,eq,rfl⟩
  exact projected_cap_fixed limit p ok.1 good.1 ok.2.1 good.2.1 w v i j eq.symm

/-- The actual replies pass the IOP verifier with one shared initial
table and later tables indexed only by the history before their queries. -/
def oracleReplay (initial : IOP.Codeword) (next : Fin 2 → Nat → Message → IOP.Codeword)
    (c : Coins) : Prop :=
  ∃ m : Reply, projectedExchange S limit p c = some m ∧
    let tables := fun w i => next w i (capHistory S w (i+1) c)
    IOP.accepts lagrange skip pinned packing omega low S
      ⟨initial, IOP.interpret (tables 0) m.first, IOP.interpret (tables 1) m.second⟩ c = true

/-- For a fixed arbitrary bit prover, agreement of authenticated answers
on overlapping queries suffices to choose all tables before their queries.
The root table is common to both repetitions and all retained challenges.
This is an existence theorem for accepting runs, with no time bound. -/
theorem projected_oracles (keep : Coins → Prop)
    (agree : IOP.Consistent sizedNode sizedLeaf 1536 (projectedBatches S limit p keep)) :
    ∃ (initial : IOP.Codeword) (next : Fin 2 → Nat → Message → IOP.Codeword),
      ∀ (c : Coins), keep c → c.Fit →
      (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst = true →
      oracleReplay S limit p initial next c := by
  obtain ⟨table,real⟩ := (IOP.consistent_iff sizedNode sizedLeaf 1536 _).mp agree
  obtain ⟨cap,fixed⟩ := fixed_caps S limit p
  let sch := schedule S.m
  let next := fun (w : Fin 2) (i : Nat) (bs : Message) =>
    table (some (w,i,bs)) (sch.getD (i+1) noLevel) (cap (some (w,i,bs)))
  refine ⟨table none (sch.getD 0 noLevel) (cap none), next, ?_⟩
  intro c hc fit pass
  rw [projectedVerifier_replay] at pass
  cases run : projectedExchange S limit p c with
  | none => simp [run] at pass
  | some m =>
    rw [run,Option.any_some] at pass
    have ok : accepted S limit p c m := ⟨fit,run,pass⟩
    have root : cap none = m.root := fixed c m ok 0 0
    have later (w : Fin 2) :
        (fun i => next w i (capHistory S w (i+1) c)) =
          IOP.after table (history c w) sch (m.rep w).opening.folds := by
      funext i
      exact congrArg (table (history c w (i+1)) (sch.getD (i+1) noLevel)) (fixed c m ok w (i+1))
    refine ⟨m,run,?_⟩
    dsimp only
    rw [root,later 0,later 1]
    exact IOP.accepts_of_replay low sizedNode sizedLeaf 1536 _ table real lagrange skip pinned packing omega
      m c (history c 0) (history c 1) rfl (covered S limit p hc ok 0) (covered S limit p hc ok 1) pass

end Constructions.FlockTyped.Deployed
