module

public import evidence.Examples.Agreement
public import security.Proofs.Correspondence
public import security.Proofs.Period
public import evidence.Proofs.Accounting.Network
public import evidence.Proofs.Accounting.Bandwidth

/-! What one direct matrix verdict entails for a prover program. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Properties
variable {n : Nat} {t : RunInputs Input n} {m : History} {d : Commitments}

private theorem unpacked {w : Nat} {s : Message} {x : Bits w} (h : unpack w s = some x) :
    s = List.ofFn x := by
  simp [unpack] at h
  obtain ⟨rfl,rfl⟩ := h
  exact List.ofFn_getElem.symm

private theorem read_cons {i : Nat} {ids : List Nat} {msg : Message} {xs : List Message}
    {read : Nat → Option Message} :
    (i :: ids).mapM read = some (msg :: xs) ↔ read i = some msg ∧ ids.mapM read = some xs := by
  rw [List.mapM_cons]
  cases read i <;> cases ids.mapM read <;> simp

theorem Checks.initial (ok : Checks t m d) : m[0]?.join = some (List.ofFn d) := by
  obtain ⟨_,msg,read⟩ := Option.bind_eq_some_iff.mp ok.declared
  exact msg.trans (congrArg some (unpacked read))

theorem Checks.intermediate (ok : Checks t m d) :
    ∃ a b i mid, m[spotAt 1]?.join = some a ∧ selected a = some i ∧
      m[spotAt 2]?.join = some (List.ofFn mid) ∧ m[spotAt 3]?.join = some [b] ∧
      let x := tile (operands d) i
      if b then x 1 * x 3 + value mid = value (outputRoot d i)
      else x 0 * x 2 = value mid := by
  obtain ⟨xs,read,yes⟩ := ok.spot
  obtain ⟨a,msg,b,u,v,i,mid,rfl,first,second,mac⟩ := sampledStep d xs yes
  simp only [read_cons] at read
  exact ⟨a,b,i,mid,read.1,first,read.2.1.trans (congrArg some (unpacked second)),read.2.2.1,mac⟩

theorem Checks.product (ok : Checks t m d) :
    ∃ (salt : Bits 8) (formed : Bits 64) (q : Bits 2) (i : Fin 4), m[workAt 1]?.join = some (List.ofFn salt) ∧
      m[workAt 2]?.join = some (List.ofFn formed) ∧ m[workAt 3]?.join = some (List.ofFn q) ∧
      batch.positions[(first q).val]? = some i ∧
      value (Verity.word (n := 4) formed i) = (Pearl.honest salt (byte ∘ operands d) i).1 ∧
      value (outputRoot d i) = result (operands d) i := by
  obtain ⟨xs,read,yes⟩ := ok.work
  obtain ⟨s,f,a,r,q,i,salt,formed,rfl,hq,select,hs,hf,raw,eq⟩ := workProduct d xs yes
  simp only [read_cons,unpacked hs,unpacked hf,unpacked hq] at read
  exact ⟨salt,formed,q,i,read.1,read.2.1,read.2.2.1,select,raw,eq⟩

set_option maxRecDepth 2048 in
theorem readWord {i : Fin 2} {clock challenge answer : Nat} {data : Store.Data}
    (ok : timed t m clock (.read i) [challenge,answer] (checkRead i) data) :
    ∃ q elapsed, t.input clock (.read i) = some elapsed ∧ elapsed ≤ 500000 + (Store.audit data).rtt ∧
      m[challenge]?.join = some (List.ofFn q) ∧
      m[answer]?.join = some (List.ofFn (data (Store.address q))) := by
  obtain ⟨elapsed,time,xs,args,yes⟩ := ok
  unfold checkRead at yes
  split at yes <;> try contradiction
  rename_i a b
  cases ha : unpack 3 a <;> cases hb : unpack 8 b <;> simp [ha,hb] at yes
  rename_i q reply
  have copy : (List.finRange 8).all (fun j => reply j == data (Store.address q) j) = true :=
    (Bool.and_eq_true_iff.mp yes).2
  have eq : reply = data (Store.address q) := funext fun j =>
    eq_of_beq (List.all_eq_true.mp copy j (List.mem_finRange _))
  simp only [read_cons,unpacked ha,unpacked hb,eq] at args
  exact ⟨q,elapsed,time,of_decide_eq_true (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp yes).1).2,args.1,args.2.1⟩

theorem Checks.receipt (ok : Checks t m d) :
    ∃ (seed : Bits 8) (table : Bits 146) (pos : Bits 1) (v : Bits 32) (start boundary arrived : Nat),
      t.input (passAt 5) .pass = some (start,boundary,arrived) ∧
      m[passAt 1]?.join = some (List.ofFn seed) ∧ m[passAt 2]?.join = some (List.ofFn table) ∧
      m[passAt 3]?.join = some (List.ofFn pos) ∧ m[passAt 4]?.join = some (List.ofFn v) ∧
      Store.checkPass (Store.audit (operands d)) ⟨fun _ => 0,start,boundary,arrived⟩
        seed table pos v = true := by
  obtain ⟨⟨s,b,r⟩,time,xs,args,yes⟩ := ok.bandwidth
  unfold checkPass at yes
  dsimp only at yes
  split at yes <;> try contradiction
  rename_i seed table pos reply
  simp only [Option.getD_eq_iff,Bool.false_eq_true, and_false, or_false,bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq] at yes
  obtain ⟨u,hu,v,hv,q,hq,o,ho,valid⟩ := yes
  simp only [read_cons,unpacked hu,unpacked hv,unpacked hq,unpacked ho] at args
  exact ⟨u,v,q,o,s,b,r,time,args.1,args.2.1,args.2.2.1,args.2.2.2.1,valid⟩

variable {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {c : Computation Op}

set_option maxRecDepth 4096 in
/-- The link splits the twelve 16-bit commitments into sixteen 12-bit
    frames. The reassembled bits must match, in the original order. -/
private theorem reassemble (d : Commitments) :
    (List.ofFn fun i => payload (Link.expected (k := 12) d i)).flatten = List.ofFn d := by
  with_unfolding_all rfl

theorem Checks.network (ok : Checks t m d)
    {D : CircuitDescription Op} {L : Type} {p : Placement D L} {space : L → Nat} {rate : L → L → Nat}
    (q : Pebbling p) (τ : D.Trace) (devices : L → Prop) (a b : L) (start : Nat)
    (tap : ∀ obs, t.input (linkAt 1) .traffic = some obs → sees q τ a b start obs)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b) :
    let arrived := fun i : Fin 32 => (q.incoming devices (start+i.val)).map τ
    (∀ i, arrived i = payload (Link.expected (k := 12) d i)) ∧
      (List.ofFn arrived).flatten = List.ofFn d ∧
      (List.ofFn fun i : Fin 32 => q.incoming devices (start+i.val)).flatten.length = 192 := by
  intro arrived
  obtain ⟨obs,got,alive,grid⟩ := ok.link
  obtain ⟨eq,_,count⟩ := Link.exact alive grid
  have every := at_cut devices q τ fits cut (tap obs got)
  refine ⟨fun i => (every i).trans (by rw [eq]),?_,volume _ τ _ every count⟩
  unfold arrived
  rw [funext every,eq]
  exact reassemble d

-- The remaining proofs reduce the complete interleaved four-party fixture.
set_option maxRecDepth 4096

def offset (m : History) (j : Nat) :=
  (((Program.numberedTurns direct "P" m).take j).flatMap Program.Turn.outgoing).length

/-- Every prover output, including the two SPOT frames, belongs to this
    same circuit. The checks above identify the words at each position. -/
theorem accounting (yes : (fixtureObserve eval direct "P" "V" 0 P t).verdict = some true)
    (known : (fixtureObserve eval direct "P" "V" 0 P t).actual = some c) :
    ∃ m d, Checks t m d ∧ Materialized (c.trace eval) d (Program.replySource c.circuit 0) ∧
      ∀ j, j ≤ decisionRound → direct[j]?.map Round.party = some "P" → ∀ w (x : Bits w),
        m[j]?.join = some (List.ofFn x) →
        Materialized (c.trace eval) x (Program.replySource c.circuit (offset m j)) := by
  obtain ⟨m,d,ok⟩ := agreement eval P t yes
  refine ⟨m,d,ok,fixturePublished eval P t decisionIndex ok.played known (r := 0)
    (by decide) (by with_unfolding_all rfl) ok.initial,?_⟩
  intro j le owner w x msg
  exact fixturePublished eval P t decisionIndex ok.played known le owner msg

/-- Compare two continuations through the send at j. The event stream
    contains local deliveries, fresh inputs and transmit markers. -/
def through (t : RunInputs Input n) (m : History) (j : Nat) :=
  (t.z.initial, offset m j, Program.events ((Program.numberedTurns direct "P" m).take (j+1)) t.z.external t.coins)

theorem Checks.fixed {u : RunInputs Input n} {l : History} {e : Commitments}
    {c' : Computation Op} (left : Checks t m d) (right : Checks u l e)
    (a : (fixtureObserve eval direct "P" "V" 0 P t).actual = some c)
    (b : (fixtureObserve eval direct "P" "V" 0 P u).actual = some c')
    {j w : Nat} {x y : Bits w} (le : j ≤ decisionRound) (owner : direct[j]?.map Round.party = some "P")
    (same : through t m j = through u l j)
    (msg : m[j]?.join = some (List.ofFn x)) (other : l[j]?.join = some (List.ofFn y)) : x = y := by
  obtain ⟨_,first,_⟩ := replayed eval P t decisionIndex left.played a
  obtain ⟨_,second,_⟩ := replayed eval P u decisionIndex right.played b
  obtain ⟨_,wire,party⟩ := Option.map_eq_some_iff.mp owner
  simp only [through,Prod.mk.injEq] at same
  have eq := first.fixed second same.1 (Nat.lt_succ_of_le le) (Nat.lt_succ_of_le le)
    (transmitted t left.played wire party msg) (transmitted u right.played wire party other)
    same.2.1 (by simp) same.2.2
  exact Option.some.inj (by simpa only [unpack_ofFn] using congrArg (unpack w) eq)

private theorem sameBits {w : Nat} {x y : Bits w} {msg : Option Message}
    (a : msg = some (List.ofFn x)) (b : msg = some (List.ofFn y)) : x = y := by
  have eq := congrArg (unpack w) (Option.some.inj (a.symm.trans b))
  simpa only [unpack_ofFn,Option.some.injEq] using eq

section
variable {u : Bool → RunInputs Input n} {l : Bool → History} {actual : Bool → Computation Op}
    (ok : ∀ b, Checks (u b) (l b) d)
    (replay : ∀ b, (fixtureObserve eval direct "P" "V" 0 P (u b)).actual = some (actual b))

include ok replay

/-- Two successful continuations from the same intermediate commitment
    establish the full tile. Each run alone checks one multiply-add. -/
theorem bothSteps (same : through (u false) (l false) (spotAt 2) = through (u true) (l true) (spotAt 2))
    (a : Message) (i : Fin 4) (pick : selected a = some i)
    (firstStage : ∀ b, (l b)[spotAt 1]?.join = some a) (secondStage : ∀ b, (l b)[spotAt 3]?.join = some [b]) :
    value (outputRoot d i) = result (operands d) i := by
  have step (b) : ∃ mid, (l b)[spotAt 2]?.join = some (List.ofFn mid) ∧
      let x := tile (operands d) i
      if b then x 1 * x 3 + value mid = value (outputRoot d i)
      else x 0 * x 2 = value mid := by
    obtain ⟨s,j,k,mid,h,hs,r,hj,eq⟩ := (ok b).intermediate
    have : s = a := Option.some.inj (h.symm.trans (firstStage b))
    subst s
    have : k = i := Option.some.inj (hs.symm.trans pick)
    have : j = b := (List.cons.inj (Option.some.inj (hj.symm.trans (secondStage b)))).1
    subst k j
    exact ⟨mid,r,eq⟩
  obtain ⟨x,one,left⟩ := step false
  obtain ⟨y,two,right⟩ := step true
  have eq := (ok false).fixed (ok true) (replay false) (replay true) (by decide +kernel)
    (by with_unfolding_all rfl) same one two
  subst y
  let t := tile (operands d) i
  change t 0 * t 2 = value x at left
  change t 1 * t 3 + value x = value (outputRoot d i) at right
  rw [← right,← left,UInt8.add_comm]
  rfl

/-- A common pre-challenge history forces one actual receipt. With
    both positions checked, the full sketch table is fixed. -/
theorem bothPositions (same : through (u false) (l false) (passAt 2) = through (u true) (l true) (passAt 2))
    (s : Bits 8) (seed : ∀ b, (l b)[passAt 1]?.join = some (List.ofFn s))
    (challenge : ∀ b, (l b)[passAt 3]?.join = some [b]) :
    ∀ b, (l b)[passAt 2]?.join = some (List.ofFn (Store.receipts (operands d) s).get) := by
  have opened (b) : ∃ (r : Bits 146) (time : Store.Clocks) (v : Bits 32), (l b)[passAt 2]?.join = some (List.ofFn r) ∧
      Store.checkPass (Store.audit (operands d)) time s r (fun _ => b) v = true := by
    obtain ⟨x,r,q,v,start,stop,arrival,_,hs,send,pos,_,h⟩ := (ok b).receipt
    have : x = s := sameBits hs (seed b)
    have : q = fun _ => b := sameBits pos (challenge b)
    subst x q
    exact ⟨r,_,v,send,h⟩
  obtain ⟨x,tx,vx,one,left⟩ := opened false
  obtain ⟨y,ty,vy,two,right⟩ := opened true
  have eq := (ok false).fixed (ok true) (replay false) (replay true) (by decide +kernel)
    (by with_unfolding_all rfl) same one two
  subst y
  have exactTable : x = (Store.receipts (operands d) s).get := Store.receipts_fixed (Store.audit (operands d)) s x
    (fun b => if b then ty else tx) (fun b => if b then vy else vx)
    (by intro b; cases b; exact left; exact right)
  rw [← exactTable]
  intro b
  cases b
  · exact one
  · exact two

end

/-- The declaration and SPOT intermediate precede the salted table.
    The offsets include replay framing, independent of hardware traffic. -/
theorem Checks.formedOffset (ok : Checks t m d) : offset m (workAt 2) = (2*192 + 2 + (2*16 + 2)) := by
  let rs := Program.numberedTurns direct "P" m
  have form : (rs.take (workAt 2)).flatMap Program.Turn.outgoing =
      ((rs[0]?).map Program.Turn.outgoing).getD [] ++
      (((rs[spotAt 2]?).map Program.Turn.outgoing).getD [] ++ []) := by
    with_unfolding_all rfl
  have sent {i : Nat} {xs : Message} (msg : m[i]?.join = some xs)
      (who : direct[i]?.map Round.party = some "P") :
      ((rs[i]?).map Program.Turn.outgoing) = some (Program.frame (some xs)) := by
    obtain ⟨_,h,v⟩ := Option.map_eq_some_iff.mp who
    exact transmitted t ok.played h v msg
  obtain ⟨_,_,_,_,_,_,mid,_⟩ := ok.intermediate
  unfold offset
  rw [form,sent ok.initial (by with_unfolding_all rfl),sent mid (by with_unfolding_all rfl)]
  simp only [Option.getD_some,List.length_append,List.length_nil,Program.frame_length,List.length_ofFn]

def formedBit (i : Fin 4) (b : Fin 8) : Fin 64 := ⟨i.val*16+b.val,by omega⟩

/-- The salt, the selected tile and the recorded computation may vary.
    Each bit of the selected formed product has a specified source. -/
theorem Checks.formed (ok : Checks t m d) (known : (fixtureObserve eval direct "P" "V" 0 P t).actual = some c)
    {salt : Bits 8} {q : Bits 2} {i : Fin 4} (s : m[workAt 1]?.join = some (List.ofFn salt))
    (choice : m[workAt 3]?.join = some (List.ofFn q)) (pick : batch.positions[(first q).val]? = some i) :
    Materialized (c.trace eval) (bits (Pearl.honest salt (byte ∘ operands d) i).1)
      (Program.replySource c.circuit (2*192 + 2 + (2*16 + 2)) ∘ formedBit i) := by
  obtain ⟨seed,x,a,j,hs,hx,ha,hj,eq,_⟩ := ok.product
  have : seed = salt := sameBits hs s
  have : a = q := sameBits ha choice
  subst seed a
  have : j = i := Option.some.inj (hj.symm.trans pick)
  subst j
  have actual := fixturePublished eval P t decisionIndex ok.played known (r := workAt 2)
    (by decide +kernel) (by with_unfolding_all rfl) hx
  change Materialized (c.trace eval) x (Program.replySource c.circuit (offset m (workAt 2))) at actual
  rw [ok.formedOffset] at actual
  have raw : bits (Pearl.honest salt (byte ∘ operands d) i).1 = x ∘ formedBit i := by
    rw [← eq]
    funext b
    exact unpack_byte (Rows.decode (w := 8) (r := 8) (Verity.word (n := 4) x i)).value b
  rw [raw]
  exact actual.project _

/-- Fix just the unrolling and tile across the comparison family. No
    claim about a tile that was never checked, or its cost. -/
theorem acrossInputs {W : Type} (E : W → Prop) (populated : ∃ w, E w)
    (C : CircuitDescription Op) (x : W → C.InputGate → Bool)
    (choices : W → List C.Gate) (inputs : W → RunInputs Input n)
    (history : W → History) (declared : W → Commitments) (salt : W → Bits 8) (i : Fin 4)
    (ok : ∀ w, E w → Checks (inputs w) (history w) (declared w))
    (known : ∀ w, E w → (fixtureObserve eval direct "P" "V" 0 P (inputs w)).actual = some ⟨C,x w,choices w⟩)
    (sampled : ∀ w, E w → (history w)[workAt 1]?.join = some (List.ofFn (salt w)) ∧
      ∃ q : Bits 2, (history w)[workAt 3]?.join = some (List.ofFn q) ∧ batch.positions[(first q).val]? = some i) :
    Matches (G := C.Gate) E (fun w => (Computation.mk C (x w) (choices w)).trace eval) (fun w => bits (Pearl.honest (salt w) (byte ∘ operands (declared w)) i).1)
      (fun _ => True) (fun _ => True) := by
  apply match_inputs (source := Program.replySource C (2*192 + 2 + (2*16 + 2)) ∘ formedBit i) (fun _ _ _ => trivial) populated
  intro w hw
  obtain ⟨s,q,pick,h⟩ := sampled w hw
  exact (ok w hw).formed (known w hw) s pick h

/-- Four inputs varying only bits 0 and 2 of the salt. -/
def tileSalts (w : Fin 4) : Bits 8 := fun i =>
  if i == 0 then w.val.testBit 0 else if i == 2 then w.val.testBit 1 else false

private def productBits (w : Fin 4) := bits (Pearl.honest (tileSalts w) (byte ∘ data) 0).1

private theorem separate : DistinctOn (fun _ => True) productBits [0,1,2,3,4] := by
  unfold DistinctOn
  decide +kernel

private theorem newBits : ∀ j ∈ ([0,1,2,3,4] : List (Fin 8)),
    ∀ i : Bool ⊕ Fin 8, ∃ w, Sum.elim id (tileSalts w) i ≠ productBits w j := by
  simp only [Sum.forall]
  decide +kernel

/-- On the reference operands vary two salt bits independently. If the
    only varying primary inputs are copies of salt bits, five distinct
    computed gates of the common unrolling are necessary. -/
theorem fiveGates (C : CircuitDescription Op) (x : Fin 4 → C.InputGate → Bool)
    (choices : Fin 4 → List C.Gate)
    (inputs : Fin 4 → RunInputs Input n) (history : Fin 4 → History) (declared : Fin 4 → Commitments)
    (ok : ∀ w, Checks (inputs w) (history w) (declared w))
    (known : ∀ w, (fixtureObserve eval direct "P" "V" 0 P (inputs w)).actual = some ⟨C,x w,choices w⟩)
    (operandsFixed : ∀ w, operands (declared w) = data)
    (sampled : ∀ w, (history w)[workAt 1]?.join = some (List.ofFn (tileSalts w)) ∧
      ∃ q : Bits 2, (history w)[workAt 3]?.join = some (List.ofFn q) ∧ batch.positions[(first q).val]? = some 0)
    (raw : ∀ g : C.InputGate, ∃ i : Bool ⊕ Fin 8, ∀ w, x w g = Sum.elim id (tileSalts w) i) :
    5 ≤ C.computedGates.length := by
  have all := acrossInputs (fun _ => True) ⟨0,trivial⟩ C x choices inputs history declared tileSalts 0
    (fun w _ => ok w) (fun w _ => known w) (fun w _ => sampled w)
  simp only [operandsFixed] at all
  have someBits : Matches (G := C.Gate) (fun _ => True) (fun w => (Computation.mk C (x w) (choices w)).trace eval) productBits (fun _ => True) (· ∈ [0,1,2,3,4]) :=
    fun j _ => all j trivial
  have computed := someBits.computed (C := C) (by
    intro j hj g hg
    obtain ⟨i,eq⟩ := raw ⟨g,hg⟩
    obtain ⟨w,ne⟩ := newBits j hj i
    refine ⟨w,trivial,?_⟩
    have value := (Computation.mk C (x w) (choices w)).trace_input eval ⟨g,hg⟩
    exact fun h => ne (((eq w).symm.trans value.symm).trans h))
  obtain ⟨r,len,unique,inside⟩ := computed.assign separate
  have sub : r.map Prod.fst ⊆ C.computedGates := by
    intro g hg
    obtain ⟨p,mem,rfl⟩ := List.mem_map.mp hg
    exact List.mem_filter.mpr ⟨List.mem_finRange _,(inside p mem).1⟩
  have eq : r.length = 5 := by simpa using congrArg List.length len
  simpa only [List.length_map,eq] using unique.length_le_of_subset sub

end Rounds.Examples.Matrix
