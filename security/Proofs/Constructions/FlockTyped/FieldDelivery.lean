module
public import Proofs.Constructions.FlockTyped.Network
public import constructions.FlockTyped.FieldMessages

/-! From a Flock phase to its field deliveries. A reply is decoded at
its last field, even when the next turn has no challenge fields. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds
variable {L E : Type}

/-- Read exactly the fields of the requested reply. The endpoint can
already have more sends pending at the end of this reply. -/
def readFields (encode : List E → Message) : List Nat → Nat → List (L × E) → Option Message
  | [],_,_ => none
  | n :: _,0,xs => if n ≤ xs.length then some (encode ((xs.take n).map Prod.snd)) else none
  | n :: ns,k+1,xs => readFields encode ns k (xs.drop n)

theorem readFields_prefix (v : L) (encode : List E → Message) (xs : List (List E))
    (i : Nat) (hi : i < xs.length) (more : List (L × E)) (future : List Nat) :
    readFields encode (xs.map List.length ++ future) i
      (((xs.take (i+1)).flatten.map (v,·)) ++ more) = (xs.map encode)[i]? := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    cases i with
    | zero =>
      simp only [List.map_cons,List.cons_append,List.take_succ_cons,List.take_zero,List.flatten_cons,List.flatten_nil,
        List.append_nil,readFields,List.getElem?_cons_zero]
      rw [ite_eq_left (by simp), List.take_left' (by simp), List.map_map]
      simp [Function.comp_def]
    | succ i =>
      simp only [List.map_cons,List.cons_append,List.take_succ_cons,List.flatten_cons,List.map_append,
        List.append_assoc,readFields,List.getElem?_cons_succ]
      rw [List.drop_left' (by simp)]
      exact ih i (Nat.lt_of_succ_lt_succ hi)

/-- Exact slice at a public offset. Neither payloads nor sender labels
can change a frame boundary. -/
theorem readFields_at (encode : List E → Message) (pre : List Nat) (n : Nat)
    (ns : List Nat) (xs : List (L × E)) :
    readFields encode (pre ++ n :: ns) pre.length xs =
      if n ≤ xs.length - pre.sum then
        some (encode (((xs.drop pre.sum).take n).map Prod.snd)) else none := by
  induction pre generalizing xs with
  | nil => simp [readFields]
  | cons k pre ih =>
    rw [List.cons_append, List.length_cons, readFields, ih, List.sum_cons, List.length_drop,
      Nat.sub_sub, List.drop_drop]

/-- A reply is missing precisely when too few symbols are available at
its offset. This test precedes any decoding of the payload. -/
theorem readFields_missing (encode : List E → Message) (pre : List Nat) (n : Nat)
    (ns : List Nat) (xs : List (L × E)) :
    readFields encode (pre ++ n :: ns) pre.length xs = none ↔ xs.length - pre.sum < n := by
  rw [readFields_at]
  split <;> simp_all

section bits
variable [DecidableEq L] (p v : L) (ne : p ≠ v)
include ne

/-- A fixed list of bit lengths handles mixed payloads, including digests,
field elements and paths. Only the lengths are fixed. The contents can be arbitrary. -/
theorem bits_framed (ts : List Move) (ms ds : List Message) (future : List Nat)
    (hm : ms.length = sendCount ts) (hd : drawCount ts ≤ ds.length) :
    Framed p ts ms ds (List.flatMap id) (readFields id (ms.map List.length ++ future))
      (packets p v id id ts ms (ds.take (drawCount ts))) := by
  have count : (ds.take (drawCount ts)).length = drawCount ts := by simp [hd]
  have frame := packets_framed p v ne id id ts ms _ (readFields id (ms.map List.length ++ future)) hm count
    (by
      intro i hi more
      simpa using readFields_prefix v id ms i hi more future)
  intro a b h
  have le : drawCount a ≤ drawCount ts := by rw [h,drawCount_append]; omega
  simpa only [List.take_take,Nat.min_eq_left le] using frame a b h

variable {R : Type} {A : L → Type} {net rest : ∀ l, Endpoint L Bool (A l)}
  {senders : List L} {allow : Delivery L Bool → Bool} {ms ds : List Message}

/-- The reader consumes the same bit lengths across all invocations.
Malformed message contents are left to the ordinary response parser. -/
theorem Records.bits {ts : List Move} (sizes : List Nat) (shape : ms.map List.length = sizes)
    (ran : executePrefix net senders allow = (packets p v id id ts ms ds,rest))
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits)
    (reader : Replies R) :
    Records (A := A) p ts (List.flatMap id) (readFields id sizes) reader (net p) ds (reader.all ms) := by
  refine ⟨net,rest,senders,allow,_,ms,ts,rfl,ran,?_,hm,sized,.inl ⟨rfl,hd,rfl⟩⟩
  simpa only [shape,List.append_nil,← hd,List.take_length] using bits_framed p v ne ts ms ds [] hm (Nat.le_of_eq hd.symm)

/-- Stop just before the incomplete reply. Count even the bits the prover
can still send without another challenge. No later challenge is supplied. -/
theorem Records.short {pre : List Move} (suffix : List Move) (sizes : List Nat)
    (n : Nat) (ns : List Nat) (shape : ms.map List.length ++ n :: ns = sizes)
    (ran : executePrefix net senders allow = (packets p v id id pre ms (ds.take (drawCount pre)),rest))
    (hm : ms.length = sendCount pre) (hd : drawCount pre ≤ ds.length)
    (sized : ∀ a b bits, pre = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits)
    (short : (repliesTo (rest p) []).length < n) (reader : Replies R) :
    Records (A := A) p (pre ++ .send :: suffix) (List.flatMap id) (readFields id sizes)
      reader (net p) ds none := by
  subst sizes
  obtain ⟨ins,out⟩ := packets_io p v ne id id pre ms (ds.take (drawCount pre)) hm (by simp [hd])
  refine ⟨net,rest,senders,allow,_,ms,pre,rfl,ran,bits_framed p v ne pre ms ds _ hm hd,hm,sized,
    .inr ⟨suffix,rfl,hd,ins,?_,rfl⟩⟩
  rw [out,← hm,List.flatMap_id]
  rw [← List.length_map (f := List.length), readFields_missing,
    List.length_append, List.length_map, List.length_flatten]
  rwa [Nat.add_sub_cancel_left]

end bits

def pack (c : Codec E) (xs : List E) : Message := xs.flatMap c.encode

def unpack (c : Codec E) (bits : Nat) (m : Message) : List E :=
  ((Format.count (Format.fixed c bits) (m.length / bits)).codec.decode m).getD []

theorem unpack_pack (c : Codec E) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    (xs : List E) : unpack c bits (pack c xs) = xs := by
  have aux : (pack c xs).length = xs.length * bits ∧
      Format.readCount (Format.fixed c bits) xs.length (pack c xs) = some (xs,[]) := by
    induction xs with
    | nil => exact ⟨by simp [pack],rfl⟩
    | cons x xs ih =>
      rw [show pack c (x::xs) = c.encode x ++ pack c xs from rfl]
      constructor
      · rw [List.length_append,width,ih.1,List.length_cons,Nat.succ_mul,Nat.add_comm]
      · have one : (Format.fixed c bits).read (c.encode x ++ pack c xs) =
            some (x,pack c xs) := by
          simp only [Format.fixed_read,ite_eq_left (show bits ≤ (c.encode x ++ pack c xs).length by
            rw [List.length_append,width]; omega),List.take_left' (width x),List.drop_left' (width x),back]
          rfl
        simp only [List.length_cons,Format.readCount,one,Option.bind_some,ih.2]
        rfl
  simp only [unpack,Format.count,Format.codec,aux.1,Nat.mul_div_cancel _ pos,aux.2]
  rfl


theorem fields_framed [DecidableEq L] (p v : L) (ne : p ≠ v)
    (c : Codec E) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    (ts : List Move) (ms ds : List (List E))
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts) :
    Framed p ts (ms.map (pack c)) (ds.map (pack c)) (List.flatMap (unpack c bits))
      (readFields (pack c) (ms.map List.length))
      (packets p v (unpack c bits) (unpack c bits) ts (ms.map (pack c)) (ds.map (pack c))) := by
  refine packets_framed p v ne _ _ _ _ _ _ (by simpa using hm) (by simpa using hd) ?_
  intro i hi more
  rw [List.length_map] at hi
  rw [← List.map_take,List.flatMap_map]
  have eq : (fun x => unpack c bits (pack c x)) = id := funext (unpack_pack c bits pos width back)
  rw [eq,List.flatMap_id]
  simpa only [List.append_nil] using readFields_prefix v (pack c) ms i hi more []

theorem pack_vector (c : Codec E) (bits n : Nat) (f : Fin n → E) :
    (Format.vector (Format.number c bits) n).write f = pack c (List.ofFn f) := by
  induction n with
  | zero => simp [Format.vector,Format.writeVector,pack]
  | succ n ih =>
    simp only [Format.vector] at ih ⊢
    rw [Format.writeVector,ih,List.ofFn_succ]
    rfl

theorem phase_rounds {R C : Type} (n : Nat) (f : Format R) (bits : Nat) (g : Format C)
    (r : Fin n → R) (c : Fin n → C) :
    let ph := Phase.rounds n f bits g
    ph.messages r = List.ofFn (fun i => f.write (r i)) ∧
    ph.draws c = List.ofFn (fun i => g.write (c i)) := by
  simp only [Phase.rounds,Phase.messages,Phase.draws,List.append_nil,List.nil_append]
  exact ⟨Phase.flatten_ofFn_single _,Phase.flatten_ofFn_single _⟩

variable (c : Codec E) (bits : Nat) (pos : 0 < bits)
  (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)

def fieldLog (ts : List Move) (ms ds : List (List E)) :=
  packets Linear.prover Linear.verifier (unpack c bits) (unpack c bits) ts (ms.map (pack c)) (ds.map (pack c))

include pos width back in
theorem field_send (ts : List Move) (ms ds : List (List E)) (m : List E) :
    fieldLog c bits (.send :: ts) (m :: ms) ds =
      m.map (fun x => ⟨Linear.prover,Linear.verifier,x⟩) ++ fieldLog c bits ts ms ds := by
  change (unpack c bits (pack c m)).map _ ++ fieldLog c bits ts ms ds = _
  rw [unpack_pack c bits pos width back]

include pos width back in
theorem field_draw (ts : List Move) (ms ds : List (List E)) (d : List E) (w : Nat) :
    fieldLog c bits (.draw w :: ts) ms (d :: ds) =
      d.map (fun x => ⟨Linear.verifier,Linear.prover,x⟩) ++ fieldLog c bits ts ms ds := by
  change (unpack c bits (pack c d)).map _ ++ fieldLog c bits ts ms ds = _
  rw [unpack_pack c bits pos width back]

include pos width back in
theorem field_rounds {n : Nat} (w : Nat) (q r : Fin n → List E)
    (ts : List Move) (ms ds : List (List E)) :
    fieldLog c bits (rounds n w ++ ts) (List.ofFn q ++ ms) (List.ofFn r ++ ds) =
      (List.finRange n).flatMap (fun i =>
        (q i).map (fun x => ⟨Linear.prover,Linear.verifier,x⟩) ++
        (r i).map (fun x => ⟨Linear.verifier,Linear.prover,x⟩)) ++ fieldLog c bits ts ms ds := by
  induction n with
  | zero => simp [rounds]
  | succ n ih =>
    rw [rounds_succ,List.ofFn_succ,List.ofFn_succ]
    simp only [List.cons_append]
    rw [field_send c bits pos width back,field_draw c bits pos width back,ih,List.finRange_succ]
    simp [List.flatMap_map,List.append_assoc]

/-- A phase sends these public numbers of field elements in its replies.
Its typed messages and challenges encode the delivered fields in order. -/
def FieldTrace {R C : Type} (phase : Phase R C) (r : R) (ch : C) (sizes : List Nat)
    (log : List (Delivery Nat E)) : Prop :=
  ∃ ms ds : List (List E), ms.length = sendCount phase.turns ∧ ds.length = drawCount phase.turns ∧
    ms.map List.length = sizes ∧ ms.map (pack c) = phase.messages r ∧ ds.map (pack c) = phase.draws ch ∧
    fieldLog c bits phase.turns ms ds = log

theorem FieldTrace.append {R C R' C' : Type} {a : Phase R C} {b : Phase R' C'}
    {r : R} {s : R'} {x : C} {y : C'} {ns ks : List Nat} {t u : List (Delivery Nat E)}
    (left : FieldTrace c bits a r x ns t) (right : FieldTrace c bits b s y ks u) :
    FieldTrace c bits (a.append b) (r,s) (x,y) (ns ++ ks) (t ++ u) := by
  obtain ⟨ms,ds,hm,hd,rfl,ma,da,rfl⟩ := left
  obtain ⟨rs,es,hr,he,rfl,mb,db,rfl⟩ := right
  refine ⟨ms ++ rs,ds ++ es,?_,?_,List.map_append,?_,?_,?_⟩
  · rw [List.length_append,hm,hr,Phase.turns_append,sendCount_append]
  · rw [List.length_append,hd,he,Phase.turns_append,drawCount_append]
  · rw [List.map_append,ma,mb]; rfl
  · rw [List.map_append,da,db]; rfl
  · unfold fieldLog
    rw [Phase.turns_append,List.map_append,List.map_append]
    exact packets_append _ _ _ _ _ _ _ _ _ _ (by simpa using hm) (by simpa using hd)

include pos width back
theorem FieldTrace.framed {R C : Type} {phase : Phase R C} {r : R} {ch : C} {sizes : List Nat}
    {log : List (Delivery Nat E)} (trace : FieldTrace c bits phase r ch sizes log) :
    Framed Linear.prover phase.turns (phase.messages r) (phase.draws ch) (List.flatMap (unpack c bits))
      (readFields (pack c) sizes) log := by
  obtain ⟨ms,ds,hm,hd,rfl,msgs,draws,rfl⟩ := trace
  rw [← msgs,← draws]
  exact fields_framed _ _ (by decide) c bits pos width back _ _ _ hm hd

theorem lincheck_trace (S : Constraints) (r : LincheckResponse E S) (ch : LincheckCoins E S) :
    FieldTrace c bits (lincheckPhase c bits S) r ch
      (List.replicate (S.kLog-6) 2 ++ [64])
      (Linear.transcript (S.kLog-6) ch.rounds r.rounds r.row ch.α ch.β ch.last) := by
  let n := S.kLog-6
  let f := Format.number c bits
  let qs := List.ofFn fun i => [(r.rounds i).1,(r.rounds i).2]
  let rs := List.ofFn fun i => [ch.rounds i]
  have ts : (lincheckPhase c bits S).turns =
      .draw bits :: .draw bits :: (rounds n bits ++ [.send,.draw bits]) := rfl
  refine ⟨qs ++ [List.ofFn r.row], [ch.α] :: [ch.β] :: (rs ++ [[ch.last]]),?_,?_,?_,?_,?_,?_⟩
  · rw [ts,sendCount_draw,sendCount_draw,sendCount_append,sendCount_rounds n bits]
    simp only [qs,List.length_append,List.length_ofFn,List.length_singleton]
    rfl
  · rw [ts,drawCount_draw,drawCount_draw,drawCount_append,drawCount_rounds n bits]
    simp only [rs,List.length_cons,List.length_append,List.length_ofFn,List.length_nil]
    rfl
  · simp [qs,List.map_ofFn,Function.comp_def]
    apply List.ext_getElem <;> simp
  · have h := (phase_rounds n (f.pair f) bits f r.rounds ch.rounds).1
    change _ = (Phase.rounds n (f.pair f) bits f).messages r.rounds ++ [(Format.vector f 64).write r.row]
    rw [h,List.map_append,List.map_singleton,pack_vector]
    simp only [qs,List.map_ofFn,Function.comp_def,pack,List.flatMap_cons,List.flatMap_nil,List.append_nil]
    rfl
  · have h := (phase_rounds n (f.pair f) bits f r.rounds ch.rounds).2
    change _ = c.encode ch.α :: c.encode ch.β ::
      ((Phase.rounds n (f.pair f) bits f).draws ch.rounds ++ [c.encode ch.last])
    rw [h]
    simp [rs,List.map_ofFn,Function.comp_def,pack,Format.number,Format.fixed,f]
    rfl
  · rw [ts,field_draw c bits pos width back,field_draw c bits pos width back,
      field_rounds c bits pos width back,field_send c bits pos width back,field_draw c bits pos width back]
    simp only [List.map_cons,List.map_nil,List.cons_append,List.nil_append,Linear.transcript,
      Linear.conversation,Linear.exchange,List.append_assoc]
    rfl

theorem zero_trace (S : Constraints) (r : ZerocheckResponse E S) (ch : ZerocheckCoins E S) :
    FieldTrace c bits (zerocheckPhase c bits S) r ch
      (128 :: (List.replicate (S.m-6) 2 ++ [2])) (zeroLog S r ch) := by
  let n := S.m-6
  let f := Format.number c bits
  let qs := List.ofFn fun i => [(r.rounds i).1,(r.rounds i).2]
  let rs := List.ofFn fun i => [ch.ρ i]
  have ts : (zerocheckPhase c bits S).turns =
      .draw ((S.m-13)*bits) :: .send :: .draw bits :: (rounds n bits ++ [.send]) := rfl
  refine ⟨(List.ofFn r.rowAB ++ List.ofFn r.rowC) :: (qs ++ [[r.a,r.b]]),
    List.ofFn ch.outer :: [ch.z] :: (rs ++ []),?_,?_,?_,?_,?_,?_⟩
  · rw [ts,sendCount_draw,sendCount_send,sendCount_draw,sendCount_append,sendCount_rounds n bits]
    simp only [qs,List.length_append,List.length_ofFn,List.length_cons]
    rfl
  · rw [ts,drawCount_draw,drawCount_send,drawCount_draw,drawCount_append,drawCount_rounds n bits]
    simp only [rs,List.length_cons,List.length_append,List.length_ofFn,List.length_nil]
    rfl
  · simp [qs,List.map_ofFn,Function.comp_def]
    apply List.ext_getElem <;> simp
  · have h := (phase_rounds n (f.pair f) bits f r.rounds ch.ρ).1
    change _ = ((Format.vector f 64).write r.rowAB ++ (Format.vector f 64).write r.rowC) ::
      ((Phase.rounds n (f.pair f) bits f).messages r.rounds ++ [c.encode r.a ++ c.encode r.b])
    rw [h,pack_vector,pack_vector]
    simp only [qs,List.map_append,List.map_ofFn,Function.comp_def,pack,List.flatMap_append,
      List.flatMap_cons,List.flatMap_nil,List.append_nil,List.map_cons,List.map_nil]
    rfl
  · have h := (phase_rounds n (f.pair f) bits f r.rounds ch.ρ).2
    change _ = (Format.vector f _).write ch.outer :: c.encode ch.z ::
      ((Phase.rounds n (f.pair f) bits f).draws ch.ρ ++ [])
    rw [h,pack_vector]
    simp [rs,List.map_ofFn,Function.comp_def,pack,Format.number,Format.fixed,f]
    rfl
  · rw [ts,field_draw c bits pos width back,field_send c bits pos width back,
      field_draw c bits pos width back,field_rounds c bits pos width back,field_send c bits pos width back]
    simp only [List.map_cons,List.map_nil,List.cons_append,List.nil_append,zeroLog,
      Linear.conversation,Linear.exchange,List.append_assoc]
    rfl

theorem switch_trace (S : Constraints) (r : RingSwitchResponse E S) (ch : RingSwitchCoins E S) :
    FieldTrace c bits (ringSwitchPhase c bits S) r ch
      (List.replicate S.claims 128) (switchLog S r ch) := by
  let n := S.claims
  let f := Format.number c bits
  let qs := List.ofFn fun i => List.ofFn (r.slices i)
  let rs := List.ofFn fun i => List.ofFn (ch.points i)
  have ts : (ringSwitchPhase c bits S).turns =
      rounds n (7*bits) ++ [.draw (n*bits)] := rfl
  refine ⟨qs ++ [],rs ++ [List.ofFn ch.batch],?_,?_,?_,?_,?_,?_⟩
  · rw [ts,sendCount_append,sendCount_rounds n _]
    simp only [qs,List.length_append,List.length_ofFn,List.length_nil]
    rfl
  · rw [ts,drawCount_append,drawCount_rounds n _]
    simp only [rs,List.length_append,List.length_ofFn,List.length_singleton]
    rfl
  · simp only [qs,List.append_nil,List.map_ofFn,Function.comp_def,List.length_ofFn]
    apply List.ext_getElem <;> simp
  · have h := (phase_rounds n (Format.vector f 128) (7*bits) (Format.vector f 7) r.slices ch.points).1
    change _ = (Phase.rounds n (Format.vector f 128) (7*bits) (Format.vector f 7)).messages r.slices ++ []
    rw [h]
    simp only [qs,List.append_nil,List.map_ofFn,Function.comp_def,f,pack_vector]
    rfl
  · have h := (phase_rounds n (Format.vector f 128) (7*bits) (Format.vector f 7) r.slices ch.points).2
    change _ = (Phase.rounds n (Format.vector f 128) (7*bits) (Format.vector f 7)).draws ch.points ++
      [(Format.vector f n).write ch.batch]
    rw [h]
    simp only [rs,List.map_append,List.map_singleton,List.map_ofFn,Function.comp_def,f,pack_vector]
    rfl
  · rw [ts,field_rounds c bits pos width back,field_draw c bits pos width back]
    simp only [switchLog,List.append_nil,show fieldLog c bits [] [] [] = [] from rfl]
    rfl

/-- Numbers of prover fields per reply, in order. -/
def frontLengths (S : Constraints) : List Nat :=
  (128 :: (List.replicate (S.m-6) 2 ++ [2])) ++
    ((List.replicate (S.kLog-6) 2 ++ [64]) ++ List.replicate S.claims 128)

/-- The three projected delivery lists in protocol order. -/
def frontLog (S : Constraints)
    (z : ZerocheckResponse E S) (l : LincheckResponse E S) (s : RingSwitchResponse E S)
    (x : ZerocheckCoins E S) (y : LincheckCoins E S) (w : RingSwitchCoins E S) :=
  zeroLog S z x ++ (Linear.transcript (S.kLog-6) y.rounds l.rounds l.row y.α y.β y.last ++
    switchLog S s w)

/-- All three field phases, including the transitions between them.
The widths depend only on the public constraints. -/
theorem front_trace (S : Constraints)
    (z : ZerocheckResponse E S) (l : LincheckResponse E S) (s : RingSwitchResponse E S)
    (x : ZerocheckCoins E S) (y : LincheckCoins E S) (w : RingSwitchCoins E S) :
    let front := frontPhase c bits S
    let sizes := frontLengths S
    FieldTrace c bits front (z,l,s) (x,y,w) sizes
      (frontLog S z l s x y w) := by
  exact (FieldTrace.append c bits (zero_trace c bits pos width back S z x)
      (FieldTrace.append c bits (lincheck_trace c bits pos width back S l y)
        (switch_trace c bits pos width back S s w)))

end Constructions.FlockTyped.Network
