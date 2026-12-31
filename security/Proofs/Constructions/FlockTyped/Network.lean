module

public import Proofs.Constructions.FlockTyped.HonestRun
public import security.Proofs.Rendezvous
public import security.Definitions.Argument

/-! Replay the replies of a fixed endpoint as one prover across all
challenge streams. A send can occupy several consecutive deliveries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds Rounds.Execution Common

namespace Network
variable {L V α : Type}

/-- Read the next reply using just the challenges already delivered.
Neither the log nor later challenges are arguments of the prover. -/
def asProver (ts : List Move) (p : Endpoint L V α) (inputs : List Message → List V)
    (read : Nat → List (L × V) → Option Message) : Strategy :=
  Strategy.turns fun k xs => read k (repliesTo p (inputs (split ts xs.tail).2))

/-- At the end of each prover turn, exactly the earlier challenges have
arrived, and the completed sends suffice to read this reply even if the
endpoint can immediately send more. -/
def Framed [DecidableEq L] (l : L) (ts : List Move) (ms ds : List Message)
    (inputs : List Message → List V) (read : Nat → List (L × V) → Option Message)
    (log : List (Delivery L V)) : Prop :=
  ∀ a b, ts = a ++ .send :: b →
    ∃ t u, log = t ++ u ∧ receivedBy l t = inputs (ds.take (drawCount a)) ∧
      ∀ more, read (sendCount a) (sentBy l t ++ more) = ms[sendCount a]?

private theorem answer [DecidableEq L] {A : L → Type} {net rest : ∀ l, Endpoint L V (A l)}
    {senders : List L} {allow : Delivery L V → Bool} {log : List (Delivery L V)}
    {l : L} {ts : List Move} {ms ds : List Message}
    {inputs : List Message → List V} {read : Nat → List (L × V) → Option Message}
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Framed l ts ms ds inputs read log)
    (hm : ms.length = sendCount ts) (hd : drawCount ts ≤ ds.length)
    (suffix : List Move) :
    ∀ a b, ts = a ++ .send :: b →
      read (sendCount a) (repliesTo (net l) (inputs (split (ts ++ suffix) (weave a ms ds)).2)) =
        ms[sendCount a]? := by
  intro a b eq
  obtain ⟨t,u,logeq,ins,out⟩ := frame a b eq
  rw [logeq] at ran
  obtain ⟨more,h⟩ := repliesTo_before ran l
  have splitAt := split_weave_prefix a ((.send :: b) ++ suffix) ms ds
    (by rw [hm,eq,sendCount_append,sendCount_send]; omega)
    (by rw [eq,drawCount_append] at hd; omega)
  rw [← List.append_assoc,← eq] at splitAt
  simp only [splitAt,← ins,← h,out]

/-- For any completed run, a single prover reproduces every response,
including across phase boundaries. Only the schedule and framing are
assumptions on the trace. No honest prover computation is used. -/
theorem messages [DecidableEq L] {A : L → Type} {net rest : ∀ l, Endpoint L V (A l)}
    {senders : List L} {allow : Delivery L V → Bool} {log : List (Delivery L V)}
    {l : L} {ts : List Move} {ms ds : List Message}
    {inputs : List Message → List V} {read : Nat → List (L × V) → Option Message}
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Framed l ts ms ds inputs read log)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) :
    chainMessages ts (asProver ts (net l) inputs read) ds = (weave ts ms ds).map some := by
  refine (chain_weave (fun k xs => read k (repliesTo (net l) (inputs (split ts xs.tail).2)))
    ts ms ds (Nat.le_of_eq hm.symm) (Nat.le_of_eq hd.symm) ?_ sized ts [] [] rfl
    (by simp [said,weave]) (by simp [Execution.delivered]; rfl)).1
  simpa only [List.append_nil,List.tail_cons] using answer ran frame hm (Nat.le_of_eq hd.symm) []

/-- At message granularity each successful rendezvous carries one entire
reply or challenge. Only its direction is supplied by the schedule. -/
def grouped (ts : List Move) (ms ds : List Message) : List (Delivery Party Message) :=
  List.zipWith (fun t x => match t with
    | .send => ⟨prover,verifier,x⟩
    | .draw _ => ⟨verifier,prover,x⟩) ts (weave ts ms ds)

def nthReply (i : Nat) (ys : List (Party × Message)) := ys[i]?.map Prod.snd

/-- Split each message into its deliveries. Both directions can use
variable lengths. The verifier and prover need not use the same codec. -/
def packets (p v : L) (reply challenge : Message → List V)
    (ts : List Move) (ms ds : List Message) :=
  (grouped ts ms ds).flatMap fun e =>
    if e.src = prover then (reply e.value).map fun x => (⟨p,v,x⟩ : Delivery L V)
    else (challenge e.value).map fun x => ⟨v,p,x⟩

theorem grouped_append (a b : List Move) (ms ds ns es : List Message)
    (hm : ms.length = sendCount a) (hd : ds.length = drawCount a) :
    grouped (a ++ b) (ms ++ ns) (ds ++ es) = grouped a ms ds ++ grouped b ns es := by
  induction a generalizing ms ds with
  | nil =>
    simp [sendCount,drawCount] at hm hd
    subst ms ds
    rfl
  | cons t a ih =>
    cases t with
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        exact congrArg (List.cons (⟨prover,verifier,m⟩ : Delivery Party Message)) (ih ms ds (Nat.succ.inj hm) hd)
    | draw bits =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        exact congrArg (List.cons (⟨verifier,prover,d⟩ : Delivery Party Message)) (ih ms ds hm (Nat.succ.inj hd))

/-- Prove the delivery order one phase at a time. Adjacent phases may
end and start with sends by the same party. -/
theorem packets_append (p v : L) (reply challenge : Message → List V)
    (a b : List Move) (ms ds ns es : List Message)
    (hm : ms.length = sendCount a) (hd : ds.length = drawCount a) :
    packets p v reply challenge (a ++ b) (ms ++ ns) (ds ++ es) =
      packets p v reply challenge a ms ds ++ packets p v reply challenge b ns es := by
  unfold packets
  rw [grouped_append _ _ _ _ _ _ hm hd,List.flatMap_append]

/-- A complete segment of a two-party exchange supplies exactly the two
streams of payloads, in order, including empty messages. -/
theorem packets_io [DecidableEq L] (p v : L) (ne : p ≠ v) (reply challenge : Message → List V)
    (a : List Move) (ms ds : List Message)
    (hm : ms.length = sendCount a) (hd : ds.length = drawCount a) :
    receivedBy p (packets p v reply challenge a ms ds) = ds.flatMap challenge ∧
    sentBy p (packets p v reply challenge a ms ds) = (ms.flatMap reply).map (v,·) := by
  have no (xs : List V) : (xs.filterMap fun _ => (none : Option V)) = [] := by simp
  have no' (xs : List V) : (xs.filterMap fun _ => (none : Option (L × V))) = [] := by simp
  induction a generalizing ms ds with
  | nil =>
    simp [sendCount,drawCount] at hm hd
    subst ms ds
    exact ⟨rfl,rfl⟩
  | cons t a ih =>
    cases t with
    | send =>
      rw [sendCount_send] at hm
      rw [drawCount_send] at hd
      cases ms with
      | nil => simp at hm
      | cons m ms =>
        obtain ⟨ins,out⟩ := ih ms ds (Nat.succ.inj hm) hd
        simp only [packets,grouped,weave,List.zipWith_cons_cons,List.flatMap_cons] at ins out ⊢
        constructor
        · rw [← ins]
          simp [receivedBy,List.filterMap_append,List.filterMap_map,Function.comp_def,ne,no]
        · rw [List.map_append,← out]
          simp [sentBy,List.filterMap_append,List.filterMap_map,Function.comp_def]
    | draw bits =>
      rw [sendCount_draw] at hm
      rw [drawCount_draw] at hd
      cases ds with
      | nil => simp at hd
      | cons d ds =>
        obtain ⟨ins,out⟩ := ih ms ds hm (Nat.succ.inj hd)
        simp only [packets,grouped,weave,List.zipWith_cons_cons,List.flatMap_cons] at ins out ⊢
        constructor
        · rw [← ins]
          simp [receivedBy,List.filterMap_append,List.filterMap_map,Function.comp_def,verifier,prover]
        · rw [← out]
          simp [sentBy,List.filterMap_append,List.filterMap_map,Function.comp_def,verifier,prover,ne,no']

private theorem packet_prefix [DecidableEq L] (p v : L) (ne : p ≠ v) (reply challenge : Message → List V)
    (a b : List Move) (ms ds : List Message)
    (hm : ms.length = sendCount (a ++ b)) (hd : ds.length = drawCount (a ++ b)) :
    ∃ t u, packets p v reply challenge (a ++ b) ms ds = t ++ u ∧
      receivedBy p t = (ds.take (drawCount a)).flatMap challenge ∧
      sentBy p t = ((ms.take (sendCount a)).flatMap reply).map (v,·) := by
  have hm' : (ms.take (sendCount a)).length = sendCount a := by
    rw [List.length_take,hm,sendCount_append,Nat.min_eq_left (by omega)]
  have hd' : (ds.take (drawCount a)).length = drawCount a := by
    rw [List.length_take,hd,drawCount_append,Nat.min_eq_left (by omega)]
  have h := packets_append p v reply challenge a b _ _ (ms.drop (sendCount a)) (ds.drop (drawCount a)) hm' hd'
  rw [List.take_append_drop,List.take_append_drop] at h
  exact ⟨_,_,h,packets_io p v ne reply challenge a _ _ hm' hd'⟩

/-- A reader that can decode each reply as soon as all of its ports
arrive gives the framing law. No bounds on packet lengths are required. -/
theorem packets_framed [DecidableEq L] (p v : L) (ne : p ≠ v) (reply challenge : Message → List V)
    (ts : List Move) (ms ds : List Message) (read : Nat → List (L × V) → Option Message)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (decode : ∀ i < ms.length, ∀ more,
      read i ((((ms.take (i+1)).flatMap reply).map (v,·)) ++ more) = ms[i]?) :
    Framed p ts ms ds (List.flatMap challenge) read (packets p v reply challenge ts ms ds) := by
  intro a b eq
  have lt : sendCount a < ms.length := by rw [hm,eq,sendCount_append,sendCount_send]; omega
  rw [show ts = (a ++ [.send]) ++ b by simp [eq]] at hm hd ⊢
  obtain ⟨t,u,h,ins,out⟩ := packet_prefix p v ne reply challenge (a ++ [.send]) b ms ds hm hd
  simp only [drawCount_append,drawCount_send,sendCount_append,sendCount_send,
    show sendCount [] = 0 from rfl,show drawCount [] = 0 from rfl,Nat.add_zero] at ins out
  refine ⟨t,u,h,ins,?_⟩
  rw [out]
  exact decode _ lt

private theorem singletons (ts : List Move) (ms ds : List Message) :
    packets prover verifier (fun m => [m]) (fun m => [m]) ts ms ds = grouped ts ms ds := by
  induction ts generalizing ms ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      cases ms with
      | nil => rfl
      | cons m ms => exact congrArg (List.cons (⟨prover,verifier,m⟩ : Delivery Party Message)) (ih ms ds)
    | draw b =>
      cases ds with
      | nil => rfl
      | cons d ds => exact congrArg (List.cons (⟨verifier,prover,d⟩ : Delivery Party Message)) (ih ms ds)

theorem grouped_framed (ts : List Move) (ms ds : List Message)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts) :
    Framed prover ts ms ds id nthReply (grouped ts ms ds) := by
  have one : List.flatMap (fun m : Message => [m]) = id := by funext xs; simp
  rw [← singletons,← one]
  refine packets_framed _ _ (by decide) _ _ _ _ _ _ hm hd ?_
  intro i hi more
  rw [one,id_eq,nthReply,List.getElem?_append_left (by simp; omega)]
  simp [List.getElem?_eq_getElem hi]

/-- If the endpoint cannot supply its next reply from the challenges
already received, the typed conversation has a missing message too.
A scheduler refusing a ready send does not imply this premise. -/
theorem stopped [DecidableEq L] {A : L → Type} {net rest : ∀ l, Endpoint L V (A l)}
    {senders : List L} {allow : Delivery L V → Bool} {log : List (Delivery L V)}
    {l : L} {ts : List Move} {ms ds : List Message}
    {inputs : List Message → List V} {read : Nat → List (L × V) → Option Message}
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Framed l ts ms ds inputs read log)
    (hm : ms.length = sendCount ts) (hd : drawCount ts ≤ ds.length)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits)
    (seen : receivedBy l log = inputs (ds.take (drawCount ts)))
    (missing : read (sendCount ts) (sentBy l log ++ repliesTo (rest l) []) = none)
    (suffix : List Move) :
    let all := ts ++ .send :: suffix
    (chainMessages all (asProver all (net l) inputs read) ds).mapM id = none := by
  intro all
  let f := fun (k : Nat) (xs : List Message) =>
    read k (repliesTo (net l) (inputs (split all xs.tail).2))
  have refuse : f (sendCount ts) ([] :: weave ts ms ds) = none := by
    have h := repliesTo_prefix ran l []
    rw [List.append_nil] at h
    unfold f all
    rw [List.tail_cons,split_weave_prefix ts _ ms ds (Nat.le_of_eq hm.symm) hd,← seen,h,missing]
  have miss := chain_stop f ms ds ts suffix (Nat.le_of_eq hm.symm) hd
    (answer ran frame hm hd _) sized refuse
  change (chainMessages (ts ++ .send :: suffix) (Strategy.turns f) ds).mapM id = none
  cases h : (chainMessages (ts ++ .send :: suffix) (Strategy.turns f) ds).mapM id with
  | none => rfl
  | some xs => rw [eq_map_some h] at miss; simp at miss

/-- Evidence for one invocation, including an extractor rerun. The same
endpoint p must start each invocation. Peers, schedules and permissions may
vary. A failed parse and a missing reply both return none. -/
def Records [DecidableEq L] {R : Type} {A : L → Type} (l : L) (ts : List Move)
    (inputs : List Message → List V) (read : Nat → List (L × V) → Option Message)
    (reader : Replies R) (p : Endpoint L V (A l)) (ds : List Message) (result : Option R) : Prop :=
  ∃ (net rest : ∀ i, Endpoint L V (A i)) (senders : List L) (allow : Delivery L V → Bool)
      (log : List (Delivery L V)) (ms : List Message) (pre : List Move),
    net l = p ∧ executePrefix net senders allow = (log,rest) ∧
    Framed l pre ms ds inputs read log ∧ ms.length = sendCount pre ∧
    (∀ a b bits, pre = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) ∧
    ((ts = pre ∧ ds.length = drawCount pre ∧ reader.all ms = result) ∨
     (∃ suffix, ts = pre ++ .send :: suffix ∧ drawCount pre ≤ ds.length ∧
       receivedBy l log = inputs (ds.take (drawCount pre)) ∧
       read (sendCount pre) (sentBy l log ++ repliesTo (rest l) []) = none ∧ result = none))

theorem Records.replay [DecidableEq L] {R : Type} {A : L → Type} {l : L} {ts : List Move}
    {inputs : List Message → List V} {read : Nat → List (L × V) → Option Message}
    {reader : Replies R} {p : Endpoint L V (A l)} {ds : List Message} {result : Option R}
    (run : Records (A := A) l ts inputs read reader p ds result) :
    ((chainMessages ts (asProver ts p inputs read) ds).mapM id).bind
      (fun xs => reader.all (split ts xs).1) = result := by
  obtain ⟨net,rest,senders,allow,log,ms,pre,rfl,ran,fr,hm,sized,finish⟩ := run
  rcases finish with ⟨rfl,hd,eq⟩ | ⟨suffix,rfl,hd,seen,missing,rfl⟩
  · rw [messages ran fr hm hd sized,mapM_map_some,Option.bind_some,split_weave _ _ _ hm hd,eq]
  · rw [stopped ran fr hm hd sized seen missing suffix,Option.bind_none]

/-- This is the reader used by both plain and masked Flock. The equality
also covers a malformed reply that the reader rejects. -/
theorem Records.grouped_run {A : Party → Type} {net rest : ∀ l, Endpoint Party Message (A l)}
    {senders : List Party} {allow : Delivery Party Message → Bool}
    {ts : List Move} {ms ds : List Message}
    (ran : executePrefix net senders allow = (grouped ts ms ds,rest))
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits)
    {R : Type} (reader : Replies R) :
    Records (A := A) prover ts id nthReply reader (net prover) ds (reader.all ms) :=
  ⟨net,rest,senders,allow,_,ms,ts,rfl,ran,grouped_framed ts ms ds hm hd,hm,sized,
    .inl ⟨rfl,hd,rfl⟩⟩

open Verity.Security

/-- Transfer on the actual challenge and seed support. Oracle agreement is
only required there. The extractor must respect that agreement on supported
seeds, and the bound may inspect the prover's replies on that same support. -/
theorem knowledgeSoundOn [DecidableEq L] {P C R W Seed : Type} {A : L → Type} (l : L) (ts : List Move)
    (inputs : List Message → List V) (read : Nat → List (L × V) → Option Message)
    (reader : Replies R) (draws : C → List Message)
    (start : P → Endpoint L V (A l)) (play : P → C → Option R)
    (valid : C → Prop) (seeds : Seed → Prop)
    (recorded : ∀ p c, valid c → Records (A := A) l ts inputs read reader (start p) (draws c) (play p c))
    (relation : Unit → W → Prop) (accepts : Unit → C × Option R → Prop)
    (efficient : (Unit → Seed → Extractor C (C × Option R) W) → Prop)
    (within : (C → Option R) → Unit → (C × Seed → Prop) → Prop)
    (localBound : ∀ (f g : C → Option R) (x : Unit) (bad bad' : C × Seed → Prop), (∀ c, valid c → f c = g c) →
      (∀ r : C × Seed, valid r.1 → seeds r.2 → (bad r ↔ bad' r)) → within f x bad → within g x bad')
    (localExtract : ∀ E, efficient E → ∀ x seed, seeds seed → ∀ f g : C → C × Option R,
      (∀ c, valid c → f c = g c) → (E x seed).extract f = (E x seed).extract g) :
    let response := fun (σ : Strategy) (c : C) =>
      ((chainMessages ts σ (draws c)).mapM id).bind (fun xs => reader.all (split ts xs).1)
    KnowledgeSound relation id (fun σ c _ => (c,response σ c)) accepts efficient
      (fun σ => within (response σ)) →
    KnowledgeSound relation id (fun p c _ => (c,play p c)) accepts efficient
      (fun p => within (play p)) := by
  rintro response ⟨extract,eff,sound⟩
  refine ⟨extract,eff,fun p x => ?_⟩
  let σ := asProver ts (start p) inputs read
  have eq : ∀ c, valid c → response σ c = play p c := fun c h => (recorded p c h).replay
  refine localBound _ _ _ _ _ eq ?_ (sound σ x)
  intro r hc hs
  have same := localExtract extract eff x r.2 hs (fun c => (c,response σ c)) (fun c => (c,play p c))
    (fun c h => congrArg (c,·) (eq c h))
  simp only [id_eq,eq r.1 hc,same]

/-- The same extractor, efficiency predicate and error accounting work
for endpoint provers. The error budget may inspect the prover's whole
response function, as it does for Flock's counted events. -/
theorem knowledgeSound [DecidableEq L] {P C R W Seed : Type} {A : L → Type} (l : L) (ts : List Move)
    (inputs : List Message → List V) (read : Nat → List (L × V) → Option Message)
    (reader : Replies R) (draws : C → List Message)
    (start : P → Endpoint L V (A l)) (play : P → C → Option R)
    (recorded : ∀ p c, Records (A := A) l ts inputs read reader (start p) (draws c) (play p c))
    (relation : Unit → W → Prop) (accepts : Unit → C × Option R → Prop)
    (efficient : (Unit → Seed → Extractor C (C × Option R) W) → Prop)
    (within : (C → Option R) → Unit → (C × Seed → Prop) → Prop) :
    let response := fun (σ : Strategy) (c : C) =>
      ((chainMessages ts σ (draws c)).mapM id).bind (fun xs => reader.all (split ts xs).1)
    KnowledgeSound relation id (fun σ c _ => (c,response σ c)) accepts efficient
      (fun σ => within (response σ)) →
    KnowledgeSound relation id (fun p c _ => (c,play p c)) accepts efficient
      (fun p => within (play p)) := by
  apply knowledgeSoundOn (A := A) l ts inputs read reader draws start play (fun _ => True)
    (fun _ => True) (fun p c _ => recorded p c) relation accepts efficient within
  · intro f g x bad bad' eq events
    rw [show f = g from funext fun c => eq c trivial,
      show bad = bad' from funext fun r => propext (events r trivial trivial)]
    exact id
  · intro E _ x seed _ f g eq
    rw [show f = g from funext fun c => eq c trivial]

end Network
end Constructions.FlockTyped
