module

public import verity.runtime.Transmission
public import security.Proofs.Rendezvous

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V B α : Type} {l s d : L}

theorem follows_sendAll (ne : l ≠ d) (bs : List B) :
    Follows l (sendAll d bs) (bs.map fun b => ⟨l,d,b⟩) () := by
  induction bs with
  | nil => exact .done _
  | cons b bs ih => exact .send ne ih

theorem follows_receiveFixed (ne : l ≠ s) (decode : List B → Option V) (bs : List B) :
    Follows l (receiveFixed s decode bs.length) (bs.map fun b => ⟨s,l,b⟩) (decode bs) := by
  induction bs generalizing decode with
  | nil => exact .done _
  | cons b bs ih => exact .recv ne (ih (fun t => decode (b :: t)))

/-- Invalid inputs stop the receiver at the end of the first malformed
frame, before the continuation can emit a reply. -/
theorem receiveFixed_rejects (ne : l ≠ s) (decode : List B → Option V) (bs : List B)
    (bad : decode bs = none) (k : V → Endpoint L B (Option α)) :
    Follows l (receiveFixed s decode bs.length >>= fun
      | none => .done none
      | some v => k v) (bs.map fun b => ⟨s,l,b⟩) none := by
  apply (follows_receiveFixed ne decode bs).map
  rw [bad]

variable {encode : V → List B} {read : L → Endpoint L B (Option V)}

/-- The receiver consumes exactly the transmitted symbols. This law also
allows variable-length frames. -/
def ReadsFrames (encode : V → List B) (read : L → Endpoint L B (Option V)) : Prop :=
  ∀ l s, l ≠ s → ∀ v, Follows l (read s) ((encode v).map fun b => ⟨s,l,b⟩) (some v)

theorem reads_fixed {decode : List B → Option V} {n : Nat}
    (width : ∀ v, (encode v).length = n) (back : ∀ v, decode (encode v) = some v) :
    ReadsFrames (L := L) encode (fun s => receiveFixed s decode n) := by
  intro l s ne v
  rw [← width v, ← back v]
  exact follows_receiveFixed ne decode _

/-- A receiver only needs to handle the values it receives in this run.
In particular a finite budget need not bound a whole list type. -/
theorem Follows.transmit_of_mem {p : Endpoint L V α} {t : List (Delivery L V)} {a : α}
    (h : Follows l p t a)
    (codec : ∀ s v, l ≠ s → (⟨s,l,v⟩ : Delivery L V) ∈ t →
      Follows l (read s) ((encode v).map fun b => ⟨s,l,b⟩) (some v)) :
    Follows l (p.transmit encode read) (t.flatMap (Delivery.expand encode)) (some a) := by
  induction h with
  | done => exact .done _
  | @send d v p t x ne _ ih =>
    rw [Endpoint.transmit, List.flatMap_cons]
    exact (follows_sendAll ne (encode v)).bind
      (ih fun _ _ ne mem => codec _ _ ne (List.mem_cons_of_mem _ mem))
  | @recv s v k t x ne _ ih =>
    rw [Endpoint.transmit, List.flatMap_cons]
    exact (codec s v ne List.mem_cons_self).bind
      (ih fun _ _ ne mem => codec _ _ ne (List.mem_cons_of_mem _ mem))
  | @skip s d v p t x ns nd _ ih =>
    rw [List.flatMap_cons, Delivery.expand]
    specialize ih fun _ _ ne mem => codec _ _ ne (List.mem_cons_of_mem _ mem)
    clear codec
    generalize encode v = bs
    induction bs with
    | nil => exact ih
    | cons b bs more => exact .skip ns nd more

theorem Follows.transmit {p : Endpoint L V α} {t : List (Delivery L V)} {a : α}
    (h : Follows l p t a) (codec : ReadsFrames encode (L := L) read) :
    Follows l (p.transmit encode read) (t.flatMap (Delivery.expand encode)) (some a) :=
  h.transmit_of_mem fun s v ne _ => codec l s ne v

section
theorem Delivery.senders_expand {n : Nat} (width : ∀ v, (encode v).length = n)
    (e : Delivery L V) :
    (e.expand encode).map Delivery.src = List.replicate n e.src := by
  rw [Delivery.expand, List.map_map, Function.comp_def, List.map_const', width]

variable [DecidableEq L] {A : L → Type} {p : ∀ l, Endpoint L V (A l)}
  {t : List (Delivery L V)} {y : ∀ l, A l}

theorem execute_transmit (h : ∀ l, Follows l (p l) t (y l)) (codec : ReadsFrames encode read) :
    let u := t.flatMap (Delivery.expand encode)
    execute (fun l => (p l).transmit encode read) (u.map Delivery.src) =
      some (u, fun l => .done (some (y l))) :=
  (execute_iff (fun l => (h l).transmit codec) _ _).mpr ⟨fun _ => rfl, rfl⟩

theorem transmit_prefix (h : ∀ l, Follows l (p l) t (y l)) (codec : ReadsFrames encode read)
    (allow : Delivery L B → Bool) :
    let u := t.flatMap (Delivery.expand encode)
    (executePrefix (fun l => (p l).transmit encode read) (u.map Delivery.src) allow).1 =
      u.takeWhile allow :=
  executePrefix_takeWhile (execute_transmit h codec) allow

/-- Stop after any number of symbols, even inside a frame. -/
theorem transmit_take (h : ∀ l, Follows l (p l) t (y l)) (codec : ReadsFrames encode read)
    (n : Nat) :
    let u := t.flatMap (Delivery.expand encode)
    (executePrefix (fun l => (p l).transmit encode read) ((u.map Delivery.src).take n)).1 =
      u.take n :=
  executePrefix_take (fun l => (h l).transmit codec) n

end

theorem Delivery.length_expand {n : Nat} (width : ∀ v, (encode v).length = n)
    (t : List (Delivery L V)) : (t.flatMap (Delivery.expand encode)).length = t.length * n := by
  induction t with
  | nil => simp
  | cons e t ih =>
    rw [List.flatMap_cons, List.length_append, ih, Delivery.expand, List.length_map, width,
      List.length_cons, Nat.succ_mul, Nat.add_comm]

theorem fragment_send (l : L) (xs : List B) (p : Endpoint L (List B) α) :
    fragment (.send l xs p) = (sendAll l (xs.map fun b => [b]) >>= fun _ => fragment p) := by
  rw [fragment]
  induction xs with
  | nil => rfl
  | cons x xs ih => exact congrArg (Endpoint.send l [x]) ih

theorem readFrames_fragment {F : Type} (read : L → F → Endpoint L B (Option (List B)))
    (p : Endpoint L (List B) Bool) (fs : List F) :
    (fragment p).readFrames read fs = p.readFrames read fs := by
  induction p generalizing fs with
  | done => rfl
  | recv l k ih =>
    cases fs <;> simp only [fragment,readFrames,ih]
  | send l bs q ih =>
    rw [fragment,readFrames]
    induction bs with
    | nil => exact ih fs
    | cons b bs step =>
      rw [List.foldr_cons,readFrames,step]
      rfl

private theorem receiveFixed_prefix (l : L) (xs : List B) (n : Nat)
    (k : List B → Endpoint L B (Option Unit)) :
    (receiveFixed l (fun ys => some (xs ++ ys)) n >>= fun
      | none => .done none
      | some ys => k ys) =
    (receiveFixed l some n >>= fun
      | none => .done none
      | some ys => k (xs ++ ys)) := by
  induction n generalizing xs k with
  | zero => rfl
  | succ n ih =>
    rw [receiveFixed,receiveFixed]
    apply congrArg (recv l)
    funext b
    change (receiveFixed l (fun ys => some (xs ++ b :: ys)) n >>= _) =
      (receiveFixed l (fun ys => some ([b] ++ ys)) n >>= _)
    rw [ih [b] (fun ys => k (xs ++ ys))]
    simpa only [List.append_assoc,List.singleton_append] using ih (xs ++ [b]) k

/-- A fixed reader calls its continuation only on a buffer of the
promised width. The continuation need not agree on other inputs. -/
theorem receiveFixed_bind_congr (l : L) (n : Nat) (decode : List B → Option V)
    (f g : Option V → Endpoint L B α)
    (agree : ∀ ys, ys.length = n → f (decode ys) = g (decode ys)) :
    (receiveFixed l decode n >>= f) = (receiveFixed l decode n >>= g) := by
  induction n generalizing decode with
  | zero => exact agree [] rfl
  | succ n ih =>
    rw [receiveFixed]
    apply congrArg (recv l)
    funext b
    exact ih (fun ys => decode (b :: ys)) fun ys h => agree (b :: ys) (by simp [h])

/-- A bound on the request's sends suffices even when the request adapts
to the replies. The peer can supply arbitrary bits or interrupt a transfer. -/
theorem answerTo_congr (l : L) (p : Endpoint L (List B) α) (i : Nat) (xs : List B)
    {f g : Nat → List B → Option (List B)} {n : Nat}
    (bound : ∀ a, xs.length + (p.sentStream a).length ≤ n)
    (agree : ∀ j ys, ys.length ≤ n → f j ys = g j ys) :
    answerTo l f p i xs = answerTo l g p i xs := by
  induction p generalizing i xs with
  | done => rfl
  | recv _ k ih =>
    have short := bound (fun _ => [])
    rw [answerTo,answerTo,agree i xs (by omega)]
    cases g i xs with
    | none => rfl
    | some m =>
      exact congrArg (fun q => sendAll l m >>= fun _ => q)
        (ih m (i+1) xs fun a => bound (fun | 0 => m | j+1 => a j))
  | send _ d q ih =>
    rw [answerTo,answerTo]
    apply receiveFixed_bind_congr
    intro ys size
    apply ih
    intro a
    simpa only [sentStream,List.length_append,size,Nat.add_assoc] using bound a

theorem answerTo_fragment (l : L) (f : Nat → List B → Option (List B))
    (p : Endpoint L (List B) α) (i : Nat) (xs : List B) :
    answerTo l f (fragment p) i xs = answerTo l f p i xs := by
  induction p generalizing i xs with
  | done => rfl
  | recv a k ih =>
    simp only [fragment,answerTo,ih]
  | send a bs q ih =>
    rw [fragment,answerTo]
    induction bs generalizing xs with
    | nil => change answerTo l f (fragment q) i xs = answerTo l f q i (xs ++ [])
             rw [List.append_nil,ih]
    | cons b bs step =>
      rw [List.foldr_cons,answerTo,List.length_cons]
      simp only [receiveFixed,step]
      apply congrArg (recv l)
      funext x
      change (receiveFixed l some bs.length >>= fun
        | none => .done none
        | some ys => answerTo l f q i ((xs ++ [x]) ++ ys)) = _
      simpa only [List.append_assoc,List.singleton_append] using!
        (receiveFixed_prefix l [x] bs.length (fun ys => answerTo l f q i (xs ++ ys))).symm

end Verity.Endpoint

namespace Verity.Endpoint
variable {L B A C : Type}

/-- With the same reply at every receive, sequential composition
concatenates the outgoing streams. -/
theorem sentStream_then (p : Endpoint L (List B) A) (q : Endpoint L (List B) C) (reply : List B) :
    (p >>= fun _ => q).sentStream (fun _ => reply) =
      p.sentStream (fun _ => reply) ++ q.sentStream (fun _ => reply) := by
  change sentStream (p.bind _) _ = _
  induction p with
  | done => rfl
  | recv l k ih => exact ih reply
  | send l bs p ih => simp only [bind,sentStream,ih,List.append_assoc]

theorem sentStream_fragment (p : Endpoint L (List B) A) (answer : Nat → List B) :
    (fragment p).sentStream answer = p.sentStream answer := by
  induction p generalizing answer with
  | done => rfl
  | recv l k ih => rw [fragment,sentStream,sentStream,ih]
  | send l bs q ih =>
    rw [fragment,sentStream]
    induction bs with
    | nil => exact ih answer
    | cons b bs step => rw [List.foldr_cons,sentStream,step]; rfl

/-- Fragmenting outgoing frames preserves all values available before
the next input, including on a request which adapts to the inputs. -/
theorem repliesTo_fragment (p : Endpoint L (List B) A) (xs : List (List B)) :
    ((fragment p).repliesTo xs).flatMap Prod.snd = (p.repliesTo xs).flatMap Prod.snd := by
  induction p generalizing xs with
  | done => rfl
  | recv l k ih =>
    cases xs with
    | nil => rfl
    | cons x xs => exact ih x xs
  | send l bs q ih =>
    rw [fragment,repliesTo,List.flatMap_cons]
    induction bs with
    | nil => exact ih xs
    | cons b bs step =>
      rw [List.foldr_cons,repliesTo,List.flatMap_cons,step]
      rfl

/-- Stopping at a missing reply exposes a prefix of the outgoing
stream. Only the hypothetical continuation uses the empty replies. -/
theorem repliesTo_sentStream (p : Endpoint L (List B) A) (xs : List (List B)) :
    (p.repliesTo xs).flatMap Prod.snd <+: p.sentStream (fun i => xs[i]?.getD []) := by
  induction p generalizing xs with
  | done => exact ⟨[], rfl⟩
  | send l bs q ih =>
    obtain ⟨tail,h⟩ := ih xs
    exact ⟨tail,by rw [repliesTo,List.flatMap_cons,List.append_assoc,h,sentStream]⟩
  | recv l k ih =>
    cases xs with
    | nil => exact ⟨_,rfl⟩
    | cons x xs => exact ih x xs

theorem fragment_bind (p : Endpoint L (List B) A) (k : A → Endpoint L (List B) C) :
    fragment (p >>= k) = (fragment p >>= fun x => fragment (k x)) := by
  change fragment (p.bind k) = (fragment p).bind _
  induction p with
  | done => rfl
  | recv l f ih => simp only [bind,fragment,ih]
  | send l bs q ih =>
    simp only [bind,fragment,ih]
    induction bs with
    | nil => rfl
    | cons b bs step => rw [List.foldr_cons,List.foldr_cons,bind,step]

theorem fragment_idem (p : Endpoint L (List B) A) :
    fragment (fragment p) = fragment p := by
  induction p with
  | done => rfl
  | recv l f ih => simp only [fragment,ih]
  | send l bs q ih =>
    rw [fragment]
    induction bs with
    | nil => exact ih
    | cons b bs step => rw [List.foldr_cons,fragment,step]; rfl
end Verity.Endpoint

namespace Verity.Endpoint
variable {L V A B C : Type} [DecidableEq L]

/-- The observable prefix survives a failed rendezvous. Only local
completion permits any transfers from the continuation. -/
theorem connect_bind_log (a b : L) (p : Endpoint L V A) (k : A → Endpoint L V B)
    (q : Endpoint L V C) :
    (connect a b (p >>= k) q).1 = (connect a b p q).1 ++
      match runAgainst a b p q with
      | some (x,r) => (connect a b (k x) r).1
      | none => [] := by
  change (connect a b (Endpoint.bind p k) q).1 = _
  induction p generalizing q with
  | done x => cases q <;> rfl
  | send l v p ih =>
    cases q <;> simp only [Endpoint.bind,connect,runAgainst,and_true,List.nil_append]
    split <;> simp [ih]
  | recv l f ih =>
    cases q <;> simp only [Endpoint.bind,connect,runAgainst,and_true,List.nil_append]
    split <;> simp [ih]

theorem connect_return_log {L V A B C : Type} [DecidableEq L] (a b : L)
    (p : Endpoint L V A) (q : Endpoint L V B) (f : A → C) :
    (connect a b (p >>= fun x => .done (f x)) q).1 = (connect a b p q).1 := by
  rw [connect_bind_log]
  cases runAgainst a b p q with
  | none => exact List.append_nil _
  | some z => obtain ⟨x,r⟩ := z; cases r <;> exact List.append_nil _

/-- Swapping the two endpoints changes the order of their results but
leaves the entire delivered prefix unchanged, including on refusal. -/
theorem connect_swap_log (a b : L) (p : Endpoint L V A) (q : Endpoint L V B)
    (allow : V → Bool := fun _ => true) :
    (connect a b p q allow).1 = (connect b a q p allow).1 := by
  induction p generalizing q with
  | done => cases q <;> rfl
  | send l v p ih =>
    cases q <;> try rfl
    simp only [connect,ne_comm (a := a) (b := b)]
    split <;> simp [ih]
  | recv l f ih =>
    cases q <;> try rfl
    simp only [connect,ne_comm (a := a) (b := b)]
    split <;> simp [ih]

variable {a b : L}

/-- If the sender returned, every element was transferred in order. -/
theorem sendAll_log {dst : L} (xs : List V) (p q : Endpoint L V A)
    (ok : runAgainst a b (sendAll dst xs) p = some ((),q)) :
    (connect a b (sendAll dst xs) p).1 = xs.map (Prod.mk a) := by
  induction xs generalizing p with
  | nil => cases p <;> rfl
  | cons x xs ih =>
    cases p with
    | done | send => simp [sendAll,runAgainst] at ok
    | recv l k =>
      rw [sendAll,runAgainst] at ok
      split at ok
      · rename_i h
        rw [sendAll,connect,ite_eq_left ⟨h.1,h.2.1,h.2.2,rfl⟩]
        exact congrArg ((a,x) :: ·) (ih (k x) ok)
      · contradiction

theorem sendAll_receiveFixed (ne : a ≠ b) (xs : List V) (decode : List V → Option C)
    (q : Option C → Endpoint L V A) :
    runAgainst a b (sendAll b xs) (receiveFixed a decode xs.length >>= q) =
      some ((),q (decode xs)) := by
  induction xs generalizing decode with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons,receiveFixed,sendAll]
    change (if a ≠ b ∧ b = b ∧ a = a then
      runAgainst a b (sendAll b xs) (receiveFixed a (fun ys => decode (x :: ys)) xs.length >>= q)
      else none) = _
    rw [ite_eq_left ⟨ne,rfl,rfl⟩,ih]

/-- The continuation on either side may fail or stop after this frame. -/
theorem connect_frame (ne : a ≠ b) (xs : List V) (p : Endpoint L V A)
    (decode : List V → Option C) (q : Option C → Endpoint L V B) :
    (connect a b (sendAll b xs >>= fun _ => p) (receiveFixed a decode xs.length >>= q)).1 =
      xs.map (Prod.mk a) ++ (connect a b p (q (decode xs))).1 := by
  have sent := sendAll_receiveFixed ne xs decode q
  rw [connect_bind_log,sent,sendAll_log _ _ _ sent]

/-- The peer after an outgoing frame, with its private return value
discarded. A refusal leaves no peer available for further delivery. -/
def afterSend (a b : L) (xs : List V) (p : Endpoint L V A) : Endpoint L V Unit :=
  match runAgainst a b (sendAll b xs) p with
  | some (_,r) => r >>= fun _ => .done ()
  | none => .done ()

/-- Only the continuation can contribute incoming data. No cooperation
from the peer is assumed, including during delivery of the frame. -/
theorem incoming_afterSend (ne : a ≠ b) (xs : List V) (v : Endpoint L V B) (p : Endpoint L V A) :
    incoming a b (sendAll b xs >>= fun _ => v) p = incoming a b v (afterSend a b xs p) := by
  induction xs generalizing p with
  | nil =>
    change incoming a b v p = incoming a b v (p >>= fun _ => .done ())
    unfold incoming
    rw [connect_swap_log a b, connect_swap_log a b, connect_return_log]
  | cons x xs ih =>
    cases p with
    | recv l k =>
      by_cases h : l = a
      · subst l
        change incoming a b (.send b x (sendAll b xs >>= fun _ => v)) (.recv a k) = _
        simpa [incoming,connect,ne,sentValues,afterSend,
          sendAll,runAgainst] using ih (k x)
      · unfold afterSend
        rw [sendAll]
        cases v <;> simp [incoming,Endpoint.bind,connect,runAgainst,h,Bind.bind]
    | _ => cases v <;> rfl

/-- A correctly encoded fixed frame disappears from the joint result. -/
theorem runAgainst_frame (ne : a ≠ b) (xs : List V) (v : Endpoint L V A)
    (decode : List V → Option C) (k : Option C → Endpoint L V B) :
    runAgainst a b (sendAll b xs >>= fun _ => v) (receiveFixed a decode xs.length >>= k) =
      runAgainst a b v (k (decode xs)) := by
  rw [runAgainst_bind,sendAll_receiveFixed ne]
  rfl

/-- A returned frame was decoded from exactly the requested number of
values, including when the decoder rejected it. -/
theorem receiveFixed_log (n : Nat) (q : Endpoint L V A)
    (decode : List V → Option B) {d : Option B} {r : Endpoint L V A}
    (h : runAgainst a b (receiveFixed b decode n) q = some (d,r)) :
    ∃ xs, xs.length = n ∧ decode xs = d ∧
      (connect a b (receiveFixed b decode n) q).1 = xs.map (Prod.mk b) := by
  induction n generalizing decode q with
  | zero => exact ⟨[],rfl,congrArg Prod.fst (Option.some.inj h),by cases q <;> rfl⟩
  | succ n ih =>
    rw [receiveFixed] at h
    cases q with
    | done | recv => contradiction
    | send l v q =>
      rw [runAgainst] at h
      split at h
      · rename_i ok
        obtain ⟨xs,len,e,log⟩ := ih _ _ h
        refine ⟨v :: xs,by simp [len],e,?_⟩
        rw [receiveFixed,connect,ite_eq_left ⟨ok.1,ok.2.1,ok.2.2,rfl⟩]
        exact congrArg ((b,v) :: ·) log
      · contradiction

theorem receiveFixed_result (n : Nat) (q : Endpoint L V A)
    (decode : List V → Option B) {d : Option B} {r : Endpoint L V A}
    (h : runAgainst a b (receiveFixed b decode n) q = some (d,r)) :
    ∃ xs, xs.length = n ∧ decode xs = d := by
  obtain ⟨xs,len,eq,_⟩ := receiveFixed_log n q decode h
  exact ⟨xs,len,eq⟩

theorem sentValues_frame (a b : L) (xs : List V) (log : List (L × V)) :
    sentValues a (xs.map (Prod.mk b) ++ log) =
      (if b = a then xs else []) ++ sentValues a log := by
  by_cases h : b = a <;> induction xs <;> simp_all [sentValues]

end Verity.Endpoint

namespace Verity.Endpoint
variable {L B A C : Type} [DecidableEq L] (a b : L)

section
variable {V X Y : Type}

omit [DecidableEq L] in
private theorem remaining_length {l : L} {bs : List V} {p : Endpoint L (List V) X} {n : Nat}
    (fixed : ∀ ans, (sentStream (.send l bs p) ans).length = n) :
    ∃ m, bs.length + m = n ∧ ∀ ans, (p.sentStream ans).length = m := by
  simp only [sentStream,List.length_append] at fixed
  refine ⟨_,fixed (fun _ => []),fun ans => Nat.add_left_cancel (n := bs.length) ?_⟩
  exact (fixed ans).trans (fixed (fun _ => [])).symm

private theorem sent_sendAll_le (ne : a ≠ b) (q : Endpoint L V Y) (m : List V)
    (k : Unit → Endpoint L V X) {n : Nat}
    (rest : ∀ r : Endpoint L V Y, (sentValues b (connect a b (k ()) r).1).length ≤ n) :
    (sentValues b (connect a b (sendAll b m >>= k) q).1).length ≤ n := by
  induction m generalizing q with
  | nil => exact rest q
  | cons v vs ih =>
    change (sentValues b (connect a b (.send b v (sendAll b vs >>= k)) q).1).length ≤ n
    cases q <;> simp only [connect] <;> try exact Nat.zero_le _
    split
    · simp only [sentValues,List.filterMap_cons,ite_eq_right ne]
      apply ih
    · exact Nat.zero_le _

private theorem sent_receiveFixed_le (q : Endpoint L V Y) (m : Nat) (decode : List V → Option (List V))
    (k : Option (List V) → Endpoint L V X) {n : Nat}
    (rest : ∀ x, ∀ r : Endpoint L V Y, (sentValues b (connect a b (k x) r).1).length ≤ n) :
    (sentValues b (connect a b (receiveFixed b decode m >>= k) q).1).length ≤ m + n := by
  induction m generalizing decode q with
  | zero => rw [Nat.zero_add]; exact rest (decode []) q
  | succ m ih =>
    change (sentValues b (connect a b (.recv b fun v =>
      receiveFixed b (fun vs => decode (v :: vs)) m >>= k) q).1).length ≤ m.succ + n
    cases q <;> simp only [connect] <;> try exact Nat.zero_le _
    split
    · simp only [sentValues,List.filterMap_cons,ite_true,List.length_cons,Nat.succ_add]
      apply Nat.succ_le_succ
      apply ih
    · exact Nat.zero_le _

/-- A request whose outgoing length is fixed bounds the challenges a
responding endpoint can receive, even when a transfer is interrupted. -/
theorem sentValues_answerTo_length (ne : a ≠ b) (q : Endpoint L V Y)
    (f : Nat → List V → Option (List V)) (p : Endpoint L (List V) X) (i : Nat) (xs : List V)
    {n : Nat} (fixed : ∀ answer, (p.sentStream answer).length = n) :
    (sentValues b (connect a b (answerTo b f p i xs) q).1).length ≤ n := by
  induction p generalizing i xs n q with
  | done => cases q <;> exact Nat.zero_le _
  | recv l k ih =>
    rw [answerTo]
    cases f i xs with
    | none => cases q <;> exact Nat.zero_le _
    | some m =>
      apply sent_sendAll_le a b ne
      intro r
      exact ih m r (i+1) xs (fun ans => fixed (fun | 0 => m | j+1 => ans j))
  | send l d p ih =>
    obtain ⟨m,len,rest⟩ := remaining_length fixed
    rw [answerTo,← len]
    apply sent_receiveFixed_le
    intro opt r
    cases opt with
    | none => cases r <;> exact Nat.zero_le _
    | some ys => exact ih r i (xs ++ ys) rest
end

/-- Once the request has emitted its entire challenge stream, later
replies cannot affect the challenges delivered, even to a peer which
stops midway through a transfer. The cutoff counts whole replies. -/
theorem sentValues_answerTo_congr (ne : a ≠ b) (q : Endpoint L B C)
    (p : Endpoint L (List B) A) (f g : Nat → List B → Option (List B))
    (i : Nat) (xs : List B) (n : Nat)
    (last : ∀ ys, ys.length = n → ∀ ans,
      (p.sentStream ans).length = ((p.repliesTo ys).flatMap Prod.snd).length)
    (same : ∀ j < i + n, ∀ bs, f j bs = g j bs) :
    sentValues b (connect a b (answerTo b f p i xs) q).1 =
      sentValues b (connect a b (answerTo b g p i xs) q).1 := by
  induction p generalizing i xs n q with
  | done => rfl
  | recv l k ih =>
    cases n with
    | zero =>
      have empty (h : Nat → List B → Option (List B)) :
          sentValues b (connect a b (answerTo b h (.recv l k) i xs) q).1 = [] :=
        List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero
          (sentValues_answerTo_length a b ne q h (.recv l k) i xs (last [] rfl)))
      rw [empty f,empty g]
    | succ n =>
      rw [answerTo,answerTo,same i (by omega)]
      cases g i xs with
      | none => rfl
      | some m =>
        rw [connect_bind_log,connect_bind_log]
        cases runAgainst a b (sendAll b m) q with
        | none => rfl
        | some pair =>
          obtain ⟨_,r⟩ := pair
          simp only [sentValues,List.filterMap_append]
          refine congrArg (_ ++ ·) (ih m r (i+1) xs n ?_ ?_)
          · intro ys len ans
            exact last (m :: ys) (by simp [len]) (fun | 0 => m | j+1 => ans j)
          · intro j hj
            exact same j (by omega)
  | send l d p ih =>
    rw [answerTo,answerTo,connect_bind_log,connect_bind_log]
    cases runAgainst a b (receiveFixed b some d.length) q with
    | none => rfl
    | some pair =>
      obtain ⟨_|m,r⟩ := pair
      · rfl
      simp only [sentValues,List.filterMap_append]
      refine congrArg (_ ++ ·) (ih r i (xs ++ m) n ?_ same)
      intro ys len ans
      simpa only [sentStream,repliesTo,List.flatMap_cons,List.length_append,Nat.add_right_inj]
        using last ys len ans

/-- Complete replies offered before a bit peer stops. The peer sees a reply
one bit at a time. A partially received challenge never triggers a new reply.
Only the request determines the order, even when it depends on earlier replies. -/
def offered (f : Nat → List B → Option (List B)) :
    Endpoint L (List B) A → Endpoint L B C → Nat → List B → List (List B)
  | .done _, _, _, _ => []
  | .recv _ k, q, i, xs =>
    match f i xs with
    | none => []
    | some m => m :: match runAgainst a b (sendAll b m) q with
      | none => []
      | some (_,r) => offered f (k m) r (i+1) xs
  | .send _ d p, q, i, xs =>
    match runAgainst a b (receiveFixed b some d.length) q with
    | some (some ys,r) => offered f p r i (xs ++ ys)
    | _ => []

private theorem replay_offered (f : Nat → List B → Option (List B))
    (p : Endpoint L (List B) A) (q : Endpoint L B C) (i : Nat) (xs : List B)
    (g : Nat → List B → Option (List B)) (j : Nat) (ys : List B)
    (reads : ∀ n zs, g (j+n) zs = (offered a b f p q i xs)[n]?) :
    (connect a b (answerTo b f p i xs) q).1 = (connect a b (answerTo b g p j ys) q).1 := by
  induction p generalizing q i xs j ys with
  | done => rfl
  | recv l k ih =>
    have now := reads 0 ys
    rw [Nat.add_zero,offered] at now
    rw [answerTo,answerTo]
    cases h : f i xs with
    | none =>
      rw [h] at now
      rw [now]
      rfl
    | some m =>
      rw [h,List.getElem?_cons_zero] at now
      rw [now,connect_bind_log,connect_bind_log]
      cases step : runAgainst a b (sendAll b m) q with
      | none => rfl
      | some pair =>
        obtain ⟨_,r⟩ := pair
        refine congrArg (_ ++ ·) (ih m r _ _ _ _ ?_)
        intro n zs
        have tail := reads (n+1) zs
        simp only [offered,h,step,List.getElem?_cons_succ] at tail
        rw [Nat.add_assoc,Nat.add_comm 1]
        exact tail
  | send l d p ih =>
    rw [answerTo,answerTo,connect_bind_log,connect_bind_log]
    cases step : runAgainst a b (receiveFixed b some d.length) q with
    | none => rfl
    | some pair =>
      obtain ⟨_|m,r⟩ := pair
      · rfl
      rw [offered,step] at reads
      exact congrArg (_ ++ ·) (ih r _ _ _ _ reads)

/-- Replaying just the complete replies against the same adaptive peer
recovers precisely the delivered log, even during a refused transfer. -/
theorem connect_offered (f : Nat → List B → Option (List B))
    (p : Endpoint L (List B) A) (q : Endpoint L B C) (i : Nat) (xs : List B) :
    let replies := offered a b f p q i xs
    (connect a b (answerTo b f p i xs) q).1 =
      (connect a b (answerTo b (fun j _ => replies[j]?) p 0 []) q).1 :=
  replay_offered a b f p q i xs _ _ _ (fun n _ => by rw [Nat.zero_add])

/-- It suffices to agree at the reply boundaries along the delivered
challenge prefix of the first run. The peer may stop midway through
either a reply or a challenge. -/
theorem offered_congr (ne : a ≠ b) (p : Endpoint L (List B) A) (q : Endpoint L B C)
    (i : Nat) (xs : List B) {f g : Nat → List B → Option (List B)}
    (agree : ∀ rs ys, ys <+: sentValues b (connect a b (answerTo b f p i xs) q).1 →
      ys.length = ((p.repliesTo rs).flatMap Prod.snd).length →
      f (i + rs.length) (xs ++ ys) = g (i + rs.length) (xs ++ ys)) :
    offered a b f p q i xs = offered a b g p q i xs := by
  induction p generalizing q i xs with
  | done => rfl
  | recv _ k ih =>
    have now := agree [] [] List.nil_prefix rfl
    simp only [List.length_nil,Nat.add_zero,List.append_nil] at now
    rw [offered,offered,← now]
    cases h : f i xs with
    | none => rfl
    | some m =>
      dsimp only
      cases step : runAgainst a b (sendAll b m) q with
      | none => rfl
      | some pair =>
        obtain ⟨_,r⟩ := pair
        refine congrArg (m :: ·) (ih m r (i+1) xs ?_)
        rw [answerTo,h,connect_bind_log,step,sendAll_log m q r step,sentValues_frame,ite_eq_right ne,
          List.nil_append] at agree
        intro rs ys pre len
        simpa only [List.length_cons,Nat.add_assoc,Nat.add_comm 1] using agree (m :: rs) ys pre len
  | send _ d p ih =>
    rw [offered,offered]
    cases step : runAgainst a b (receiveFixed b some d.length) q with
    | none => rfl
    | some pair =>
      obtain ⟨_|m,r⟩ := pair
      · rfl
      obtain ⟨zs,size,eq,log⟩ := receiveFixed_log _ q _ step
      cases Option.some.inj eq
      rw [answerTo,connect_bind_log,step,log,sentValues_frame,ite_eq_left rfl] at agree
      refine ih r _ _ ?_
      intro rs ys pre len
      rw [List.append_assoc]
      apply agree rs (m ++ ys)
      · obtain ⟨tail,eq⟩ := pre
        exact ⟨tail,by simp only [List.append_assoc,eq]⟩
      · simp only [repliesTo,List.flatMap_cons,List.length_append,len,size]

/-- Two responders give the same log against an arbitrary peer if they
agree on answers and refusals at request boundaries along a common tape.
Only the challenge bits actually delivered to the first responder must
match that tape. The peer can interrupt either direction. -/
theorem connect_answerTo_of_prefix (ne : a ≠ b) (p : Endpoint L (List B) A) (q : Endpoint L B C)
    (f g : Nat → List B → Option (List B)) (tape : List B)
    (consistent : sentValues b (connect a b (answerTo b f p 0 []) q).1 <+: tape)
    (reply : ∀ rs, let xs := tape.take ((p.repliesTo rs).flatMap Prod.snd).length
      f rs.length xs = g rs.length xs) :
    (connect a b (answerTo b f p 0 []) q).1 =
      (connect a b (answerTo b g p 0 []) q).1 := by
  have same : offered a b f p q 0 [] = offered a b g p q 0 [] := by
    apply offered_congr a b ne
    intro rs ys pre len
    have eq := List.prefix_iff_eq_take.mp (pre.trans consistent)
    rw [len] at eq
    simpa only [Nat.zero_add,List.nil_append,eq] using reply rs
  rw [connect_offered a b f, same]
  exact (connect_offered a b g p q 0 []).symm

private theorem receiveFixed_map (q : Endpoint L B C) (n : Nat)
    (decode : List B → Option A) (f : Option A → Option A) :
    runAgainst a b (receiveFixed b (f ∘ decode) n) q =
      (runAgainst a b (receiveFixed b decode n) q).map fun r => (f r.1,r.2) := by
  induction n generalizing q decode with
  | zero => rfl
  | succ n ih =>
    rw [receiveFixed,receiveFixed]
    cases q with
    | done | recv => rfl
    | send l x q =>
      rw [runAgainst,runAgainst]
      split
      · exact ih q (fun ys => decode (x :: ys))
      · rfl

/-- Splitting outgoing challenges into individual transfers preserves the
complete replies, including when the auditor stops inside a challenge. -/
theorem offered_fragment (f : Nat → List B → Option (List B)) (p : Endpoint L (List B) A)
    (q : Endpoint L B C) (i : Nat) (xs : List B) :
    offered a b f (fragment p) q i xs = offered a b f p q i xs := by
  induction p generalizing q i xs with
  | done => rfl
  | recv l k ih => simp only [fragment,offered,ih]
  | send l d p ih =>
    rw [fragment,offered]
    induction d generalizing q xs with
    | nil => simpa [receiveFixed,runAgainst] using ih q i xs
    | cons x d step =>
      rw [List.foldr_cons,offered,List.length_cons]
      cases q with
      | done | recv => rfl
      | send k v r =>
        simp only [List.length_cons,List.length_nil,receiveFixed,runAgainst,and_true]
        by_cases ok : a ≠ b ∧ k = a
        · simp only [ite_eq_left ok]
          have h := receiveFixed_map a b r d.length some (Option.map (v :: ·))
          change runAgainst a b (receiveFixed b (fun ys => some (v :: ys)) d.length) r = _ at h
          rw [h]
          simp only [step, List.append_assoc, List.singleton_append]
          cases runAgainst a b (receiveFixed b some d.length) r with
          | none => rfl
          | some pair => obtain ⟨_|m,r⟩ := pair <;> rfl
        · simp only [ite_eq_right ok]

end Verity.Endpoint

namespace Verity.Endpoint
variable {I L B V A : Type} [DecidableEq I] {sender s d : I} {peer : L}
  {next : Endpoint L (List B) A}

/-- Grouping incoming deliveries never changes the outgoing payloads. -/
theorem sentStream_receiveRuns (sender : I) (peer : L) (encode : V → List B)
    (es : List (Delivery I V)) (inside : Bool) (answer : Nat → List B) (a : A) :
    (receiveRuns sender peer encode (.done a) es inside).sentStream answer =
      es.flatMap fun e => if e.src = sender then [] else encode e.value := by
  induction es generalizing inside answer with
  | nil => rfl
  | cons e es ih =>
    by_cases h : e.src = sender <;> cases inside <;>
      simp only [receiveRuns,h,ite_true,ite_false,Bool.false_eq_true,sentStream,
        ih,List.flatMap_cons,List.nil_append]

/-- Requests depend on the order and outgoing values of the plan.
All incoming values are supplied by the peer, including on resumption. -/
theorem receiveRuns_erase (sender : I) (peer : L) (encode : V → B) (next : Endpoint L B A)
    (v : V) (es : List (Delivery I V)) (inside : Bool) :
    receiveRuns sender peer encode next
      (es.map fun e => if e.src = sender then {e with value := v} else e) inside =
    receiveRuns sender peer encode next es inside := by
  induction es generalizing inside with
  | nil => rfl
  | cons e es ih =>
    by_cases h : e.src = sender <;> simp only [List.map_cons,h,ite_true,ite_false,receiveRuns,ih]

local notation "runs" => receiveRuns sender peer (fun b : B => [b]) next

theorem receiveRuns_send (other : s ≠ sender) (bs : List B)
    (es : List (Delivery I B)) (inside : Bool) :
    runs ((bs.map fun b => ⟨s,d,b⟩) ++ es) inside =
      bs.foldr (fun b => .send peer [b]) (runs es (inside && bs.length == 0)) := by
  induction bs generalizing inside with
  | nil => simp
  | cons b bs ih =>
    simp only [List.map_cons,List.cons_append,receiveRuns,other,ite_false,ih]
    simp

theorem receiveRuns_skip (bs : List B) (es : List (Delivery I B)) :
    runs ((bs.map fun b => ⟨sender,d,b⟩) ++ es) true = runs es true := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simpa only [List.map_cons,List.cons_append,receiveRuns,ite_true] using ih

/-- Group incoming values before serializing. Each encoded value must
occupy at least one slot, so serialization cannot erase a change of sender. -/
theorem fragment_receiveRuns (sender : I) (peer : L) (encode : V → List B)
    (nonempty : ∀ v, encode v ≠ []) (next : Endpoint L (List B) A)
    (es : List (Delivery I V)) (inside : Bool) :
    fragment (receiveRuns sender peer encode next es inside) =
      receiveRuns sender peer (fun b => [b]) (fragment next)
        (es.flatMap (Delivery.expand encode)) inside := by
  induction es generalizing inside with
  | nil => rfl
  | cons e es ih =>
    obtain ⟨s,d,v⟩ := e
    rw [receiveRuns,List.flatMap_cons,Delivery.expand]
    simp only
    cases h : encode v with
    | nil => exact False.elim (nonempty v h)
    | cons b bs =>
      by_cases hs : s = sender
      · subst s
        cases inside <;> simp only [ite_true,List.map_cons,List.cons_append,receiveRuns,
          Bool.false_eq_true,ite_false,fragment,ih,receiveRuns_skip]
      · rw [ite_eq_right hs,fragment,receiveRuns_send hs,ih]
        simp
end Verity.Endpoint

namespace Verity.Endpoint
variable {L V A B : Type}

/-- Interrupt just before the next send after n sends. -/
def limitSends (stop : A) : Endpoint L V A → Nat → Endpoint L V A
  | .done a, _ => .done a
  | .recv l k, n => .recv l fun v => limitSends stop (k v) n
  | .send _ _ _, 0 => .done stop
  | .send l x p, n+1 => .send l x (limitSends stop p n)

/-- The entire endpoint up to the next send depends only on the tape
prefix, including its behavior on inputs no honest peer would send. -/
theorem limitSends_supply (stop : A) (p : Endpoint L V A) (xs : List V) (n : Nat) :
    limitSends stop (supply stop p xs) n = supply stop p (xs.take n) := by
  induction p generalizing xs n with
  | done => rfl
  | recv l k ih => simp [supply,limitSends,ih]
  | send l x q ih => cases xs <;> cases n <;> simp [supply,limitSends,ih]

theorem supply_return (stop : A) (p : Endpoint L V A) (f : A → B) (xs : List V) :
    supply (f stop) (p >>= fun a => .done (f a)) xs =
      (supply stop p xs >>= fun a => .done (f a)) := by
  induction p generalizing xs with
  | done => rfl
  | recv l k ih =>
    change Endpoint.recv l _ = Endpoint.recv l _
    exact congrArg _ (funext fun v => ih v xs)
  | send l x q ih =>
    cases xs with
    | nil => rfl
    | cons v vs => exact congrArg (Endpoint.send l v) (ih vs)

theorem supply_sendAll (stop : A) (l : L) (xs ys zs : List V) (same : xs.length = ys.length)
    (q : Endpoint L V A) :
    supply stop (sendAll l xs >>= fun _ => q) (ys ++ zs) =
      (sendAll l ys >>= fun _ => supply stop q zs) := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons => simp at same
  | cons x xs ih =>
    cases ys with
    | nil => simp at same
    | cons y ys => exact congrArg (Endpoint.send l y) (ih ys (Nat.succ.inj same))

/-- Replacing an endpoint's sends by exactly the values it delivered
preserves the joint log, even when the peer stopped or refused a send.
The endpoint's own terminal state may change. -/
theorem connect_supply_log [DecidableEq L] (a b : L) (stop : A)
    (p : Endpoint L V A) (q : Endpoint L V B) :
    (connect a b (supply stop p (sentValues a (connect a b p q).1)) q).1 =
      (connect a b p q).1 := by
  induction p generalizing q with
  | done => cases q <;> rfl
  | send l x p ih =>
    cases q <;> simp only [connect,and_true] <;> try rfl
    split
    · rename_i h
      simp only [sentValues,List.filterMap_cons,ite_true,
        supply,connect,and_true,ite_eq_left h]
      exact congrArg ((a,x) :: ·) (ih _)
    · rfl
  | recv l k ih =>
    cases q <;> simp only [connect,and_true] <;> try rfl
    split
    · rename_i h
      simp only [sentValues,List.filterMap_cons,ite_eq_right (Ne.symm h.1),supply,
        connect,and_true,ite_eq_left h]
      exact congrArg (_ :: ·) (ih _ _)
    · rename_i h
      simp only [supply,connect,and_true,ite_eq_right h]

/-- A supplied tape fixes the delivered values, even if the sender
decides when to stop after seeing the other side's replies. -/
theorem sentValues_supply_prefix [DecidableEq L] (a b : L) (stop : B)
    (p : Endpoint L V A) (q : Endpoint L V B) (xs : List V) :
    sentValues b (connect a b p (supply stop q xs)).1 <+: xs := by
  induction q generalizing p xs with
  | done => cases p <;> exact List.nil_prefix
  | send l v q ih =>
    cases xs with
    | nil => cases p <;> exact List.nil_prefix
    | cons x xs =>
      cases p <;> simp only [supply,connect] <;> try exact List.nil_prefix
      split
      · simp only [sentValues,List.filterMap_cons,ite_true,List.cons_prefix_cons]
        exact ⟨trivial,ih _ _⟩
      · exact List.nil_prefix
  | recv l k ih =>
    cases p <;> simp only [supply,connect] <;> try exact List.nil_prefix
    split
    · rename_i h
      simp only [sentValues,List.filterMap_cons,ite_eq_right h.1]
      exact ih _ _ _
    · exact List.nil_prefix

/-- A replacement tape erases a fixed-width payload even if it
runs out in the middle of that payload. -/
theorem supply_sendAll_congr (stop : A) (l : L) {xs ys : List V}
    (same : xs.length = ys.length) {p q : Endpoint L V A}
    (rest : ∀ zs, supply stop p zs = supply stop q zs) (bs : List V) :
    supply stop (sendAll l xs >>= fun _ => p) bs =
      supply stop (sendAll l ys >>= fun _ => q) bs := by
  induction xs generalizing ys bs with
  | nil => cases ys with
    | nil => exact rest bs
    | cons => contradiction
  | cons x xs ih =>
    cases ys with
    | nil => contradiction
    | cons y ys =>
      cases bs with
      | nil => rfl
      | cons b bs => exact congrArg (Endpoint.send l b) (ih (Nat.succ.inj same) bs)

/-- At most n sends on any path. Every path returning a result
satisfying ok must use exactly n, even on arbitrary incoming values. -/
def Sends (ok : A → Prop) : Endpoint L V A → Nat → Prop
  | .done a, n => ok a → n = 0
  | .send _ _ q, n => 0 < n ∧ Sends ok q (n-1)
  | .recv _ k, n => ∀ v, Sends ok (k v) n

theorem Sends.return_map {ok : A → Prop} {good : B → Prop} {n : Nat}
    {p : Endpoint L V A} (h : Sends ok p n) (f : A → B) (back : ∀ x, good (f x) → ok x) :
    Sends good (p >>= fun a => .done (f a)) n := by
  induction p generalizing n with
  | done a => exact fun g => h (back a g)
  | recv l k ih => exact fun v => ih v (h v)
  | send l x q ih => exact ⟨h.1,ih h.2⟩

theorem Sends.sendAll {ok : A → Prop} {p : Endpoint L V A} {n : Nat}
    (h : Sends ok p n) (l : L) (m : List V) :
    Sends ok (Endpoint.sendAll l m >>= fun _ => p) (m.length+n) := by
  induction m with
  | nil => rw [List.length_nil,Nat.zero_add]; exact h
  | cons x xs ih =>
    rw [List.length_cons,Nat.succ_add]
    exact ⟨Nat.succ_pos _,ih⟩

/-- When there are too few symbols left to finish, no successful
result can be observed. The final check may be replaced by rejection. -/
theorem Sends.short {ok : A → Prop} {p : Endpoint L V A} {n : Nat}
    (h : Sends ok p n) (stop : A) (xs : List V) (few : xs.length < n)
    (f : A → B) (reject : ∀ a, ¬ok a → f a = f stop) :
    (supply stop p xs >>= fun a => .done (f a)) =
      (supply stop p xs >>= fun _ => .done (f stop)) := by
  induction p generalizing xs n with
  | done a =>
    have bad : ¬ok a := fun ha => by have := h ha; omega
    exact congrArg Endpoint.done (reject a bad)
  | recv l k ih => exact congrArg (Endpoint.recv l) (funext fun v => ih v (h v) xs few)
  | send l x q ih =>
    cases xs with
    | nil => rfl
    | cons v vs =>
      rw [List.length_cons] at few
      exact congrArg (Endpoint.send l v) (ih h.2 vs (by omega))

theorem limitSends_return (stop : A) (p : Endpoint L V A) (f : A → B) (n : Nat) :
    limitSends (f stop) (p >>= fun a => .done (f a)) n =
      (limitSends stop p n >>= fun a => .done (f a)) := by
  induction p generalizing n with
  | done => rfl
  | recv l k ih => exact congrArg (Endpoint.recv l) (funext fun v => ih v n)
  | send l x q ih =>
    cases n with
    | zero => rfl
    | succ k => exact congrArg (Endpoint.send l x) (ih k)

/-- Replaying just the available tape gives the actual inputs received
before the next send, even against a peer that stops mid-message. A final
local computation has no effect on this observation. -/
theorem incoming_supply_prefix [DecidableEq L] {C : Type} (a b : L)
    (stop : A) (p : Endpoint L V A) (q : Endpoint L V C) (f : A → B)
    {xs tape : List V} (pre : xs <+: tape) :
    incoming a b (supply stop p xs) q =
      incoming a b (limitSends (f stop) (supply stop p tape >>= fun y => .done (f y)) xs.length) q := by
  obtain ⟨ys, rfl⟩ := pre
  rw [limitSends_return, limitSends_supply, List.take_left]
  unfold incoming
  rw [connect_return_log]

/-- A reader that only consumes input cannot spend any send budget. -/
theorem Sends.bind_input {ok : A → Prop} {n : Nat} {p : Endpoint L B V}
    (input : Sends (fun _ => True) p 0) (f : V → Endpoint L B A)
    (after : ∀ v, Sends ok (f v) n) : Sends ok (p >>= f) n := by
  induction p with
  | done v => exact after v
  | send => exact False.elim (Nat.lt_irrefl _ input.1)
  | recv l k ih => exact fun v => ih v (input v)

/-- For a request with fixed outgoing length, input-only framing preserves
the send budget. Even invalid inputs and failed frame reads are covered. -/
theorem sends_readFrames {F : Type} (read : L → F → Endpoint L B (Option (List B)))
    (p : Endpoint L (List B) Bool) (fs : List F) (n : Nat)
    (input : ∀ l, ∀ f ∈ fs, Sends (fun _ => True) (read l f) 0)
    (fixed : ∀ answer, (p.sentStream answer).length = n) :
    Sends (fun x => x.isSome) (p.readFrames read fs) n := by
  induction p generalizing fs n with
  | done => exact fun _ => (fixed (fun _ => [])).symm
  | send l bs q ih =>
    obtain ⟨m,len,rest⟩ := remaining_length fixed
    rw [← len,readFrames]
    exact (ih fs m input rest).sendAll l bs
  | recv l k ih =>
    cases fs with
    | nil => exact fun h => by cases h
    | cons f fs =>
      rw [readFrames]
      apply (input l f (by simp)).bind_input
      intro x
      cases x with
      | none => exact fun h => by cases h
      | some m =>
        have rest : ∀ a, ((k m).sentStream a).length = n :=
          fun a => fixed (fun | 0 => m | i+1 => a i)
        exact (ih m fs n (fun l x h => input l x (List.mem_cons_of_mem _ h)) rest).return_map (Option.map (m :: ·)) (by simp)

section
variable (peer : L)

/-- Agreement up to the remaining input budget gives equality of endpoints,
including every interruption and every continuation after a received bit. -/
theorem receiveUntil_eq (f g : List B → Bool) (n : Nat) (xs : List B)
    (eq : ∀ m : List B, m.length ≤ xs.length + n → f m = g m) :
    receiveUntil peer f n xs = receiveUntil peer g n xs := by
  induction n generalizing xs with
  | zero => rw [receiveUntil, receiveUntil, eq xs (by omega)]
  | succ n ih =>
    rw [receiveUntil, receiveUntil, eq xs (by omega)]
    split
    · rfl
    congr 1
    funext b
    exact ih _ fun m hm => eq m (by simp only [List.length_append,List.length_cons,List.length_nil] at hm; omega)

/-- A reader never touches the outgoing tape. -/
theorem Sends.supply_input {p : Endpoint L B V} (input : Sends (fun _ => True) p 0)
    (stop : A) (f : V → Endpoint L B A) (bs : List B) :
    supply stop (p >>= f) bs = (p >>= fun v => supply stop (f v) bs) := by
  induction p with
  | done => rfl
  | send => exact False.elim (Nat.lt_irrefl _ input.1)
  | recv l k ih => exact congrArg (Endpoint.recv l) (funext fun v => ih v (input v))

/-- Supplying the outgoing stream commutes with reading frames. Readers
may reject input, but must never send. Even a tape ending partway through
a send gives the same endpoint, with the same receive continuations. -/
theorem supply_readFrames {F : Type} (read : L → F → Endpoint L B (Option (List B)))
    (p : Endpoint L (List B) Bool) (fs : List F)
    (input : ∀ l, ∀ f ∈ fs, Sends (fun _ => True) (read l f) 0) (bs : List B) :
    supply none (p.readFrames read fs) bs =
      (supply false p.fragment (bs.map fun b => [b])).readFrames read fs := by
  induction p generalizing fs bs with
  | done => rfl
  | send l xs q ih =>
    rw [readFrames,fragment]
    induction xs generalizing bs with
    | nil => exact ih fs input bs
    | cons x xs step =>
      cases bs with
      | nil => rfl
      | cons b bs => exact congrArg (Endpoint.send l b) (step bs)
  | recv l k ih =>
    cases fs with
    | nil => rfl
    | cons f fs =>
      rw [readFrames,(input l f (by simp)).supply_input,fragment,supply,readFrames]
      congr 1
      funext m
      cases m with
      | none => rfl
      | some m =>
        exact (supply_return none _ (Option.map (m :: ·)) _).trans
          (congrArg (fun p : Endpoint L B (Option (List (List B))) =>
            p >>= fun ms => .done (ms.map (m :: ·)))
            (ih m fs (fun l x h => input l x (List.mem_cons_of_mem _ h)) bs))

theorem sends_receiveFixed (l : L) (decode : List B → Option V) (n : Nat) :
    Sends (fun _ => True) (receiveFixed l decode n) 0 := by
  induction n generalizing decode with
  | zero => exact fun _ => rfl
  | succ n ih => exact fun _ => ih _

/-- With the local input fixed, changing a received value cannot
change the remaining request. This constrains the public request
used to arrange transfers, not the verifier's check of the replies. -/
def Nonadaptive : Endpoint L V A → Prop
  | .done _ => True
  | .send _ _ p => Nonadaptive p
  | .recv _ k => (∀ x y, k x = k y) ∧ ∀ x, Nonadaptive (k x)

theorem Nonadaptive.bind {p : Endpoint L V A} (h : Nonadaptive p)
    {f : A → Endpoint L V B} (rest : ∀ x, Nonadaptive (f x)) :
    Nonadaptive (p >>= f) := by
  induction p with
  | done x => exact rest x
  | send _ _ _ ih => exact ih h
  | recv l k ih =>
    refine ⟨fun x y => ?_,fun x => ih x (h.2 x)⟩
    exact congrArg (· >>= f) (h.1 x y)

/-- Number of receives on the path obtained by supplying the same input
each time. For nonadaptive endpoints this counts every path. -/
def inputCount (v : V) : Endpoint L V A → Nat
  | .done _ => 0
  | .send _ _ p => inputCount v p
  | .recv _ k => (inputCount v (k v)).succ

theorem inputCount_fragment (v : List B) (p : Endpoint L (List B) A) :
    (fragment p).inputCount v = p.inputCount v := by
  induction p with
  | done => rfl
  | recv l k ih => exact congrArg Nat.succ (ih v)
  | send l xs p ih =>
    rw [fragment,inputCount]
    induction xs with
    | nil => exact ih
    | cons x xs step => exact step

/-- If the continuation has sent everything after n more inputs,
prepend a nonadaptive endpoint by adding its receive count. -/
theorem Nonadaptive.sentStream_bind {p : Endpoint L (List B) A} (fixed : p.Nonadaptive)
    {k : A → Endpoint L (List B) V} {n : Nat}
    (rest : ∀ x ys, List.length ys = n → ∀ ans,
      (k x).sentStream ans = ((k x).repliesTo ys).flatMap Prod.snd)
    (ys : List (List B)) (len : ys.length = p.inputCount [] + n) (ans : Nat → List B) :
    (p >>= k).sentStream ans = ((p >>= k).repliesTo ys).flatMap Prod.snd := by
  induction p generalizing ys ans with
  | done x => exact rest x ys (by simpa only [inputCount,Nat.zero_add] using len) ans
  | send l xs p ih =>
    exact congrArg (xs ++ ·) (ih fixed ys len ans)
  | recv l f ih =>
    rw [inputCount,Nat.succ_add] at len
    cases ys with
    | nil => contradiction
    | cons y ys =>
      change (f (ans 0) >>= k).sentStream (fun i => ans (i+1)) =
        ((f y >>= k).repliesTo ys).flatMap Prod.snd
      rw [fixed.1 (ans 0) [],fixed.1 y []]
      exact ih [] (fixed.2 []) ys (Nat.succ.inj len) _

/-- On every common input history the endpoints agree on the next peer,
direction, outgoing width and eventual return value. The payloads and
the choice of what to do after different inputs can vary. -/
inductive SameLayout : Endpoint L (List B) A → Endpoint L (List B) A → Prop
  | done {x} : SameLayout (.done x) (.done x)
  | send {l xs ys p q} (width : xs.length = ys.length) (rest : SameLayout p q) :
      SameLayout (.send l xs p) (.send l ys q)
  | recv {l f g} (rest : ∀ x, SameLayout (f x) (g x)) :
      SameLayout (.recv l f) (.recv l g)

namespace SameLayout
variable {p q : Endpoint L (List B) A}

theorem bind (h : SameLayout p q) {f g : A → Endpoint L (List B) V}
    (tail : ∀ a, SameLayout (f a) (g a)) : SameLayout (p >>= f) (q >>= g) := by
  induction h with
  | done => exact tail _
  | send width _ ih => exact .send width ih
  | recv _ ih => exact .recv ih

/-- Field deliveries can change value without changing the grouped request.
Only their sources and a common encoding width matter. -/
theorem of_sources {I : Type} [DecidableEq I] (sender : I) (peer : L) {encode : V → List B}
    {n : Nat} (width : ∀ v, (encode v).length = n) (tail : SameLayout p q)
    {xs ys : List (Delivery I V)} (sources : xs.map Delivery.src = ys.map Delivery.src) (inside : Bool) :
    SameLayout (receiveRuns sender peer encode p xs inside) (receiveRuns sender peer encode q ys inside) := by
  induction xs generalizing ys inside with
  | nil => cases ys with
    | nil => exact tail
    | cons => simp at sources
  | cons x xs ih =>
    cases ys with
    | nil => simp at sources
    | cons y ys =>
      simp only [List.map_cons,List.cons.injEq] at sources
      rw [receiveRuns,receiveRuns,sources.1]
      split
      · cases inside
        · exact .recv fun _ => ih sources.2 _
        · exact ih sources.2 _
      · exact .send ((width _).trans (width _).symm) (ih sources.2 _)

/-- A responder uses only the receive positions and outgoing widths of
the request. All challenge values come from its actual peer. -/
theorem answerTo_eq (h : SameLayout p q) (l : L) (reply : Nat → List B → Option (List B))
    (i : Nat) (bs : List B) :
    answerTo l reply p i bs = answerTo l reply q i bs := by
  induction h generalizing i bs with
  | done => rfl
  | send width _ ih => simp only [answerTo,width,ih]
  | recv _ ih =>
    rw [answerTo,answerTo]
    cases reply i bs <;> simp only [ih]

/-- The second request ignores replies, so even histories with different
payloads give the same number of available outgoing bits. -/
theorem repliesTo_length (h : SameLayout p q) (fixed : q.Nonadaptive)
    {xs ys : List (List B)} (len : xs.length = ys.length) :
    ((p.repliesTo xs).flatMap Prod.snd).length = ((q.repliesTo ys).flatMap Prod.snd).length := by
  induction h generalizing xs ys with
  | done => rfl
  | send width _ ih =>
    rw [repliesTo,repliesTo,List.flatMap_cons,List.flatMap_cons,List.length_append,List.length_append]
    rw [width,ih fixed len]
  | @recv l f g _ ih =>
    cases xs <;> cases ys <;> simp at len
    · rfl
    · rename_i x xs y ys
      rw [repliesTo,repliesTo,fixed.1 y x]
      exact ih x (fixed.2 x) len

/-- Supply one fixed request's sends to another with the same layout.
The equality keeps every receive continuation, even off an honest run. -/
theorem supply_fragment (h : SameLayout p q) (fixed : q.Nonadaptive) (stop : A) :
    supply stop p.fragment ((q.sentStream (fun _ => [])).map fun b => [b]) = q.fragment := by
  induction h with
  | done => rfl
  | send width _ ih =>
    rw [fragment_send,fragment_send,sentStream,List.map_append,
      supply_sendAll _ _ _ _ _ (by simpa using width),ih fixed]
  | @recv l f g _ ih =>
    rw [fragment,sentStream,supply,fragment]
    exact congrArg (Endpoint.recv l) (funext fun x => by
      rw [fixed.1 [] x]
      exact ih x (fixed.2 x))

theorem supply_readFrames {F : Type} {p q : Endpoint L (List B) Bool}
    (h : SameLayout p q) (fixed : q.Nonadaptive)
    {read : L → F → Endpoint L B (Option (List B))} {fs : List F}
    (input : ∀ l, ∀ f ∈ fs, Sends (fun _ => True) (read l f) 0) :
    supply none (p.readFrames read fs) (q.sentStream (fun _ => [])) = q.readFrames read fs := by
  rw [Endpoint.supply_readFrames _ _ _ input,h.supply_fragment fixed,readFrames_fragment]

end SameLayout

theorem nonadaptive_receiveRuns {I : Type} [DecidableEq I]
    (sender : I) (peer : L) (encode : V → B) {next : Endpoint L B A}
    (rest : next.Nonadaptive) (log : List (Delivery I V)) (inside : Bool) :
    (receiveRuns sender peer encode next log inside).Nonadaptive := by
  induction log generalizing inside with
  | nil => exact rest
  | cons e log ih =>
    rw [receiveRuns]
    split
    · cases inside
      · exact ⟨fun _ _ => rfl,fun _ => ih true⟩
      · exact ih true
    · exact ih false

theorem Nonadaptive.sentStream_eq {p : Endpoint L (List B) A} (h : p.Nonadaptive)
    (answer : Nat → List B) : p.sentStream answer = p.sentStream (fun _ => []) := by
  induction p generalizing answer with
  | done => rfl
  | send l m q ih => rw [sentStream,sentStream,ih h]
  | recv l k ih =>
    rw [sentStream,sentStream,h.1 (answer 0) []]
    exact ih [] (h.2 []) _

/-- A partial exchange exposes an initial segment of a fixed request.
Its length can be read off any public request with the same transfers,
using dummy replies in place of the real ones. -/
theorem SameLayout.repliesTo_take {p q : Endpoint L (List B) A} (h : SameLayout p q)
    (fixed : q.Nonadaptive) {xs ys : List (List B)} (len : xs.length = ys.length) :
    ((q.repliesTo ys).flatMap Prod.snd) =
      (q.sentStream (fun _ => [])).take ((p.repliesTo xs).flatMap Prod.snd).length := by
  have pre := repliesTo_sentStream q ys
  rw [fixed.sentStream_eq] at pre
  rw [h.repliesTo_length fixed len]
  exact List.prefix_iff_eq_take.mp pre

/-- A fixed request can be used to replay the responder to its public
template. Only the bits actually delivered by the peer need agree. -/
theorem SameLayout.connect_answerTo [DecidableEq L] {C : Type} {p q : Endpoint L (List B) A}
    (h : SameLayout p q) (fixed : q.Nonadaptive) {a b : L} (ne : a ≠ b)
    (peer : Endpoint L B C) (f g : Nat → List B → Option (List B))
    (consistent : sentValues b (connect a b (answerTo b f p 0 []) peer).1 <+: q.sentStream (fun _ => []))
    (reply : ∀ rs, let xs := (q.repliesTo rs).flatMap Prod.snd
      f rs.length xs = g rs.length xs) :
    (connect a b (answerTo b f p 0 []) peer).1 =
      (connect a b (answerTo b g p 0 []) peer).1 := by
  refine connect_answerTo_of_prefix a b ne p peer f g _ consistent ?_
  intro rs
  rw [← h.repliesTo_take fixed (xs := rs) (ys := rs) rfl]
  exact reply rs

/-- A public request and the widths of the available answers suffice
to replay the supplied outgoing stream. The reply function may depend
on the actual challenges. The observer may stop halfway through a send. -/
theorem Nonadaptive.supply_answerTo {p : Endpoint L (List B) A} (h : p.Nonadaptive)
    (l : L) {f g : Nat → List B → Option (List B)} (i : Nat) (xs bs : List B)
    {n : Nat} (bound : xs.length + (p.sentStream (fun _ => [])).length ≤ n)
    (width : ∀ j ys, ys.length ≤ n → (f j ys).map List.length = (g j ys).map List.length) :
    supply none (answerTo l f p i xs) bs = supply none (answerTo l g p i xs) bs := by
  induction p generalizing i xs bs with
  | done => rfl
  | recv _ k ih =>
    have same := width i xs (by omega)
    rw [answerTo,answerTo]
    cases fx : f i xs <;> cases gy : g i xs <;> simp only [fx,gy,Option.map_none,
      Option.map_some,Option.some.injEq] at same
    · rfl
    · contradiction
    · contradiction
    · rename_i m r
      dsimp only
      rw [h.1 m [],h.1 r []]
      exact supply_sendAll_congr _ _ same (fun zs => ih [] (h.2 []) _ xs zs bound) bs
  | send _ d q ih =>
    rw [answerTo,answerTo,(sends_receiveFixed l some d.length).supply_input,
      (sends_receiveFixed l some d.length).supply_input]
    apply receiveFixed_bind_congr
    intro ys size
    apply ih h
    simpa only [sentStream,List.length_append,size,Nat.add_assoc] using bound

theorem sends_receiveUntil (complete : List B → Bool) (n : Nat) (pre : List B) :
    Sends (fun _ => True) (receiveUntil peer complete n pre) 0 := by
  induction n generalizing pre with
  | zero => exact fun _ => rfl
  | succ n ih =>
    rw [receiveUntil]
    split
    · exact fun _ => rfl
    · exact fun _ => ih _

section
variable [Nonempty B]

private theorem fixed_suffix (f : List B → Bool) (limit n : Nat) (xs : List B) :
    receiveUntil peer f limit xs = receiveFixed peer (fun ys => some (xs ++ ys)) n ↔
    n ≤ limit ∧ ∀ ys : List B, ys.length ≤ n → (f (xs ++ ys) = true ↔ ys.length = n) := by
  induction n generalizing limit xs with
  | zero =>
    cases limit <;> cases h : f xs <;>
      simp [receiveUntil, receiveFixed, h]
  | succ n ih =>
    cases limit with
    | zero => simp [receiveUntil, receiveFixed]
    | succ limit =>
      rw [receiveUntil,receiveFixed]
      split
      · rename_i h
        refine iff_of_false (by simp) ?_
        intro ⟨_,all⟩
        have := all [] (by simp)
        simp [h] at this
      · rename_i h
        rw [Endpoint.recv.injEq, and_iff_right rfl, funext_iff]
        have step (b : B) := ih limit (xs ++ [b])
        simp only [List.append_assoc, List.singleton_append] at step
        simp only [step]
        constructor
        · intro all
          obtain ⟨b⟩ := (inferInstance : Nonempty B)
          refine ⟨Nat.succ_le_succ (all b).1, ?_⟩
          rintro (_ | ⟨b,bs⟩) fit
          · simp [h]
          · simpa using (all b).2 bs (by simpa using fit)
        · rintro ⟨fit,all⟩ b
          refine ⟨Nat.le_of_succ_le_succ fit, ?_⟩
          intro bs len
          simpa using all (b :: bs) (by simpa using len)

/-- Exact criterion for replacing a parser by a fixed receive, including
its behavior on arbitrary bit strings and at every interruption. -/
theorem receiveUntil_fixed_iff (f : List B → Bool) (limit n : Nat) :
    receiveUntil peer f limit [] = receiveFixed peer some n ↔
    n ≤ limit ∧ ∀ m : List B, m.length ≤ n → (f m = true ↔ m.length = n) := by
  simpa using fixed_suffix peer f limit n []

end

variable [DecidableEq L] (here : L)

/-- A completed read characterizes the entire sender prefix. The sender
may be arbitrary, and the remaining endpoint is determined exactly. -/
theorem receiveUntil_from_iff {a b : L} (test : List B → Bool) (n : Nat) (xs m : List B)
    (p q : Endpoint L B A) :
    runAgainst a b (receiveUntil b test n xs) p = some (some m,q) ↔
      ∃ bs : List B, m = xs ++ bs ∧ p = (sendAll a bs >>= fun _ => q) ∧
        (bs = [] ∨ a ≠ b) ∧ bs.length ≤ n ∧
        ∀ i, i ≤ bs.length → (test (xs ++ bs.take i) = true ↔ i = bs.length) := by
  induction n generalizing p xs with
  | zero =>
    simp only [receiveUntil,runAgainst,Option.some.injEq,Prod.mk.injEq]
    constructor
    · rintro ⟨h,rfl⟩
      split at h
      · cases h
        exact ⟨[],by simp,rfl,Or.inl rfl,Nat.zero_le _,by simp_all⟩
      · contradiction
    · rintro ⟨bs,rfl,rfl,_,fit,ok⟩
      obtain rfl := List.eq_nil_of_length_eq_zero (by omega : bs.length = 0)
      have h : test xs = true := by simpa using ok 0 (Nat.zero_le _)
      rw [ite_eq_left h,List.append_nil]
      exact ⟨rfl,rfl⟩
  | succ n ih =>
    rw [receiveUntil]
    split
    · rename_i ready
      rw [runAgainst]
      constructor
      · rintro h
        cases h
        exact ⟨[],by simp,rfl,Or.inl rfl,Nat.zero_le _,by simp [ready]⟩
      · rintro ⟨bs,rfl,rfl,_,_,ok⟩
        have h : 0 = bs.length := (ok 0 (Nat.zero_le _)).mp (by simpa)
        obtain rfl := List.eq_nil_of_length_eq_zero h.symm
        rw [List.append_nil]
        rfl
    · rename_i wait
      constructor
      · intro h
        cases p with
        | done | recv => contradiction
        | send l v p =>
          rw [runAgainst] at h
          split at h
          · rename_i labels
            obtain rfl := labels.2.1
            obtain ⟨bs,hm,rfl,_,fit,ok⟩ := (ih _ _).mp h
            refine ⟨v :: bs,by simpa using hm,rfl,Or.inr labels.1,by simpa,?_⟩
            rintro (_|i) le
            · simp [wait]
            · simpa using ok i (Nat.le_of_succ_le_succ le)
          · contradiction
      · rintro ⟨bs,rfl,rfl,labels,fit,ok⟩
        cases bs with
        | nil => exact (wait (by simpa using ok 0 (Nat.zero_le _))).elim
        | cons v bs =>
          have ne : a ≠ b := labels.resolve_left (by simp)
          change runAgainst a b (.recv b _) (.send a v (sendAll a bs >>= fun _ => q)) = _
          rw [runAgainst,ite_eq_left ⟨ne,rfl,rfl⟩]
          apply (ih _ _).mpr
          refine ⟨bs,by simp,rfl,Or.inr ne,by simpa using fit,?_⟩
          intro i le
          simpa using ok (i+1) (Nat.succ_le_succ le)

/-- Exact success criterion against an arbitrary endpoint. The same
continuation remains available, including its next send or refusal. -/
theorem receiveUntil_iff {a b : L} (ne : a ≠ b) (test : List B → Bool) (limit : Nat)
    (m : List B) (p q : Endpoint L B A) :
    runAgainst a b (receiveUntil b test limit []) p = some (some m,q) ↔
      p = (sendAll a m >>= fun _ => q) ∧ m.length ≤ limit ∧
        ∀ i, i ≤ m.length → (test (m.take i) = true ↔ i = m.length) := by
  simpa [ne] using receiveUntil_from_iff (a := a) (b := b) test limit [] m p q

/-- If a complete read leaves all later symbols untouched, the first
complete prefix of any accepted input is the entire input. -/
theorem first_complete {read : List B → Option (List B)} {m : List B}
    (stable : ∀ p, read p = some [] → ∀ tail, read (p ++ tail) = some tail)
    (complete : read m = some []) (i : Nat) (le : i ≤ m.length) :
    read (m.take i) = some [] ↔ i = m.length := by
  constructor
  · intro early
    have h := stable _ early (m.drop i)
    rw [List.take_append_drop,complete] at h
    exact Nat.le_antisymm le (List.drop_eq_nil_iff.mp (Option.some.inj h).symm)
  · rintro rfl
    simpa using complete

private theorem follows_input {a b : L} (ne : a ≠ b) (p : Endpoint L B A)
    (bs : List B) (x : A)
    (h : runAgainst a b p (sendAll a bs >>= fun _ => .done ()) = some (x,.done ())) :
    Follows a p (bs.map fun v => ⟨b,a,v⟩) x := by
  induction bs generalizing p with
  | nil =>
    change runAgainst a b p (.done ()) = _ at h
    cases p <;> simp [runAgainst] at h
    subst x
    exact .done _
  | cons v bs ih =>
    change runAgainst a b p (.send a v (sendAll a bs >>= fun _ => .done ())) = _ at h
    cases p with
    | done | send => simp [runAgainst] at h
    | recv l k =>
      rw [runAgainst] at h
      split at h
      · rename_i labels
        obtain rfl := labels.2.2
        exact .recv ne (ih _ h)
      · contradiction

/-- The streaming rule needed by transmission, including empty messages. -/
theorem follows_receiveUntil {a b : L} (ne : a ≠ b) (test : List B → Bool)
    (limit : Nat) (m : List B) (fit : m.length ≤ limit)
    (first : ∀ i, i ≤ m.length → (test (m.take i) = true ↔ i = m.length)) :
    Follows a (receiveUntil b test limit []) (m.map fun v => ⟨b,a,v⟩) (some m) :=
  follows_input ne _ _ _ ((receiveUntil_iff ne test limit m _ _).mpr ⟨rfl,fit,first⟩)

/-- All recognized messages within the budget can be streamed unchanged
exactly when none has a recognized proper prefix. This concerns the
decoder's full language, including noncanonical encodings. -/
theorem receiveUntil_all_iff {a b : L} (ne : a ≠ b) (test : List B → Bool) (limit : Nat) :
    (∀ m : List B, m.length ≤ limit → test m = true →
      ∀ {R : Type} (q : Endpoint L B R), runAgainst a b (receiveUntil b test limit [])
        (sendAll a m >>= fun _ => q) = some (some m,q)) ↔
    ∀ m : List B, m.length ≤ limit → test m = true →
      ∀ i, i < m.length → test (m.take i) = false := by
  constructor
  · intro all m fit ok i lt
    have first := ((receiveUntil_iff ne test limit m _ _).mp (all m fit ok (.done ()))).2.2
    exact Bool.eq_false_iff.mpr fun early =>
      (Nat.ne_of_lt lt) ((first i (Nat.le_of_lt lt)).mp early)
  · intro free m fit ok R q
    refine (receiveUntil_iff ne test limit m _ _).mpr ⟨rfl,fit,?_⟩
    intro i le
    rcases Nat.eq_or_lt_of_le le with rfl | lt
    · simp [ok]
    · simp [free m fit ok i lt,Nat.ne_of_lt lt]

/-- Raising the limit never changes a completed reply or its continuation.
Conversely, a larger read is possible at the smaller limit precisely when
the actual reply fits. No parser law or peer honesty is needed. -/
theorem receiveUntil_budget (f : List B → Bool) (n k : Nat) (le : k ≤ n) (xs m : List B)
    (p q : Endpoint L B A) :
    runAgainst here peer (receiveUntil peer f k xs) p = some (some m,q) ↔
      runAgainst here peer (receiveUntil peer f n xs) p = some (some m,q) ∧
        m.length ≤ xs.length + k := by
  rw [receiveUntil_from_iff,receiveUntil_from_iff]
  constructor
  · rintro ⟨bs,rfl,sends,labels,fit,first⟩
    exact ⟨⟨bs,rfl,sends,labels,Nat.le_trans fit le,first⟩,by simp [fit]⟩
  · rintro ⟨⟨bs,rfl,sends,labels,_,first⟩,fit⟩
    exact ⟨bs,rfl,sends,labels,by simpa using fit,first⟩

theorem receiveUntil_log (test : List B → Bool) (n : Nat) (xs m : List B)
    (p q : Endpoint L B A)
    (ok : runAgainst here peer (receiveUntil peer test n xs) p = some (some m,q)) :
    xs.map (Prod.mk peer) ++ (connect here peer (receiveUntil peer test n xs) p).1 =
      m.map (Prod.mk peer) := by
  induction n generalizing p xs with
  | zero =>
    rw [receiveUntil,runAgainst] at ok
    split at ok
    · obtain ⟨hm,rfl⟩ := Prod.mk.inj (Option.some.inj ok)
      cases Option.some.inj hm
      cases p <;> simp [receiveUntil,connect]
    · simp at ok
  | succ n ih =>
    rw [receiveUntil] at ok ⊢
    split at ok
    · rename_i h
      rw [runAgainst] at ok
      obtain ⟨hm,rfl⟩ := Prod.mk.inj (Option.some.inj ok)
      cases Option.some.inj hm
      cases p <;> simp [h,connect]
    · rename_i h
      rw [ite_eq_right h]
      cases p with
      | done | recv => simp [runAgainst] at ok
      | send l b p =>
        rw [runAgainst] at ok
        split at ok
        · rename_i ready
          rw [connect,ite_eq_left ⟨ready.1,ready.2.1,ready.2.2,rfl⟩]
          simpa only [List.map_append,List.map_singleton,List.append_assoc,List.singleton_append]
            using ih (xs ++ [b]) p ok
        · contradiction

section
universe u
variable {F : Type u} (receiver sender : L)
local notation "Reader" => Endpoint L B (Option (List B))

/-- A failed frame, including a failed rendezvous in its reader, prevents
the receiver from proceeding to the rest of the request. -/
theorem runAgainst_readFrames_recv {G : Type} (read : L → G → Reader) (l : L) (k : List B → Endpoint L (List B) Bool)
    (f : G) (fs : List G) (q : Endpoint L B A) :
    (runAgainst receiver sender ((Endpoint.recv l k).readFrames read (f :: fs)) q).bind Prod.fst =
      match runAgainst receiver sender (read l f) q with
      | some (some m,r) => ((runAgainst receiver sender ((k m).readFrames read fs) r).bind Prod.fst).map (m :: ·)
      | _ => none := by
  rw [readFrames,runAgainst_bind]
  cases runAgainst receiver sender (read l f) q with
  | none => rfl
  | some pair =>
    obtain ⟨_|m,r⟩ := pair
    · rfl
    simp only [Option.bind_some,runAgainst_bind]
    cases runAgainst receiver sender ((k m).readFrames read fs) r with
    | none => rfl
    | some pair => obtain ⟨_,_⟩ := pair; rfl

private theorem readFrames_cons (l : L) (k : List B → Endpoint L (List B) Bool)
    (r : Reader) (rs : List Reader) (p : Endpoint L B A) (ms : List (List B)) :
    (runAgainst receiver sender (readFrames (fun _ f => f) (.recv l k) (r :: rs)) p).bind Prod.fst =
      some ms ↔ ∃ m q rest, runAgainst receiver sender r p = some (some m,q) ∧
        (runAgainst receiver sender (readFrames (fun _ f => f) (k m) rs) q).bind Prod.fst =
          some rest ∧ ms = m :: rest := by
  rw [runAgainst_readFrames_recv]
  cases runAgainst receiver sender r p with
  | none => simp
  | some pair =>
    obtain ⟨_|m,q⟩ := pair
    · simp
    simp only [Option.map_eq_some_iff,Option.some.injEq,Prod.mk.injEq]
    constructor
    · rintro ⟨rest,h,rfl⟩
      exact ⟨m,q,rest,⟨rfl,rfl⟩,h,rfl⟩
    · rintro ⟨_,_,rest,⟨rfl,rfl⟩,h,rfl⟩
      exact ⟨rest,h,rfl⟩

/-- If the initial frame cannot be empty, stopping before its first bit
precludes a complete transcript at every budget, including zero. -/
theorem readFrames_stopped {L B A : Type} [DecidableEq L] (receiver sender : L)
    (k : List B → Endpoint L (List B) Bool) (fs : List (Endpoint L B (Option (List B))))
    (test : List B → Bool) (required : test [] = false) (limit : Nat) (a : A) :
    (runAgainst receiver sender (readFrames (fun _ f => f) (.recv sender k)
      (receiveUntil sender test limit [] :: fs)) (.done a)).bind Prod.fst = none := by
  rw [readFrames,runAgainst_bind]
  cases limit <;> simp [receiveUntil,required,runAgainst]

/-- A restriction on each reader carries through an adaptive request.
Every allowed reply must leave the same peer continuation. -/
theorem readFrames_filter (small large : F → Reader) (allowed : List B → Prop)
    (one : ∀ f m (p q : Endpoint L B A),
      runAgainst receiver sender (small f) p = some (some m,q) ↔
      runAgainst receiver sender (large f) p = some (some m,q) ∧ allowed m)
    (req : Endpoint L (List B) Bool) (fs : List F) (p : Endpoint L B A) (ms : List (List B)) :
    (runAgainst receiver sender (readFrames (fun _ f => f) req (fs.map small)) p).bind Prod.fst =
      some ms ↔
    (runAgainst receiver sender (readFrames (fun _ f => f) req (fs.map large)) p).bind Prod.fst =
      some ms ∧ ∀ m ∈ ms, allowed m := by
  induction req generalizing fs p ms with
  | done ok => cases ok <;> simp [readFrames,runAgainst]; grind
  | send l d req ih =>
    rw [readFrames,readFrames,runAgainst_bind,runAgainst_bind]
    cases runAgainst receiver sender (sendAll l d) p with
    | none => simp
    | some x => exact ih fs _ ms
  | recv l k ih =>
    cases fs with
    | nil => simp [readFrames,runAgainst]
    | cons f fs =>
      rw [List.map_cons,List.map_cons,readFrames_cons,readFrames_cons]
      simp only [one,ih]
      constructor
      · rintro ⟨m,q,r,⟨ok,fit⟩,⟨more,fits⟩,rfl⟩
        exact ⟨⟨m,q,r,ok,more,rfl⟩,List.forall_mem_cons.mpr ⟨fit,fits⟩⟩
      · rintro ⟨⟨m,q,r,ok,more,rfl⟩,fits⟩
        exact ⟨m,q,r,⟨ok,(List.forall_mem_cons.mp fits).1⟩,
          ⟨more,(List.forall_mem_cons.mp fits).2⟩,rfl⟩

end

/-- A smaller budget stops exactly after its last permitted bit. This
also holds for a stalled peer or a reply that never parses. -/
theorem receiveUntil_take (test : List B → Bool) (n k : Nat) (le : k ≤ n)
    (xs : List B) (p : Endpoint L B A) :
    (connect here peer (receiveUntil peer test k xs) p).1 =
      (connect here peer (receiveUntil peer test n xs) p).1.take k := by
  induction k generalizing n xs p with
  | zero => cases p <;> simp [receiveUntil,connect]
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      rw [receiveUntil,receiveUntil]
      split
      · cases p <;> simp [connect]
      · cases p with
        | done | recv => rfl
        | send l b q =>
          rw [connect,connect]
          split
          · simp only [List.take_succ_cons,ih n (Nat.le_of_succ_le_succ le)]
          · rfl

end

end Verity.Endpoint

namespace Verity.ChallengePrefix
variable {B A : Type}

theorem padded_length {xs pad : List B} (short : xs.length ≤ pad.length) :
    (xs ++ pad.drop xs.length).length = pad.length := by
  rw [List.length_append,List.length_drop]
  exact Nat.add_sub_of_le short

theorem read_full (decode : List B → Option A) {xs pad : List B}
    (len : xs.length = pad.length) : read decode pad xs = decode xs := by
  rw [read,len,ite_eq_left (Nat.le_refl _),List.drop_eq_nil_of_le (Nat.le_refl _),List.append_nil]

theorem read_take (decode : List B → Option A) {xs pad : List B}
    (len : xs.length = pad.length) (n : Nat) :
    read decode pad (xs.take n) = read decode pad (xs.take n ++ pad.drop n) := by
  by_cases h : n ≤ xs.length
  · have short : n ≤ pad.length := by omega
    have size := padded_length (xs := xs.take n) (pad := pad) (by rw [List.length_take_of_le h]; exact short)
    rw [List.length_take_of_le h] at size
    rw [read_full decode size,read,List.length_take_of_le h,ite_eq_left short]
  · rw [List.drop_eq_nil_of_le (by omega : pad.length ≤ n),List.append_nil]

theorem read_spec (decode : List B → Option A) (encode : A → List B) (pad xs : List B)
    (back : ∀ bs : List B, bs.length = pad.length → (decode bs).map encode = some bs) :
    (read decode pad xs).map encode =
      if xs.length ≤ pad.length then some (xs ++ pad.drop xs.length) else none := by
  unfold read
  split
  · exact back _ (padded_length ‹_›)
  · rfl

/-- Evaluation on a partially supplied tape is independent of the
chosen completion exactly when full evaluations agree on that prefix.
Every completion can be selected as its own padding. -/
theorem padding_iff (reply : List B → A) (n total : Nat) :
    (∀ xs pad : List B, xs.length = total → pad.length = total →
      reply (xs.take n ++ pad.drop n) = reply xs) ↔
    (∀ xs ys : List B, xs.length = total → ys.length = total →
      xs.take n = ys.take n → reply xs = reply ys) := by
  constructor
  · intro xsFull xs ys hx hy same
    rw [← xsFull xs ys hx hy, same, List.take_append_drop]
  · intro same xs pad hx hp
    by_cases fits : n ≤ total
    · have len : (xs.take n).length = n := by simp [hx, fits]
      apply same _ _ _ hx
      · exact List.take_left' len
      · rw [List.length_append, len, List.length_drop, hp, Nat.add_sub_of_le fits]
    · rw [List.take_of_length_le (by omega : xs.length ≤ n),
        List.drop_eq_nil_of_le (by omega : pad.length ≤ n),List.append_nil]

/-- Equal prefixes of bits identify the same sequence of complete
blocks. Widths need only agree up to this cut. -/
theorem blocks {xs ys : List (List B)} (n : Nat)
    (widths : (xs.take n).map List.length = (ys.take n).map List.length)
    (same : xs.flatten.take (xs.take n).flatten.length =
      ys.flatten.take (xs.take n).flatten.length) :
    xs.take n = ys.take n := by
  induction n generalizing xs ys with
  | zero => simp
  | succ n ih =>
    cases xs <;> cases ys <;> simp at widths ⊢
    rename_i x xs y ys
    obtain ⟨len,rest⟩ := widths
    simp only [List.take_succ_cons,List.flatten_cons,List.length_append] at same
    have cut (a b : List B) (k : Nat) :
        (a ++ b).take (a.length + k) = a ++ b.take k := by
      simp [List.take_append,List.take_of_length_le (Nat.le_add_right a.length k)]
    rw [cut,len,cut] at same
    have xy := congrArg (List.take x.length) same
    rw [List.take_left, len, List.take_left] at xy
    subst y
    exact ⟨rfl, ih (by simpa using rest) (List.append_cancel_left same)⟩

/-- With public challenge boundaries, agreement through the first
j challenges suffices for equality at the corresponding bit cut.
Only the two histories being compared have to decode successfully. -/
theorem reply_prefix {C : Type} (draws : C → List (List B)) (reply : C → A)
    {x y : C} {widths : List Nat} (j : Nat)
    (left : (draws x).map List.length = widths)
    (right : (draws y).map List.length = widths)
    (same : (draws x).flatten.take (widths.take j).sum =
      (draws y).flatten.take (widths.take j).sum)
    (causal : (draws x).take j = (draws y).take j → reply x = reply y) :
    reply x = reply y := by
  apply causal
  apply blocks j
  · rw [List.map_take,List.map_take,left,right]
  · rw [List.length_flatten,List.map_take,left]
    exact same

/-- At a block boundary, filling the missing suffix of the flattened
tape has the same effect as completing the sequence of challenges. -/
theorem complete_mixed {C : Type} {draws : C → List (List B)} {fit : C → Prop}
    {widths : List Nat} (read : List B → Option C)
    (mix : ∀ x y, fit x → fit y → ∀ j, ∃ d, fit d ∧ draws d = (draws x).take j ++ (draws y).drop j)
    (shape : ∀ x, fit x → (draws x).map List.length = widths)
    (back : ∀ x, fit x → read (draws x).flatten = some x)
    {x y : C} (fx : fit x) (fy : fit y) (j : Nat) :
    ∃ d, fit d ∧ draws d = (draws x).take j ++ (draws y).drop j ∧
      (read (((draws x).take j).flatten ++ (draws y).flatten.drop ((draws x).take j).flatten.length)).getD y = d := by
  obtain ⟨d,fd,e⟩ := mix x y fx fy j
  refine ⟨d,fd,e,?_⟩
  have len : ((draws x).take j).flatten.length = ((draws y).take j).flatten.length := by
    rw [List.length_flatten,List.length_flatten,List.map_take,List.map_take,shape x fx,shape y fy]
  have cut : (draws y).flatten.drop ((draws y).take j).flatten.length = ((draws y).drop j).flatten := by
    conv => lhs; rw [← List.take_append_drop j (draws y),List.flatten_append]
    simp
  rw [len,cut,← List.flatten_append,← e,back d fd]
  rfl

end Verity.ChallengePrefix
