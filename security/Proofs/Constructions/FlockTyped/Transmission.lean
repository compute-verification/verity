module

public import Mathlib.Data.List.Forall2
public import constructions.FlockTyped.Transmission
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

theorem Follows.transmit {p : Endpoint L V α} {t : List (Delivery L V)} {a : α}
    (h : Follows l p t a) (codec : ReadsFrames encode (L := L) read) :
    Follows l (p.transmit encode read) (t.flatMap (Delivery.expand encode)) (some a) := by
  induction h with
  | done => exact .done _
  | @send d v p t x ne _ ih =>
    rw [Endpoint.transmit, List.flatMap_cons]
    exact (follows_sendAll ne (encode v)).bind ih
  | @recv s v k t x ne _ ih =>
    rw [Endpoint.transmit, List.flatMap_cons]
    exact (codec l s ne v).bind ih
  | @skip s d v p t x ns nd _ ih =>
    rw [List.flatMap_cons, Delivery.expand]
    generalize encode v = bs
    induction bs with
    | nil => exact ih
    | cons b bs more => exact .skip ns nd more

/-- Match the supplied readers to incoming deliveries in order. -/
def ReadsLog [DecidableEq L] {F : Type} (l : L)
    (read : L → F → Endpoint L B (Option (List B))) (fs : List F)
    (t : List (Delivery L (List B))) : Prop :=
  List.Forall₂ (fun e f => Follows l (read e.src f) (e.expand id) (some e.value))
    (t.filter (fun e => decide (l = e.dst))) fs

/-- Each reader is responsible only for its own incoming frame. The
message endpoint can choose its continuation from the received value. -/
theorem Follows.readFrames [DecidableEq L] {F : Type}
    {p : Endpoint L (List B) Bool} {t : List (Delivery L (List B))} {ok : Bool}
    (h : Follows l p t ok) {read : L → F → Endpoint L B (Option (List B))} {fs : List F}
    (valid : ReadsLog l read fs t) :
    Follows l (p.readFrames read fs) (t.flatMap (Delivery.expand id))
      (if ok then some (receivedBy l t) else none) := by
  unfold ReadsLog at valid
  induction h generalizing fs with
  | done => exact .done _
  | @send d v p t x ne _ ih =>
    simp only [List.filter_cons,ne,decide_false,Bool.false_eq_true,ite_false] at valid
    simp only [Endpoint.readFrames,List.flatMap_cons,receivedBy,List.filterMap_cons,ne,ite_false]
    exact (follows_sendAll ne v).bind (ih valid)
  | @recv s v k t x ne _ ih =>
    simp only [List.filter_cons,decide_true,ite_true] at valid
    cases valid with
    | cons first rest =>
      rw [Endpoint.readFrames,List.flatMap_cons]
      apply first.bind
      apply (ih rest).map
      cases x <;> simp [receivedBy]
  | @skip s d v p t x ns nd _ ih =>
    simp only [List.filter_cons,nd,decide_false,Bool.false_eq_true,ite_false] at valid
    have tail := ih valid
    simp only [List.flatMap_cons,Delivery.expand,id_eq,receivedBy,List.filterMap_cons,nd,ite_false]
    clear valid
    induction v with
    | nil => exact tail
    | cons b bs more => exact .skip ns nd more

/-- With matching readers at each party, an interruption exposes exactly
the allowed prefix of the expanded message log, including partial frames. -/
theorem readFrames_prefix [DecidableEq L] {F : Type}
    {p : L → Endpoint L (List B) Bool} {t : List (Delivery L (List B))} {ok : L → Bool}
    (h : ∀ l, Follows l (p l) t (ok l))
    {read : L → L → F → Endpoint L B (Option (List B))} {fs : L → List F}
    (valid : ∀ l, ReadsLog l (read l) (fs l) t)
    (allow : Delivery L B → Bool) :
    let u := t.flatMap (Delivery.expand id)
    (executePrefix (fun l => (p l).readFrames (read l) (fs l)) (u.map Delivery.src) allow).1 =
      u.takeWhile allow := by
  intro u
  have ran := (execute_iff (fun l => (h l).readFrames (valid l)) u _).mpr ⟨fun _ => rfl,rfl⟩
  exact executePrefix_takeWhile ran allow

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
      u.take n := by
  intro u
  have localPrefix : ∀ l, traffic l (u.take n) <+: traffic l u := by
    intro l
    refine ⟨traffic l (u.drop n), ?_⟩
    rw [traffic, traffic, ← List.filter_append, List.take_append_drop]
    rfl
  obtain ⟨q, ran⟩ := (prefix_iff (fun l => (h l).transmit codec) _).mpr localPrefix
  rw [← List.map_take]
  simp only [execute] at ran
  split at ran
  · exact congrArg Prod.fst (Option.some.inj ran)
  · contradiction

end

theorem Delivery.length_expand {n : Nat} (width : ∀ v, (encode v).length = n)
    (t : List (Delivery L V)) : (t.flatMap (Delivery.expand encode)).length = t.length * n := by
  induction t with
  | nil => simp
  | cons e t ih =>
    rw [List.flatMap_cons, List.length_append, ih, Delivery.expand, List.length_map, width,
      List.length_cons, Nat.succ_mul, Nat.add_comm]

/-- Forget boundaries between outgoing messages. Incoming message
boundaries are retained because they can determine the continuation. -/
def fragment : Endpoint L (List B) α → Endpoint L (List B) α
  | .done x => .done x
  | .recv l k => .recv l fun m => fragment (k m)
  | .send l bs q => bs.foldr (fun b => .send l [b]) (fragment q)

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
