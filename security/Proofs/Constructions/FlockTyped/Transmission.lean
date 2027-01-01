module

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

end Verity.Endpoint
