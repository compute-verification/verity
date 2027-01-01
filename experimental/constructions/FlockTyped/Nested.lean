module

public import constructions.FlockTyped.Frame

/-! List boundaries on delivered buffers. One scan step per leading one
runs the child reader. A failed child prevents all later reads. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Verity.Circuit Rounds
open Shape (axis batch)
open scoped Program

local notation "Bit" => (axis 1)

abbrev cursor (n : Nat) := (Bit).sum (buffer n)

variable {n : Nat}

def remaining (s : (cursor n).Pos → Bool) : Option ((buffer n).Pos → Bool) :=
  if s (.inl 0) then none else some (s ∘ Sum.inr)

/-- Skip a length-prefixed block of fixed-width items. -/
def block (n w : Nat) : Program BoolGate (buffer n) (cursor n) :=
  withFields w (.ret (.id _)) ≫ .ret (.right _ (.id _))

def skipBlock (w : Nat) (m : Message) : Option Message :=
  (read m).bind fun (c, body) =>
    if c*w ≤ body.length then some (body.drop (c*w)) else none

def delivered (n : Nat) (m : Message) := input n m.length m

theorem block_eq (w : Nat) (m : Message) (fit : m.length ≤ n) :
    remaining ((block n w).run @BoolGate.eval id (delivered n m)) =
      (skipBlock w m).map (delivered n) := by
  have h := congrArg (Option.map (fun z => z.2.2))
    (withFields_read w (O := buffer n) (.ret (.id _)) m fit)
  unfold block delivered
  rw [Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id]
  refine Eq.trans ?_ (Eq.trans h ?_)
  · generalize (withFields w (n := n) (O := buffer n) (.ret (.id _))).run @BoolGate.eval id (input n m.length m) = out
    unfold remaining decodeFields
    simp only [Function.comp_def]
    split <;> rfl
  · unfold skipBlock
    cases read m with
    | none => rfl
    | some pair =>
      simp only [Option.bind_some, Program.run_ret, Program.inputs_id]
      split <;> rfl

def next (p : Program BoolGate (buffer n) (cursor n)) :
    Program BoolGate (cursor n) (cursor n) :=
  .branch (.inl 0) (.ret (.id _)) (.ret (.right _ (.id _)) ≫ p)

theorem next_eq (p : Program BoolGate (buffer n) (cursor n)) (s : (cursor n).Pos → Bool) :
    remaining ((next p).run @BoolGate.eval id s) =
      (remaining s).bind fun x => remaining (p.run @BoolGate.eval id x) := by
  rw [next, Program.run_branch, Program.run_ret, Program.inputs_id, Program.run_seq,
    Program.run_ret, Program.inputs_right, Program.inputs_id]
  unfold remaining
  split <;> simp_all [Function.comp_def]

def loopStep (p : Program BoolGate (buffer n) (cursor n)) :
    Program BoolGate ((cursor n).sum Bit) ((cursor n).sum Bit) :=
  .branch (.inr 0)
    (.let (next p) (.left _ (.id _)) (.ret (.append (.right _ (.id _)) (.left _ (.right _ (.id _))))))
    (.ret (.id _))

theorem loopStep_eq (p : Program BoolGate (buffer n) (cursor n)) (s : (cursor n).Pos → Bool) (b : Bool) :
    (loopStep p).run @BoolGate.eval id (Sum.elim s (fun _ => b)) ∘ Sum.inl =
      if b then (next p).run @BoolGate.eval id s else s := by
  rw [loopStep, Program.run_branch, Program.run_let, Program.inputs_left, Program.inputs_id,
    Program.run_ret, Program.inputs_pair, Program.inputs_right, Program.inputs_id,
    Program.run_ret, Program.inputs_id]
  cases b <;> rfl

def Holds (s : (cursor n).Pos → Bool) (r : Option Message) : Prop :=
  remaining s = r.map (delivered n) ∧ ∀ m, r = some m → m.length ≤ n

def Advances (p : Program BoolGate (buffer n) (cursor n)) (r : Message → Option Message) : Prop :=
  ∀ m : Message, m.length ≤ n → Holds (p.run @BoolGate.eval id (delivered n m)) (r m)

theorem advances_block (n w : Nat) : Advances (block n w) (skipBlock w) := by
  intro m fit
  refine ⟨block_eq w m fit, ?_⟩
  intro u hu
  simp only [skipBlock, read_eq] at hu
  split at hu <;> simp only [Option.bind_some, Option.bind_none] at hu
  · split at hu
    · cases hu
      simp
      omega
    · contradiction
  · contradiction

variable {p : Program BoolGate (buffer n) (cursor n)} {r : Message → Option Message}

theorem Advances.next (hp : Advances p r) {s : (cursor n).Pos → Bool} {a : Option Message}
    (hs : Holds s a) :
    Holds ((Frame.next p).run @BoolGate.eval id s) (a.bind r) := by
  unfold Holds
  rw [next_eq, hs.1]
  cases a with
  | none => simp
  | some m => exact hp m (hs.2 m rfl)

/-- Chaining readers passes the first suffix to the second reader.
On failure the second reader is skipped. -/
theorem Advances.seq {q : Program BoolGate (buffer n) (cursor n)} {t : Message → Option Message}
    (hp : Advances p r) (hq : Advances q t) :
    Advances (p ≫ Frame.next q) (fun m => (r m).bind t) := by
  intro m fit
  rw [Program.run_seq]
  exact hq.next (hp m fit)

def times (r : Message → Option Message) : Nat → Option Message → Option Message
  | 0, a => a
  | c+1, a => times r c (a.bind r)

theorem scan_eq (hp : Advances p r) (k c : Nat) (bound : c ≤ k)
    {s : (cursor n).Pos → Bool} {a : Option Message} (hs : Holds s a) :
    Holds ((Program.scan k (loopStep p)).run @BoolGate.eval id
      (Sum.elim s fun (i,_) => decide (i.val < c)) ∘ Sum.inl) (times r c a) := by
  induction k generalizing c s a with
  | zero =>
    have : c = 0 := by omega
    subst c
    exact hs
  | succ k ih =>
    let state := (loopStep p).run @BoolGate.eval id
      (Sum.elim s fun _ => decide (0 < c)) ∘ Sum.inl
    change Holds ((Program.scan k (loopStep p)).run @BoolGate.eval id
      (Sum.elim state fun (i,_) => decide (i.val+1 < c)) ∘ Sum.inl) _
    unfold state
    rw [loopStep_eq]
    cases c with
    | zero =>
      simp only [Nat.not_lt_zero, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact ih 0 (Nat.zero_le _) hs
    | succ c =>
      simp only [Nat.zero_lt_succ, Nat.succ_lt_succ_iff, decide_true, ↓reduceIte, times]
      exact ih c (by omega) (hp.next hs)

/-- Ignore the binary digits after locating the delimiter. The scan
uses the original unary mask as its enable bits. -/
def strip (O : Shape) : (k : Nat) → Wiring (result O k) O
  | 0 => .id _
  | k+1 => .right _ (strip O k)

theorem strip_eq (O : Shape) (k : Nat) (x : (result O k).Pos → Bool) :
    Program.feed (strip O k) x = (unpack O k x).2 := by
  induction k with
  | zero => exact Program.inputs_id x
  | succ k ih =>
    erw [strip, Program.inputs_right, ih]
    rfl

def beginList (n : Nat) : Program BoolGate (search n) (cursor n) :=
  locate (delimiter (.ret (.id _))) (n.log2+1) ≫ .ret (strip _ _)

theorem beginList_eq (m : Message) (fit : m.length ≤ n) :
    Holds ((beginList n).run @BoolGate.eval id (start n (ones m) m)) ((read m).map Prod.snd) := by
  have size := Nat.le_trans (ones_le m) fit
  rw [beginList, Program.run_seq, Program.run_ret, strip_eq,
    locate_eq _ _ _ _ size fit (Nat.lt_of_le_of_lt size Nat.lt_log2_self)]
  simp only [delimiter_eq _ _ (by simp; omega : (m.drop (ones m)).length ≤ n),
    Program.run_ret, Program.inputs_id]
  unfold Holds remaining delivered
  simp only [read_eq, List.length_drop, List.drop_drop, Sum.elim_inl, decide_eq_true_eq]
  split <;> split <;> try omega
  · simp
  · simp [Function.comp_def]
    omega

/-- Stop after at most k entries, retaining the suffix at that boundary. -/
def seek (k : Nat) (hk : k ≤ n) (p : Program BoolGate (buffer n) (cursor n)) :
    Program BoolGate (buffer n) (cursor n) :=
  .let (prepare n ≫ header n) (.id _) <| .ret (join n) ≫
    .let (beginList n) (.id _) (.ret (.append (.right _ (.id _))
      (.ofFn (O := .prod (axis k) Bit) fun i => .inl (.inl (flag (i.1.castLE hk))))) ≫ Program.scan k (loopStep p) ≫
      .ret (.left _ (.id _)))

def loop (p : Program BoolGate (buffer n) (cursor n)) := seek n (Nat.le_refl n) p

def skipList (r : Message → Option Message) (m : Message) : Option Message :=
  times r (ones m) ((read m).map Prod.snd)

theorem Advances.seek (hp : Advances p r) (k : Nat) (hk : k ≤ n) :
    Advances (Frame.seek k hk p) (fun m => times r (min k (ones m)) ((read m).map Prod.snd)) := by
  intro m fit
  rw [Frame.seek, delivered, Program.run_let, Program.inputs_id, Program.run_seq (prepare n) (header n),
    prepare_eq, Program.run_seq, Program.run_ret, join_eq, Program.run_let, Program.inputs_id]
  simp only [Program.run_seq, Program.run_ret, Program.inputs_id,
    Program.inputs_pair, Program.inputs_right, Sum.elim_inr]
  have mask : Program.feed (Wiring.ofFn (I := (search n).sum (cursor n))
      (O := .prod (axis k) Bit) fun i => .inl (.inl (flag (i.1.castLE hk))))
      (Sum.elim (start n (ones m) m) ((beginList n).run @BoolGate.eval id (start n (ones m) m))) =
      fun (i,_) => decide (i.val < min k (ones m)) := by
    funext i
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    change decide (i.1.val < ones m) = decide (i.1.val < min k (ones m))
    simp only [decide_eq_decide]
    omega
  rw [mask]
  erw [Program.run_seq, Program.run_ret, Program.inputs_left, Program.inputs_id]
  exact scan_eq hp k _ (Nat.min_le_left _ _) (beginList_eq m fit)

theorem Advances.loop (hp : Advances p r) : Advances (Frame.loop p) (skipList r) := by
  intro m fit
  have h := hp.seek n (Nat.le_refl n) m fit
  dsimp only at h
  rw [Nat.min_eq_right (Nat.le_trans (ones_le m) fit)] at h
  exact h

theorem Advances.read (hp : Advances p r) (m : Message) (fit : m.length ≤ n) :
    (remaining (p.run @BoolGate.eval id (delivered n m))).map (contents n) = r m := by
  obtain ⟨eq, bound⟩ := hp m fit
  rw [eq]
  cases h : r m with
  | none => rfl
  | some rest =>
    simp only [Option.map_some, delivered, contents_input rest (bound rest h)]

/-- Advance past a single field with no length header. -/
def fixed (n w : Nat) : Program BoolGate (buffer n) (cursor n) :=
  field n w ≫ .ret (.append (.left _ (.id _)) (.right _ (.right _ (.id _))))

def skipFixed (w : Nat) (m : Message) : Option Message :=
  if w ≤ m.length then some (m.drop w) else none

theorem advances_fixed (n w : Nat) : Advances (fixed n w) (skipFixed w) := by
  intro m fit
  rw [fixed, delivered, Program.run_seq, field_eq _ _ fit, Program.run_ret, Program.inputs_pair,
    Program.inputs_left, Program.inputs_right, Program.inputs_right, Program.inputs_id, Program.inputs_id]
  simp only [Holds, remaining, skipFixed, Sum.elim_inl, Sum.elim_inr, decide_eq_true_eq]
  by_cases h : w ≤ m.length
  · simp [h, Nat.not_lt.mpr h, delivered, Function.comp_def]
    omega
  · simp [h, Nat.lt_of_not_ge h]

/-- A complete reply has neither a failed read nor a remaining delivered bit. -/
def complete (p : Program BoolGate (buffer n) (cursor n)) : Program BoolGate (buffer n) Bit :=
  p ≫ .branch (.inl 0) (.ret (.left _ (.id _)))
    (.ret (.ofFn fun _ => .inr (source flag 0))) ≫ .prim .not

theorem Advances.complete (hp : Advances p r) (m : Message) (fit : m.length ≤ n) :
    (Frame.complete p).run @BoolGate.eval id (delivered n m) 0 = decide (r m = some []) := by
  obtain ⟨eq, bound⟩ := hp m fit
  unfold Frame.complete
  rw [Program.run_seq, Program.run_seq, Program.run_branch, Program.run_ret,
    Program.inputs_left, Program.inputs_id, Program.run_ret, Program.run_prim]
  generalize p.run @BoolGate.eval id (delivered n m) = s at *
  unfold remaining at eq
  split at eq
  · rename_i fail
    cases hr : r m <;> simp_all [BoolGate.eval]
  · rename_i ok
    cases hr : r m with
    | none => simp [hr] at eq
    | some t =>
      simp only [hr, Option.map_some, Option.some.injEq] at eq
      have first := congrFun eq (source flag 0)
      simp only [ok, id_eq, Bool.false_eq_true, ↓reduceIte, BoolGate.eval, Program.feed, Function.comp_apply]
      erw [Wiring.get_ofFn]
      rw [Function.comp_apply] at first
      rw [first]
      cases n with
      | zero =>
        have ht := bound t hr
        simp at ht
        simp [ht, delivered, source, input]
      | succ n =>
        cases t <;> simp [delivered, source, input, flag]

/-- Rewire the i-th field from a parsed block. The caller checks the
failure bit and the count before using these wires. -/
def item (n w i : Nat) (O : Shape) : Wiring (fieldsOutput n O) (axis w) :=
  .ofFn fun j => .inl ((strip (buffer n) (n.log2+1)).get (source raw (1 + (i*w + j.val))))

theorem item_eq {O : Shape} (p : Program BoolGate (buffer n) O) (w i : Nat) (m : Message) (fit : m.length ≤ n) :
    let reader := withFields w p
    Program.feed (item n w i O) (reader.run @BoolGate.eval id (delivered n m)) =
      padded w ((m.drop (ones m + 1)).drop (i*w)) := by
  have h := afterOnes_eq (O := buffer n) (.ret (.id _)) m fit
  rw [Program.run_ret, Program.inputs_id] at h
  dsimp only [withFields, delivered]
  rw [Program.run_seq, Program.run_let, Program.inputs_id, Program.run_ret, Program.inputs_id]
  funext j
  unfold Program.feed item
  erw [Function.comp_apply, Wiring.get_ofFn, Sum.elim_inl]
  have eq := strip_eq (buffer n) (n.log2+1)
    ((afterOnes (n := n) (O := buffer n) (.ret (.id _))).run @BoolGate.eval id (input n m.length m))
  rw [h] at eq
  have atBit := congrFun eq (source raw (1 + (i*w + j.val)))
  rw [Program.feed, Function.comp_apply] at atBit
  rw [atBit]
  dsimp only
  rw [raw_eq _ _ (by simp; omega)]
  simp [padded, List.getElem?_drop, Nat.add_assoc]

/-- The extra delivery flag distinguishes a full field from one with trailing bits. -/
def exactField (w : Nat) : Program BoolGate (buffer (w+1)) ((Bit).sum (axis w)) :=
  .let (complete (fixed (w+1) w)) (.id _)
    (.ret (.append (.right _ (.id _)) (.left _ (.ofFn fun i => raw i.castSucc))))

private theorem complete_fixed (w : Nat) (m : Message) :
    (complete (fixed (w+1) w)).run @BoolGate.eval id (delivered (w+1) m) 0 =
      decide (m.length = w) := by
  have clip : delivered (w+1) m = delivered (w+1) (m.take (w+1)) := by
    funext i
    match i with
    | .inl _ => rfl
    | .inr (.inl i) => simp [delivered, input]; omega
    | .inr (.inr i) => simp [delivered, input, padded, i.isLt]
  rw [clip, (advances_fixed (w+1) w).complete (m.take (w+1)) (by simp; omega)]
  unfold skipFixed
  simp only [List.length_take]
  split <;> simp [List.drop_eq_nil_iff] <;> omega

def runCheck (p : Program BoolGate (buffer n) Bit) (x : (buffer n).Pos → Bool) : Bool :=
  match Program.deserialize (Op := BoolGate) (I := buffer n) (O := Bit) p.serialize with
  | none => false
  | some q => q.run @BoolGate.eval id x 0

theorem runCheck_eq (p : Program BoolGate (buffer n) Bit) (x : (buffer n).Pos → Bool) :
    runCheck p x = p.run @BoolGate.eval id x 0 := by
  simp only [runCheck, Program.deserialize_serialize]

def exactCount (w count : Nat) : Bool :=
  runCheck (complete (fixed (w+1) w)) (input (w+1) count [])

theorem exactCount_eq (w count : Nat) : exactCount w count = decide (count = w) := by
  have same : input (w+1) count [] = delivered (w+1) (List.replicate count false) := by
    funext i
    match i with
    | .inl _ => rfl
    | .inr (.inl i) => simp [delivered, input]
    | .inr (.inr i) => simp [delivered, input, padded, List.getElem?_replicate]; split <;> rfl
  simp only [exactCount, runCheck_eq, same, complete_fixed, List.length_replicate]

theorem exactField_eq (w : Nat) (m : Message) :
    (exactField w).run @BoolGate.eval id (delivered (w+1) m) =
      Sum.elim (fun _ => decide (m.length = w)) (padded w m) := by
  rw [exactField, Program.run_let, Program.inputs_id, Program.run_ret, Program.inputs_pair,
    Program.inputs_right, Program.inputs_id, Program.inputs_left]
  funext i
  match i with
  | .inl j =>
    have : j = 0 := Subsingleton.elim ..
    subst j
    rw [Sum.elim_inl, Sum.elim_inl, Sum.elim_inr, complete_fixed]
  | .inr i =>
    rw [Sum.elim_inr, Sum.elim_inr]
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    rfl

def lastFlag : (n : Nat) → (stream n).Pos
  | 0 => .inl 0
  | n+1 => .inr (Fin.last n, 0)

def allPresent (n : Nat) : Program BoolGate (buffer (n+1)) Bit :=
  exactField n ≫
    .ret (.ofFn (Sum.elim Sum.inl (fun p => .inr p.1))) ≫
    header n ≫ .ret (.ofFn fun _ => lastFlag n)

theorem allPresent_eq (n : Nat) (flags : Message) :
    (allPresent n).run @BoolGate.eval id (delivered (n+1) flags) 0 = true ↔
      flags.length = n ∧ n ≤ ones flags := by
  have feed : Program.feed (I := (Bit).sum (axis n)) (O := stream n)
      (.ofFn (Sum.elim Sum.inl (fun p => .inr p.1)))
      (Sum.elim (fun _ => decide (flags.length = n)) (padded n flags)) =
      scanBits n (decide (flags.length = n)) flags := by
    funext i
    unfold Program.feed
    erw [Function.comp_apply, Wiring.get_ofFn]
    cases i <;> rfl
  simp only [allPresent, Program.run_seq, exactField_eq, Program.run_ret, feed]
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  cases n with
  | zero =>
    change decide (flags.length = 0) = true ↔ _
    simp
  | succ n =>
    rw [lastFlag, header_eq]
    simp [Nat.succ_le_iff]

def readBits (w : Nat) (m : Message) : Option (Bits w) :=
  match Program.deserialize (Op := BoolGate) (I := buffer (w+1)) (O := (Bit).sum (axis w))
    (exactField w).serialize with
  | none => none
  | some p =>
    let y := p.run @BoolGate.eval id (delivered (w+1) m)
    if y (.inl 0) then some (y ∘ Sum.inr) else none

theorem readBits_eq (w : Nat) (m : Message) :
    readBits w m = if m.length = w then some (padded w m) else none := by
  simp only [readBits, Program.deserialize_serialize, exactField_eq,
    Sum.elim_inl, decide_eq_true_eq, Function.comp_def, Sum.elim_inr]

def readExact (w : Nat) (m : Message) : Option Message :=
  (readBits w m).map List.ofFn

theorem readExact_eq (w : Nat) (m : Message) :
    readExact w m = if m.length = w then some m else none := by
  rw [readExact, readBits_eq]
  split
  · rename_i h
    rw [Option.map_some, padded_eq w m (by omega), List.take_of_length_le (by omega)]
  · rfl

end Constructions.FlockTyped.Frame
