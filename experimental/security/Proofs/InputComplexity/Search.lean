module

public import security.Proofs.InputComplexity

/-! Exact membership in the task profile. Enumerate the entire advice
    vector as one string of frames. Total input bounds both its length
    and the number of copies in a successful execution. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

private def readFrame (s : Word) : Option (Word × Word) := do
  let (n,t) ← Description.parseNumber s
  return (t.take n,t.drop n)

private theorem read_frame (x t : Word) : readFrame (frame x ++ t) = some (x,t) := by
  simp [readFrame,frame,Description.parseNumber_number]

private def readPacket (s : Word) : Option (Delivery × Word) := do
  let (d,t) ← Description.parseNumber s
  let (x,u) ← readFrame t
  return ((d,x),u)

private theorem read_packet (x : Delivery) (t : Word) :
    readPacket (packet x ++ t) = some (x,t) := by
  simp [readPacket,packet,Description.parseNumber_number,read_frame]

private def unpack {A : Type} (read : Word → Option (A × Word)) : Nat → Word → Option (List A)
  | _, [] => some []
  | 0, _ => none
  | f+1, s => do
    let (x,t) ← read s
    return x :: (← unpack read f t)

private theorem unpack_ok {A : Type} (read : Word → Option (A × Word)) (encode : A → Word)
    (ok : ∀ x t, read (encode x ++ t) = some (x,t)) (ne : ∀ x, encode x ≠ [])
    (xs : List A) (f : Nat) (enough : (xs.flatMap encode).length ≤ f) :
    unpack read f (xs.flatMap encode) = some xs := by
  induction xs generalizing f with
  | nil => cases f <;> rfl
  | cons x xs ih =>
    have pos := List.length_pos_iff.mpr (ne x)
    rw [List.flatMap_cons,List.length_append] at enough
    cases f with
    | zero => omega
    | succ f =>
      have step (s : Word) (h : s ≠ []) : unpack read (f+1) s = (do
          let (x,t) ← read s
          return x :: (← unpack read f t)) := by cases s <;> first | contradiction | rfl
      rw [List.flatMap_cons,step _ (by simp [ne])]
      simp [ok,ih f (by omega)]

/-- Re-encoding checks lengths, including truncated final fields. -/
private def decode (s : Word) : Option (List Word) := do
  let xs ← unpack readFrame s.length s
  if xs.flatMap frame = s then some xs else none

private theorem decode_iff {s : Word} {xs : List Word} :
    decode s = some xs ↔ s = xs.flatMap frame := by
  constructor
  · intro h
    simp only [decode,bind,Option.bind_eq_some_iff,Option.ite_none_right_eq_some,Option.some.injEq] at h
    obtain ⟨ys,_,same,rfl⟩ := h
    exact same.symm
  · rintro rfl
    have ne (x : Word) : frame x ≠ [] := by cases h : x.length <;> simp [frame,h,number]
    simp [-List.length_flatMap,decode,unpack_ok _ _ read_frame ne xs _ (Nat.le_refl _)]

private def readEmission (s : Word) : Option (Word × List Delivery) := do
  let (out,t) ← readFrame s
  let msgs ← unpack readPacket t.length t
  if emission out msgs = s then some (out,msgs) else none

private theorem read_iff {s out : Word} {msgs : List Delivery} :
    readEmission s = some (out,msgs) ↔ s = emission out msgs := by
  constructor
  · intro h
    simp only [readEmission,bind,Option.bind_eq_some_iff,Option.ite_none_right_eq_some,
      Option.some.injEq,Prod.mk.injEq] at h
    obtain ⟨⟨_,_⟩,_,_,_,same,rfl,rfl⟩ := h
    exact same.symm
  · rintro rfl
    have ne (x : Delivery) : packet x ≠ [] := by cases h : x.1 <;> simp [packet,h,number]
    simp [-List.length_flatMap,readEmission,emission,read_frame,unpack_ok _ _ read_packet ne msgs _ (Nat.le_refl _)]

private def execute (run : Word → Option (Snapshot BitOp)) (c : Nat) : Nat → List Delivery → Option Result
  | _, [] => some .empty
  | 0, _ => none
  | fuel+1, (_,x) :: pending => do
    let h ← run x
    guard (h.2.workWithOutputs ≤ c)
    let (out,msgs) ← readEmission h.2.sent
    let rest ← execute run c fuel (deliver pending msgs)
    return rest.prepend x out h

variable {F : Description} {c : Nat} {r : Result}

private theorem sound {f : Nat} {pending : List Delivery}
    (ok : execute F.run c f pending = some r) :
    Executes F pending r ∧ r.cost.cLoc ≤ c := by
  induction f generalizing pending r with
  | zero => cases pending <;> simp [execute] at ok; exact ok ▸ ⟨.done,Nat.zero_le _⟩
  | succ f ih =>
    cases pending with
    | nil => simp [execute] at ok; exact ok ▸ ⟨.done,Nat.zero_le _⟩
    | cons a xs =>
      obtain ⟨gap,x⟩ := a
      rw [execute] at ok
      cases a : F.run x with
      | none => simp [a] at ok
      | some h =>
        by_cases b : h.2.workWithOutputs ≤ c
        · cases d : readEmission h.2.sent with
          | none => simp [a,b,d] at ok
          | some ys =>
            obtain ⟨out,msgs⟩ := ys
            simp [a,b,d,guard,Option.bind_eq_some_iff] at ok
            obtain ⟨rest,run,rfl⟩ := ok
            obtain ⟨next,cap⟩ := ih run
            exact ⟨.step a (read_iff.mp d) next, Nat.max_le.mpr ⟨b,cap⟩⟩
        · simp [a,b,guard,failure] at ok

private theorem complete {pending : List Delivery} (noEmpty : F.run [] = none)
    (ok : Executes F pending r) (cap : r.cost.cLoc ≤ c) {f : Nat} (fits : r.cost.kTot ≤ f) :
    execute F.run c f pending = some r := by
  induction ok generalizing f with
  | done => cases f <;> rfl
  | @step gap x xs h out msgs rest ran sent _ ih =>
    obtain ⟨small,cap⟩ := Nat.max_le.mp (show max h.2.workWithOutputs rest.cost.cLoc ≤ c from cap)
    have pos : 0 < x.length := by
      cases x with
      | nil => rw [noEmpty] at ran; contradiction
      | cons => simp
    change x.length + rest.cost.kTot ≤ f at fits
    cases f with
    | zero => omega
    | succ f =>
      have read := read_iff.mpr sent
      simp [execute,ran,small,guard,read,ih cap (f := f) (by omega)]

/-- Link once for a whole experiment. Share the initial continuation.
    Feeding a new word always starts from the same empty history. -/
private def prepare (F : Description) : Word → Option (Snapshot BitOp) :=
  match F.link with
  | none => fun _ => none
  | some p => (start BitOp.eval p fun i => (.constant, i == 1)).feed

private theorem prepare_eq (F : Description) : prepare F = F.run := by
  funext x
  unfold prepare Description.run
  cases F.link <;> rfl

/-- The total input cap also supplies the execution fuel. -/
def runWithin (F : Description) (b : Cost) (z x : List Word) : Option Result := do
  guard (z.length = x.length)
  let r ← execute (prepare F) b.cLoc b.kTot (contiguous (initial z x))
  if r.cost.fits b then some r else none

theorem runWithin_iff {z x : List Word} {b : Cost} :
    runWithin F b z x = some r ↔ Run F z x r ∧ r.cost.fits b := by
  constructor
  · intro h
    simp only [runWithin,prepare_eq,guard,bind,Option.bind_eq_some_iff,
      Option.ite_none_right_eq_some,Option.some.injEq] at h
    obtain ⟨_,len,_,ok,cap,rfl⟩ := h
    by_cases same : z.length = x.length
    · exact ⟨⟨same,(sound ok).1⟩,cap⟩
    · simp [same,failure] at len
  · rintro ⟨ok,cap⟩
    have run : execute F.run b.cLoc b.kTot (contiguous (initial z x)) = some r := by
      rcases ok.empty_or_requires_input with empty | ne
      · have valid := ok.2
        rw [empty] at valid ⊢
        change Executes F [] r at valid
        cases valid
        cases b.kTot <;> rfl
      · exact complete ne ok.2 cap.1 cap.2.2.2
    simp [runWithin,guard,ok.1,prepare_eq,run,cap]

variable {W : Type}

/-- Enumerate only enough bits to fill the capacity left by the smallest
    external input. Decode before the draw. Each port gets its own frame. -/
def candidates (runs : List W) (x : W → List Word) (K : Nat) :=
  let floor := runs.foldr (fun w n => min (bits (x w)) n) K
  (words (K-floor)).filterMap decode

private def atLeast (p : W → Bool) : List W → Nat → Bool
  | _, 0 => true
  | [], _+1 => false
  | w :: ws, t+1 => if p w then atLeast p ws t else t < ws.length && atLeast p ws (t+1)

private theorem atLeast_iff (p : W → Bool) (runs : List W) (t : Nat) :
    atLeast p runs t = true ↔ t ≤ runs.countP p := by
  induction runs generalizing t with
  | nil => cases t <;> simp [atLeast]
  | cons w ws ih =>
    cases t with
    | zero => simp [atLeast]
    | succ t =>
      have le : ws.countP p ≤ ws.length := List.countP_le_length
      cases h : p w <;> simp [atLeast, h, ih] <;> omega

private def wins (F : Description) (b : Cost) (x : W → List Word)
    (Q : W → Word → Bool) (z : List Word) (w : W) :=
  match runWithin F b z (x w) with
  | some r => Q w r.output
  | none => false

/-- One fixed vector of advice must work on at least t draws. -/
def search (F : Description) (b : Cost) (runs : List W) (x : W → List Word)
    (Q : W → Word → Bool) (t : Nat) : Bool :=
  t == 0 || (candidates runs x b.kTot).any fun z => atLeast (wins F b x Q z) runs t

theorem search_iff (F : Description) (b : Cost) (runs : List W) (x : W → List Word)
    (Q : W → Word → Bool) (t : Nat) :
    search F b runs x Q t = true ↔ profile F runs x (fun w y => Q w y = true) t b := by
  classical
  have counting (z : List Word) : runs.countP (wins F b x Q z) = hits runs (fun w =>
      ∃ r, Run F z (x w) r ∧ r.cost.fits b ∧ Q w r.output = true) := by
    symm
    apply hits.count
    intro w
    simp only [← and_assoc,← runWithin_iff]
    unfold wins
    cases runWithin F b z (x w) <;> simp
  simp only [search,Bool.or_eq_true,beq_iff_eq,List.any_eq_true,atLeast_iff,counting]
  constructor
  · rintro (rfl | ⟨z,_,h⟩)
    · exact ⟨[],Nat.zero_le _⟩
    · exact ⟨z,h⟩
  rintro ⟨z,h⟩
  by_cases ht : t = 0
  · exact .inl ht
  refine .inr ⟨z,?_,h⟩
  obtain ⟨w,hw,win⟩ := List.countP_pos_iff.mp (Nat.lt_of_lt_of_le (Nat.pos_of_ne_zero ht) h)
  obtain ⟨r,ok,cap,_⟩ := of_decide_eq_true win
  have cost := Nat.le_trans ok.supplied cap.2.2.2
  have floor : runs.foldr (fun u n => min (bits (x u)) n) b.kTot ≤ bits (x w) := by
    clear h counting
    induction runs with
    | nil => contradiction
    | cons a as ih =>
      rw [List.foldr_cons]
      rcases List.mem_cons.mp hw with rfl | mem
      · exact Nat.min_le_left _ _
      exact Nat.le_trans (Nat.min_le_right _ _) (ih mem)
  exact List.mem_filterMap.mpr ⟨z.flatMap frame,mem_words_of_length_le (by omega),decode_iff.mpr rfl⟩

/-- None rules out every budget through b.kTot, with no claim above that cap. -/
def minimumThrough (F : Description) (b : Cost) (runs : List W) (x : W → List Word)
    (Q : W → Word → Bool) (t : Nat) :=
  (List.range (b.kTot+1)).find? fun k => search F { b with kTot := k } runs x Q t

theorem minimumThrough_correct (F : Description) (b : Cost) (runs : List W)
    (x : W → List Word) (Q : W → Word → Bool) (t : Nat) :
    let feasible := fun k => profile F runs x (fun w y => Q w y = true) t { b with kTot := k }
    match minimumThrough F b runs x Q t with
    | some k => k ≤ b.kTot ∧ feasible k ∧ ∀ a, a < k → ¬feasible a
    | none => ∀ k, k ≤ b.kTot → ¬feasible k := by
  dsimp only [minimumThrough]
  split
  · rename_i b h
    have mem := List.mem_of_find?_eq_some h
    have le := List.mem_range.mp mem
    obtain ⟨ok,i,hi,eq,earlier⟩ := List.find?_eq_some_iff_getElem.mp h
    rw [List.getElem_range] at eq
    refine ⟨by omega,(search_iff ..).mp ok,?_⟩
    intro a ha hit
    have no := earlier a (by omega)
    rw [List.getElem_range,(search_iff ..).mpr hit] at no
    contradiction
  · rename_i h
    intro b le hit
    exact List.find?_eq_none.mp h b (List.mem_range.mpr (by omega)) ((search_iff ..).mpr hit)

end Verity.InputComplexity
