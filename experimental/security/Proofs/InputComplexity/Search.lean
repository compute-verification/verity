import security.Proofs.InputComplexity

/-! Exact membership in the task profile. Enumerate the entire advice
    vector as one string of frames. Total input bounds both its length
    and the number of copies in a successful execution. -/
set_option autoImplicit false
namespace Verity.InputComplexity
open Program

private def unpack : Nat → Word → Option (List Word)
  | _, [] => some []
  | 0, _ => none
  | f+1, s => do
    let (n,t) ← Description.parseNumber s
    let rest ← unpack f (t.drop n)
    return t.take n :: rest

private theorem unpack_frames (xs : List Word) (f : Nat) (enough : xs.length ≤ f) :
    unpack f (xs.flatMap frame) = some xs := by
  induction xs generalizing f with
  | nil => cases f <;> rfl
  | cons x xs ih =>
    cases f with
    | zero => simp at enough
    | succ f =>
      have step (s : Word) (ne : s ≠ []) : unpack (f+1) s = (do
          let (n,t) ← Description.parseNumber s
          let rest ← unpack f (t.drop n)
          return t.take n :: rest) := by cases s <;> first | contradiction | rfl
      have ne : number x.length ≠ [] := by cases x.length <;> simp [number]
      rw [List.flatMap_cons,frame,List.append_assoc,step _ (by simp [ne])]
      simp [Description.parseNumber_number,ih f (by simpa using enough)]

private def decode (s : Word) : Option (List Word) := do
  let xs ← unpack s.length s
  if xs.flatMap frame = s then some xs else none

private theorem decode_iff {s : Word} {xs : List Word} :
    decode s = some xs ↔ s = xs.flatMap frame := by
  constructor
  · intro h
    simp only [decode,bind,Option.bind_eq_some_iff,Option.ite_none_right_eq_some,Option.some.injEq] at h
    obtain ⟨ys,_,same,rfl⟩ := h
    exact same.symm
  · rintro rfl
    have len : xs.length ≤ (xs.flatMap frame).length := by
      induction xs with
      | nil => simp
      | cons x xs ih =>
        have h : 0 < (number x.length).length := by cases x.length <;> simp [number]
        simp only [List.flatMap_cons,frame,List.length_append,List.length_cons]
        omega
    unfold decode
    rw [unpack_frames _ _ len]
    simp

private def execute (run : Word → Option (Snapshot BitOp)) (c : Nat) : Nat → List Word → Option Result
  | _, [] => some .empty
  | 0, _ => none
  | fuel+1, x :: pending => do
    let h ← run x
    guard (h.2.work ≤ c)
    let some (out :: msgs) := decode h.2.sent | none
    let rest ← execute run c fuel (deliver pending msgs)
    return rest.prepend x out h

variable {F : Description} {c : Nat} {r : Result}

private theorem sound {f : Nat} {pending : List Word}
    (ok : execute F.run c f pending = some r) :
    Executes F pending r ∧ r.cost.cLoc ≤ c := by
  induction f generalizing pending r with
  | zero => cases pending <;> simp [execute] at ok; exact ok ▸ ⟨.done,Nat.zero_le _⟩
  | succ f ih =>
    cases pending with
    | nil => simp [execute] at ok; exact ok ▸ ⟨.done,Nat.zero_le _⟩
    | cons x xs =>
      rw [execute] at ok
      cases a : F.run x with
      | none => simp [a] at ok
      | some h =>
        by_cases b : h.2.work ≤ c
        · cases d : decode h.2.sent with
          | none => simp [a,b,d] at ok
          | some ys =>
            cases ys with
            | nil => simp [a,b,d] at ok
            | cons out msgs =>
              simp [a,b,d,guard,Option.bind_eq_some_iff] at ok
              obtain ⟨rest,run,rfl⟩ := ok
              obtain ⟨next,cap⟩ := ih run
              exact ⟨.step a (decode_iff.mp d) next, Nat.max_le.mpr ⟨b,cap⟩⟩
        · simp [a,b,guard,failure] at ok

private theorem complete {pending : List Word} (noEmpty : F.run [] = none)
    (ok : Executes F pending r) (cap : r.cost.cLoc ≤ c) {f : Nat} (fits : r.cost.kTot ≤ f) :
    execute F.run c f pending = some r := by
  induction ok generalizing f with
  | done => cases f <;> rfl
  | @step x xs h out msgs rest ran sent _ ih =>
    obtain ⟨small,cap⟩ := Nat.max_le.mp (show max h.2.work rest.cost.cLoc ≤ c from cap)
    have pos : 0 < x.length := by
      cases x with
      | nil => rw [noEmpty] at ran; contradiction
      | cons => simp
    change x.length + rest.cost.kTot ≤ f at fits
    cases f with
    | zero => omega
    | succ f =>
      have read := decode_iff.mpr sent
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
  let r ← execute (prepare F) b.cLoc b.kTot (initial z x)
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
    have run : execute F.run b.cLoc b.kTot (initial z x) = some r := by
      rcases ok.empty_or_requires_input with empty | ne
      · have valid := ok.2
        rw [empty] at valid ⊢
        cases valid
        cases b.kTot <;> rfl
      · exact complete ne ok.2 cap.1 cap.2.2.2
    simp [runWithin,guard,ok.1,prepare_eq,run,cap]

/-- Enumerate each binary string up to the indicated length. -/
def words : Nat → List Word
  | 0 => [[]]
  | n+1 =>
    let w := words n
    [] :: (w.map (false :: ·) ++ w.map (true :: ·))

private theorem listed {n : Nat} {z : Word} (fits : z.length ≤ n) : z ∈ words n := by
  induction n generalizing z with
  | zero => simp [List.eq_nil_of_length_eq_zero (by omega : z.length = 0),words]
  | succ n ih =>
    cases z with
    | nil => simp [words]
    | cons b z =>
      have h := ih (z := z) (by simpa using fits)
      cases b <;> simp [words,h]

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
  exact List.mem_filterMap.mpr ⟨z.flatMap frame,listed (by omega),decode_iff.mpr rfl⟩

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
