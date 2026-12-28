import security.Proofs.InputComplexity

/-! Finite search for task input complexity. A budget of K input bits
    also bounds the number of copies. The first copy has to read the
    frame of z, so this same F cannot finish on an empty inbox. -/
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
  | _, [] => some ⟨[],0,0,0⟩
  | 0, _ => none
  | fuel+1, x :: pending => do
    let h ← run x
    guard (h.2.work ≤ c)
    let some (out :: msgs) := decode h.2.sent | none
    let rest ← execute run c fuel (deliver pending msgs)
    return rest.prepend x out h

variable {F : Description} {c K : Nat} {r : Result}

private theorem sound {f : Nat} {pending : List Word}
    (ok : execute F.run c f pending = some r) : Executes F c pending r := by
  induction f generalizing pending r with
  | zero => cases pending <;> simp [execute] at ok; exact ok ▸ .done
  | succ f ih =>
    cases pending with
    | nil => simp [execute] at ok; exact ok ▸ .done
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
              exact .step a b (decode_iff.mp d) (ih run)
        · simp [a,b,guard,failure] at ok

private theorem needs_input {x : Word} {h : Snapshot BitOp}
    (run : F.run x = some h) (ne : x ≠ []) : F.run [] = none := by
  suffices ∀ q : State BitOp, q.feed x = some h → q.feed [] = none by
    unfold Description.run at *
    split at run
    · contradiction
    · exact this _ run
  intro q
  induction q with
  | done => cases x <;> simp_all [State.feed]
  | input _ src _ _ => cases src <;> intro <;> rfl
  | output _ _ ih => exact ih ()
  | invalid => intro; rfl

private theorem complete {pending : List Word} (noEmpty : F.run [] = none)
    (ok : Executes F c pending r) {f : Nat} (fits : r.inputs ≤ f) :
    execute F.run c f pending = some r := by
  induction ok generalizing f with
  | done => cases f <;> rfl
  | @step x xs h out msgs rest ran small sent _ ih =>
    have pos : 0 < x.length := by
      cases x with
      | nil => rw [noEmpty] at ran; contradiction
      | cons => simp
    change x.length + rest.inputs ≤ f at fits
    cases f with
    | zero => omega
    | succ f =>
      have read := decode_iff.mpr sent
      simp [execute,ran,small,guard,read,ih (f := f) (by omega)]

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

private def bounded (run : Word → Option (Snapshot BitOp)) (c K : Nat) (z x : Word) :
    Option Result := do
  let r ← execute run c K [frame z ++ x]
  if r.inputs ≤ K then some r else none

/-- Count every inbox bit and stop at the requested total input bound. -/
def runWithin (F : Description) (c K : Nat) := bounded (prepare F) c K

theorem runWithin_iff {z x : Word} :
    runWithin F c K z x = some r ↔ Run F c z x r ∧ r.inputs ≤ K := by
  constructor
  · intro h
    simp only [runWithin,bounded,prepare_eq,bind,Option.bind_eq_some_iff,Option.ite_none_right_eq_some,Option.some.injEq] at h
    obtain ⟨r,ok,le,rfl⟩ := h
    exact ⟨sound ok,le⟩
  · rintro ⟨ok,le⟩
    have noEmpty : F.run [] = none := by
      cases ok with
      | step ran _ _ _ =>
        apply needs_input ran
        unfold frame
        cases z.length <;> simp [number]
    simp [runWithin,bounded,prepare_eq,complete noEmpty ok le,le]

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

/-- Exclude advice that cannot fit any first inbox. This is independent
    of task success and does not select advice separately on each draw. -/
def candidates (runs : List W) (x : W → Word) (K : Nat) :=
  let floor := runs.foldr (fun w n => min (x w).length n) K
  (words (K-floor)).filter fun z => (frame z).length + floor ≤ K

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

private def wins (run : Word → Word → Option Result) (x : W → Word)
    (Q : W → Word → Bool) (z : Word) (w : W) :=
  match run z (x w) with
  | some r => Q w r.output
  | none => false

def score (F : Description) (c K : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Bool) (z : Word) :=
  runs.countP (wins (runWithin F c K) x Q z)

/-- A Boolean test for IC ≤ K. One z must work on at least t draws. -/
def search (F : Description) (c K : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Bool) (t : Nat) : Bool :=
  let run := runWithin F c K
  t == 0 || (candidates runs x K).any fun z => atLeast (wins run x Q z) runs t

theorem score_eq (F : Description) (c K : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Bool) (z : Word) :
    score F c K runs x Q z = hits runs (fun w =>
      ∃ r, Run F c z (x w) r ∧ r.inputs ≤ K ∧ Q w r.output = true) := by
  symm
  apply hits.count
  intro w
  simp only [← and_assoc,← runWithin_iff]
  unfold wins
  cases runWithin F c K z (x w) <;> simp

theorem search_iff (F : Description) (c K : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Bool) (t : Nat) :
    search F c K runs x Q t = true ↔ IC_le F c runs x (fun w y => Q w y = true) t K := by
  classical
  have counting := score_eq F c K runs x Q
  unfold score at counting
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
  obtain ⟨r,ok,le,_⟩ := of_decide_eq_true win
  have cost : (frame z).length + (x w).length ≤ K := by
    cases ok with
    | step =>
      simp only [Result.prepend,List.length_append] at le
      omega
  have floor : runs.foldr (fun u n => min (x u).length n) K ≤ (x w).length := by
    clear h counting
    induction runs with
    | nil => contradiction
    | cons a as ih =>
      rw [List.foldr_cons]
      rcases List.mem_cons.mp hw with rfl | mem
      · exact Nat.min_le_left _ _
      exact Nat.le_trans (Nat.min_le_right _ _) (ih mem)
  have size : z.length ≤ (frame z).length := by simp [frame]
  exact List.mem_filter.mpr ⟨listed (by omega),decide_eq_true (by omega)⟩

/-- None rules out every budget through K, with no claim above that cap. -/
def minimumThrough (F : Description) (c K : Nat) (runs : List W) (x : W → Word)
    (Q : W → Word → Bool) (t : Nat) :=
  (List.range (K+1)).find? fun b => search F c b runs x Q t

theorem minimumThrough_correct (F : Description) (c K : Nat) (runs : List W)
    (x : W → Word) (Q : W → Word → Bool) (t : Nat) :
    let feasible := IC_le F c runs x (fun w y => Q w y = true) t
    match minimumThrough F c K runs x Q t with
    | some b => b ≤ K ∧ feasible b ∧ ∀ a, a < b → ¬feasible a
    | none => ∀ b, b ≤ K → ¬feasible b := by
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
