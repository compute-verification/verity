module

public import evidence.Reference.Recursion
public import security.Proofs.Protocols.Padding

@[expose] public section

set_option autoImplicit false
namespace Rounds.Normalized
open Verity
variable {I : Inputs} {p v : Party} {n : Nat} (reply : List Message → Option Message)
section Runtime
variable (provide : Nat → Provider I Id)

/-- Sample the verifier's scheduled requests, checking the same widths
    as the runtime. A complete tape can be sampled before any replies. -/
def verifierTape (start : Nat) (slots : List (Slot I p v)) : Option Tape :=
  ((slots.zipIdx start).filterMap fun (s,i) =>
    s.challenge?.map fun c => (challenge v [] c).respond (provide i) []).mapM id

/-- An arbitrary prefix-dependent prover and the actual verifier. -/
def answer (p : Party) (i : Nat) (r : Round I) (xs : List Message) : Id (Option Message) :=
  if r.party == p then reply xs else r.respond (provide i) xs

private theorem readAll (h : History) :
    (List.range h.size).mapM (fun i => h[i]?.join) = h.toList.mapM id := by
  have eq : (List.range h.size).map (fun i => h[i]?.join) = h.toList := by
    apply List.ext_getElem
    · simp
    intro i hi hj
    simp [Array.getElem?_eq_getElem (show i < h.size by simpa using hj)]
  conv => rhs; rw [←eq]
  rw [List.mapM_map]
  rfl

private theorem step (send : Nat → Round I → List Message → Id (Option Message)) (h : History) (r : Round I)
    (all : r.dependencies = List.range h.size) :
    (RoundList.step send h r).run.toList.mapM id =
      (h.toList.mapM id).bind fun xs =>
        (send h.size r xs).run.map (xs ++ [·]) := by
  unfold RoundList.step Round.dispatch
  rw [all,readAll]
  cases e : h.toList.mapM id <;>
    simp only [Id.run_bind,Id.run_pure,Array.toList_push,List.mapM_append,e] <;> simp
  rename_i xs
  cases (send h.size r xs).run <;> rfl

private theorem runSlots (different : p ≠ v) (h : History)
    {slots : List (Slot I p v)} {rs : Tape} (given : verifierTape provide h.size slots = some rs) :
    let rounds := (slots.zipIdx h.size).map (fun (s,i) => s.round i)
    let out := (rounds.foldlM (RoundList.step (answer reply provide p)) h).run
    out.size = h.size + slots.length ∧
    out.toList.mapM id = (h.toList.mapM id).bind (fun xs => fill reply slots xs rs rs) := by
  induction slots generalizing h rs with
  | nil => simp [fill]
  | cons s ss ih =>
    let h' := (RoundList.step (answer reply provide p) h (s.round h.size)).run
    have size : h'.size = h.size + 1 := by
      unfold h' RoundList.step
      simp only [Id.run_bind,Id.run_pure,Array.size_push]
    have read := step (answer reply provide p) h (s.round h.size) (by cases s <;> rfl)
    simp only [verifierTape,List.zipIdx_cons,List.filterMap_cons] at given
    obtain ⟨tail,ok,eq⟩ : ∃ tail, verifierTape provide h'.size ss = some tail ∧
        ∀ xs, (answer reply provide p h.size (s.round h.size) xs).run.bind
            (fun m => fill reply ss (xs ++ [m]) tail tail) =
          fill reply (s :: ss) xs rs rs := by
      rw [size]
      cases s with
      | reply => exact ⟨rs,given,fun _ => by simp [answer,Slot.round,fill,Id.run]⟩
      | challenge c active =>
        simp only [Slot.challenge?,Option.map_some,List.mapM_cons,id_eq,Option.bind_eq_bind,
          Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at given
        obtain ⟨r,get,tail,more,rfl⟩ := given
        refine ⟨tail,more,fun xs => ?_⟩
        have atSlot : (answer reply provide p h.size (Slot.round h.size
            (Slot.challenge (p := p) c active)) xs).run = some r := by
          simp only [answer,Slot.round,challenge,beq_iff_eq,Ne.symm different,
            ↓reduceIte,Id.run]
          exact get
        rw [atSlot]
        simp [fill]
    have rest := ih h' ok
    simp only [List.zipIdx_cons,List.map_cons,List.foldlM_cons,Id.run_bind,List.length_cons]
    rw [← size,show h.size + (ss.length+1) = h'.size + ss.length by omega]
    refine ⟨rest.1,rest.2.trans ?_⟩
    change h'.toList.mapM id = _ at read
    rw [read]
    cases h.toList.mapM id with
    | none => rfl
    | some xs =>
      simp only [Option.bind_some]
      rw [← eq]
      cases (answer reply provide p h.size (s.round h.size) xs).run <;> rfl

private theorem read_input (input : List Message) :
    (input.map some).toArray.toList.mapM id = some input := by
  simp only [List.mapM_map,Function.comp_def,id_eq]
  exact (List.mapM_pure (m := Option) (l := input) (f := id)).trans (by simp)

/-- The ordinary round loop on the padded schedule with arbitrary
    prefix-dependent replies. The public inputs fill the first n
    positions. Missing messages prevent the final decision. -/
theorem runtime (a : Normalized I p v n) (different : p ≠ v)
    (input : List Message) (len : input.length = n) {rs : Tape}
    (given : verifierTape provide n a.slots = some rs) :
    let h := (input.map some).toArray
    let out := (a.protocol.foldlM (RoundList.step (answer reply provide p)) h).run
    out.toList.mapM id = (fill reply a.slots input rs rs).map
      (fun xs => xs ++ [[a.decide xs]]) := by
  let h := (input.map some).toArray
  have size : h.size = n := by simp [h,len]
  have initial : h.toList.mapM id = some input := read_input input
  have run := runSlots reply provide different h (slots := a.slots) (rs := rs) (by rwa [size])
  dsimp only at run
  rw [size,initial] at run
  simp only [protocol,List.foldlM_append,List.foldlM_cons,List.foldlM_nil,Id.run_bind,Id.run_pure]
  rw [step _ _ _ (by rw [run.1]; rfl), run.2]
  simp [answer,verdict,Ne.symm different,Round.respond, Rounds.PrivateInput.respond,Id.run]
  cases fill reply a.slots input rs rs <;> rfl

-- A reached reference round either aborts or produces the required
-- width. An inactive reply needs no private input and supplies zeros.
private theorem canonical_reply (s : Slot I p v) (xs : List Message) (m : Message) (i : Nat)
    (ok : (s.round i).respond (provide i) xs = some m) :
    s.canonical xs m = true := by
  cases s with
  | challenge c _ =>
    change ((provide i c.1 : Option Message).bind
      (fun bits => if bits.length = c.2 then some bits else none)) = some m at ok
    obtain ⟨r,_,h⟩ := Option.bind_eq_some_iff.mp ok
    split at h <;> try contradiction
    cases h
    simp_all [Slot.canonical]
  | reply w req active f =>
    have eq := congrArg Id.run ok
    cases on : active xs <;> simp only [Slot.round,Round.respond, Rounds.PrivateInput.respond,on,Id.run_bind,
      Id.run_pure,Bool.false_eq_true,ite_false,ite_true] at eq
    · cases eq; simp [Slot.canonical]
    · obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp eq
      obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp ok
      unfold Message.sized at h
      split at h <;> try contradiction
      cases h
      simp_all [Slot.canonical]

private theorem read_length {h : History} {xs : List Message}
    (read : h.toList.mapM id = some xs) : xs.length = h.size := by
  rw [← Array.length_toList (xs := h)]
  generalize h.toList = l at *
  induction l generalizing xs with
  | nil => simp at read; simp [read]
  | cons m ms ih =>
    simp only [List.mapM_cons,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
      Option.some.injEq] at read
    obtain ⟨_,_,_,e,rfl⟩ := read
    simp [ih e]

private theorem reference (slots : List (Slot I p v)) (h : History) :
    let rounds := (slots.zipIdx h.size).map (fun (s,i) => s.round i)
    let send := fun i (r : Round I) xs => r.respond (provide i) xs
    let out := (rounds.foldlM (RoundList.step send) h).run
    out.size = h.size + slots.length ∧
    ∀ xs, out.toList.mapM id = some xs →
      h.toList.mapM id = some (xs.take h.size) ∧
      ((slots.zipIdx h.size).all fun (s,i) => xs[i]?.any (s.canonical (xs.take i))) = true := by
  let send := fun i (r : Round I) xs => r.respond (provide i) xs
  induction slots generalizing h with
  | nil =>
    refine ⟨rfl,fun xs seen => ⟨?_,rfl⟩⟩
    change h.toList.mapM id = some xs at seen
    rw [← read_length seen,List.take_length]
    exact seen
  | cons s ss ih =>
    let h' := (RoundList.step send h (s.round h.size)).run
    have size : h'.size = h.size+1 := by
      unfold h' RoundList.step
      simp only [Id.run_bind,Id.run_pure,Array.size_push]
    have rest := ih h'
    simp only [List.zipIdx_cons,List.map_cons,List.foldlM_cons,Id.run_bind,List.length_cons,List.all_cons]
    rw [← size,show h.size + (ss.length+1) = h'.size + ss.length by omega]
    refine ⟨rest.1,fun xs ok => ?_⟩
    obtain ⟨read,tail⟩ := rest.2 xs ok
    have advance := step send h (s.round h.size) (by cases s <;> rfl)
    rw [size,advance] at read
    obtain ⟨ys,prior,e⟩ := Option.bind_eq_some_iff.mp read
    obtain ⟨m,arrived,eq⟩ := Option.map_eq_some_iff.mp e
    have len := read_length prior
    have first := congrArg (List.take h.size) eq
    have last := congrArg (fun zs => zs[h.size]?) eq
    simp [← len] at first last
    rw [List.take_take,Nat.min_eq_left (Nat.le_succ _)] at first
    simp [← len,← first,← last,canonical_reply provide s ys m h.size arrived,prior,tail]

/-- The reference verifier accepts precisely when every reserved
    message was produced and the source accepts the projection. All
    width checks and zero padding follow from the reference rounds.
    A missing reply can block this schedule despite live execution
    reaching an independent decision. -/
theorem reference_iff (g : Protocol I (Fin n) Unit (.publicCoin p v))
    (input : List Message) (len : input.length = n) :
    let a := Normalize.schedule g
    let h := (input.map some).toArray
    let send := fun i (r : Round I) ms => r.respond (provide i) ms
    let before := (a.protocol.dropLast.foldlM (RoundList.step send) h).run
    let out := (a.protocol.foldlM (RoundList.step send) h).run
    out.back? = some (some [true]) ↔
      ∃ xs, before.toList.mapM id = some xs ∧
        (Normalize.replay g (fun i => input[i.val]?.getD [])).run (a.project xs) =
          some ((fun _ => [true]),[]) := by
  intro a h send
  have size : h.size = n := by simp [h,len]
  have initial : h.toList.mapM id = some input := read_input input
  have ref := reference provide a.slots h
  dsimp only at ref
  rw [size] at ref
  simp only [protocol,List.dropLast_concat,List.foldlM_append,List.foldlM_cons,List.foldlM_nil,
    Id.run_bind,Id.run_pure]
  rw [RoundList.step,Id.run_bind,Id.run_pure,Array.back?_push,Round.dispatch]
  simp only [verdict]
  rw [← ref.1,readAll]
  generalize result : List.mapM (m := Option) (id (α := Option Message)) _ = received
  cases received with
  | none => simp
  | some ys =>
    obtain ⟨start,canonical⟩ := ref.2 ys result
    rw [initial,Option.some.injEq] at start
    have width := read_length result
    rw [ref.1] at width
    have ok : a.canonical ys = true := by simp [canonical,Normalized.canonical,Normalized.canonicalSlots,width]
    have same : (fun i : Fin n => input[i.val]?.getD []) = (fun i : Fin n => ys[i.val]?.getD []) := by
      funext i
      rw [start,List.getElem?_take_of_lt i.isLt]
    simp only [send,Round.respond, Rounds.PrivateInput.respond,Id.run_pure,Option.some.injEq,
      List.cons.injEq,and_true,exists_eq_left',same]
    exact Normalize.replay_iff g ys ok

end Runtime
end Rounds.Normalized
