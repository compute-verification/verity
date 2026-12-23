import security.Properties.Reference.Recursion
import security.Proofs.Protocols.Normalize
import verity.protocols.proof.Recursion

set_option autoImplicit false
namespace Rounds.Recursion
variable {I : Inputs} {p v : Party} {n : Nat} {commit : Commit}

private theorem restored {S : Type 1} {g : List S} {ch : S → Bool} {seen : Nat → Bool} {i k : Nat}
    {s w xs : List Message} (ok : restore ch seen commit g i k s w = some xs) :
    xs.length = g.length := by
  induction g generalizing i k s w xs with
  | nil =>
    simp only [restore] at ok
    split at ok <;> cases ok
    rfl
  | cons r rs ih =>
    simp only [restore] at ok
    repeat' first | contradiction | split at ok
    all_goals
      obtain ⟨ys,rec,rfl⟩ := Option.map_eq_some_iff.mp ok
      simp [ih rec]

private theorem allInputs (xs : List Message) :
    (List.range xs.length).mapM (xs[·]?) = some xs := by
  have eq : (List.range xs.length).map (xs[·]?) = xs.map some := by
    apply List.ext_getElem
    · simp
    intro i hi hj
    simp [List.getElem?_eq_getElem (show i < xs.length by simpa using hj)]
  have h := congrArg (List.mapM (m := Option) id) eq
  simp only [List.mapM_map,Function.comp_def,id_eq] at h
  exact h.trans ((List.mapM_pure (m := Option) (l := xs) (f := id)).trans (by simp))

private theorem slots_restore (apart : p ≠ v) (slots : List (Normalized.Slot I p v))
    (seen : Nat → Bool) (c : Commit) (i k : Nat)
    (all : ∀ j, i ≤ j → j < i + slots.length → seen j = true) (s w : List Message) :
    restore (fun r : Round I => r.party == v) seen c
        ((slots.zipIdx i).map (fun (a,j) => a.round j)) i k s w =
      restore (fun a => a.coins.isSome) (fun _ => true) c slots i k s w := by
  induction slots generalizing i k s w with
  | nil => rfl
  | cons a l ih =>
    have here := all i (Nat.le_refl _) (by simp)
    have tail : ∀ j, i + 1 ≤ j → j < i + 1 + l.length → seen j = true :=
      fun j h hj => all j (by omega) (by simp; omega)
    have sender : ((a.round i).party == v) = a.coins.isSome := by
      cases a <;> simp [Normalized.Slot.round,Normalized.Slot.coins,challenge,apart]
    simp only [List.zipIdx_cons,List.map_cons,restore,here,sender,Bool.not_true,Bool.and_false,
      Bool.false_eq_true,ite_false, ih (i+1) k tail, ih (i+1) (k+1) tail]

theorem open_graph (a : Normalized I p v n) (apart : p ≠ v) (c : Commit) (s w : List Message) :
    a.openTranscript c s w = openTranscript v a.protocol n c s w := by
  have all : ∀ j, n ≤ j → j < n + a.slots.length → (reads v a.protocol).contains j = true := by
    intro j _ hj
    apply List.contains_iff_mem.mpr
    apply List.mem_flatMap.mpr
    exact ⟨verdict v (List.range (n + a.slots.length)) a.decide,
      by simp [Normalized.protocol,verdict],List.mem_range.mpr hj⟩
  unfold Normalized.openTranscript openTranscript
  rw [show a.protocol.dropLast = _ from List.dropLast_concat]
  rw [slots_restore apart a.slots _ c n 0 all]

private theorem normalized_relation (a : Normalized I p v n) (c : Commit) (s w : List Message) :
    relation v a.protocol n c s w = (openTranscript v a.protocol n c s w).any a.decide := by
  unfold relation
  cases opened : openTranscript v a.protocol n c s w with
  | none => rfl
  | some xs =>
    have size : xs.length = n + a.slots.length := by
      simp only [openTranscript,Option.bind_eq_bind,Option.bind_eq_some_iff,
        guard,Option.pure_def,Option.some.injEq] at opened
      obtain ⟨_,ok,ys,hy,rfl⟩ := opened
      have enough : n ≤ s.length := by split at ok <;> simp_all
      simp [List.length_take,Nat.min_eq_left enough,restored hy,Normalized.protocol]
    simp only [Option.any_some,accepts,Normalized.protocol,List.getLast?_concat,verdict]
    rw [← size,allInputs]
    change (some [a.decide xs] == some [true]) = a.decide xs
    cases a.decide xs <;> rfl

/-- The outer proof checks exactly the same relation on all public statements
    and openings, including malformed ones. -/
theorem check_graph {a : Normalized I p v n} {coins : Nat → I p Message}
    {b : Graph.Concealed I p v n} (built : a.conceal coins commit = .ok b) :
    b.check = relation v a.protocol n commit := by
  simp only [Normalized.conceal,Bind.bind,Except.bind,pure,Except.pure,bne_iff_ne] at built
  split at built <;> try contradiction
  rename_i apart
  repeat' first | contradiction | split at built
  cases built
  funext s w
  simp only [normalized_relation,open_graph a apart]

theorem check_conceal {g : Protocol I} {schedule : List (I v Message × Nat)}
    {issued : VerifierRounds g v schedule} {coins : Nat → I p Message} {a : Concealed I p v n}
    (built : conceal p v g issued coins commit n = .ok a) :
    a.check = relation v g n commit := by
  simp only [conceal] at built
  repeat' first | contradiction | split at built
  all_goals cases built; rfl

theorem replay_iff (g : Interaction I p v (Fin n) Unit) (c : Commit) (s w : List Message) :
    let a := normalize g
    relation v a.protocol n c s w = true ↔
      ∃ xs, openTranscript v a.protocol n c s w = some xs ∧ a.canonical xs = true ∧
        (Normalize.replay g (fun i => xs[i.val]?.getD [])).run (a.project xs) =
          some ((fun _ => [true]),[]) := by
  intro a
  rw [normalized_relation,Option.any_eq_true]
  apply exists_congr
  intro xs
  apply and_congr_right
  intro _
  exact ⟨fun h => let ok := a.canonical_of_decide xs h
                  ⟨ok,(Normalize.replay_iff g xs ok).mp h⟩,
    fun h => (Normalize.replay_iff g xs h.1).mpr h.2⟩

/-- Exactly the relation the outer proof must establish. Reconstruct the
    transcript from the public statement and private openings. Replay
    then consumes precisely the active messages of the original graph. -/
theorem relation_iff (g : Interaction I p v (Fin n) Unit) (c : Commit) (s w : List Message)
    {different : p ≠ v} {coins : Nat → I p Message} {b : Concealed I p v n}
    (built : conceal p v (normalize g).protocol ((normalize g).verifierRounds different)
      coins c n = .ok b) :
    let a := normalize g
    b.check s w = true ↔
      ∃ xs, openTranscript v a.protocol n c s w = some xs ∧ a.canonical xs = true ∧
        (Normalize.replay g (fun i => xs[i.val]?.getD [])).run (a.project xs) =
          some ((fun _ => [true]),[]) := by
  rw [check_conceal built]
  exact replay_iff g c s w

end Rounds.Recursion
