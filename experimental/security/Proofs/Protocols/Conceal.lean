import security.Proofs.Protocols.Normalize

set_option autoImplicit false
namespace Rounds.Recursion
variable {I : Inputs} {p v : Party} {n : Nat} {commit : Commit}

private theorem restored {g : Protocol I} {seen : List Nat} {i k : Nat}
    {s w xs : List Message} (ok : restore v seen commit g i k s w = some xs) :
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

theorem check_conceal {g : Protocol I} {schedule : List (I v Message × Nat)}
    {issued : VerifierRounds g v schedule} {coins : Nat → I p Message} {a : Concealed I p v n}
    (built : conceal p v g issued coins commit n = .ok a) :
    a.check = relation v g n commit := by
  simp only [conceal] at built
  repeat' first | contradiction | split at built
  all_goals cases built; rfl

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
  intro a
  rw [check_conceal built,relation,Option.any_eq_true]
  apply exists_congr
  intro xs
  apply and_congr_right
  intro opened
  have size : xs.length = n + a.slots.length := by
    simp only [openTranscript,Option.bind_eq_bind,Option.bind_eq_some_iff,
      guard,Option.pure_def,Option.some.injEq] at opened
    obtain ⟨_,ok,ys,hy,rfl⟩ := opened
    have enough : n ≤ s.length := by split at ok <;> simp_all
    simp [List.length_take,Nat.min_eq_left enough,restored hy,Normalized.protocol,a]
  simp only [accepts,Normalized.protocol,List.getLast?_concat,verdict]
  rw [← size,allInputs]
  change (some [a.decide xs] == some [true]) = true ↔ _
  simp only [beq_iff_eq,Option.some.injEq,List.cons.injEq,and_true]
  exact ⟨fun h => let ok := a.canonical_of_decide xs h
                  ⟨ok,(Normalize.replay_iff g xs ok).mp h⟩,
    fun h => (Normalize.replay_iff g xs h.1).mpr h.2⟩

end Rounds.Recursion
