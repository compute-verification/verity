import Proofs.Constructions.FlockTyped.Verify
import evidence.Constructions.Flows.Flow

/-! **The deployed session checks of a one-table session, one by one** (`verify_one_iff`): `Flock.verify` accepts
exactly when the session has one table, the record decodes, its public words pass the setup's check (S8), `fast100`
serves m, there is one proof file per rep stream and the record lists exactly their digests (S17), and both reps'
`verifyRep` accept with one cap (S18). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock


theorem forIn_list_ok {α ε : Type} (g : α → Except ε Unit) : ∀ L : List α,
    (forIn L PUnit.unit fun x _ => do g x; pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔
      ∀ x ∈ L, g x = .ok ()
  | [] => by simp; rfl
  | a :: L => by
    rw [List.forIn_cons]
    cases h : g a with
    | error e =>
      simp only [h, List.mem_cons, forall_eq_or_imp, reduceCtorEq, false_and, iff_false]
      rintro ⟨⟩
    | ok u =>
      have ih := forIn_list_ok g L
      simp only [List.mem_cons, forall_eq_or_imp, h, true_and]
      exact ih

theorem forIn_arr_ok {α ε : Type} (g : α → Except ε Unit) (L : Array α) :
    (forIn L PUnit.unit fun x _ => do g x; pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔
      ∀ x ∈ L.toList, g x = .ok () := by
  rw [← Array.forIn_toList]; exact forIn_list_ok g L.toList

theorem forIn_ite_list_ok {α ε : Type} (c : α → Bool) (e : α → ε) : ∀ L : List α,
    (forIn L PUnit.unit fun x _ => if c x = true then do throw (e x); pure (ForInStep.yield PUnit.unit)
      else pure (ForInStep.yield PUnit.unit) : Except ε PUnit) = .ok PUnit.unit ↔ L.all (fun x => !c x) = true
  | [] => by simp; rfl
  | a :: L => by
    rw [List.forIn_cons]
    have ih := forIn_ite_list_ok c e L
    cases h : c a
    · simp only [h, Bool.false_eq_true, ite_false, List.all_cons, Bool.not_false, Bool.true_and]; exact ih
    · simp only [h, ite_true, List.all_cons, Bool.not_true, Bool.false_and, Bool.false_eq_true, iff_false]
      rintro ⟨⟩


theorem ite_throw_ok {ε β : Type} (c : Bool) (e : ε) (k : Except ε β) (b : β) :
    ((if c = true then (do throw e; k) else k) : Except ε β) = .ok b ↔ c = false ∧ k = .ok b := by
  cases c <;> simp [throw, throwThe, MonadExceptOf.throw, bind, Except.bind]

theorem mapM_one_ok {α β ε : Type} (f : α → Except ε β) (a : α) (bs : Array β) :
    #[a].mapM f = .ok bs ↔ ∃ b, f a = .ok b ∧ bs = #[b] := by
  rw [Array.mapM_eq_mapM_toList]
  cases h : f a <;> simp [List.mapM_cons, h, bind, Except.bind, pure, Except.pure, Functor.map, Except.map, eq_comm]

theorem punit_ok {ε : Type} (x : Except ε PUnit) (P : Prop) : (∃ a, x = .ok a ∧ P) ↔ x = .ok PUnit.unit ∧ P :=
  ⟨fun ⟨_, h, p⟩ => ⟨h, p⟩, fun ⟨h, p⟩ => ⟨_, h, p⟩⟩

theorem match_some_ok {ε β : Type} (o : Option β) (e : ε) (b : β) :
    (match o with | some s => pure s | none => throw e : Except ε β) = .ok b ↔ o = some b := by
  cases o <;> simp [throw, throwThe, MonadExceptOf.throw, pure, Except.pure]

theorem forIn_ite_arr_ok {α ε : Type} (c : α → Bool) (e : α → ε) (L : Array α) :
    (forIn L PUnit.unit fun x _ => if c x = true then do throw (e x); pure (ForInStep.yield PUnit.unit)
      else pure (ForInStep.yield PUnit.unit) : Except ε PUnit) = .ok PUnit.unit ↔ L.toList.all (fun x => !c x) = true := by
  rw [← Array.forIn_toList]; exact forIn_ite_list_ok c e L.toList

theorem forIn_one_ok {ε : Type} (g : ℕ → Except ε (ForInStep PUnit)) :
    (forIn [:1] PUnit.unit fun i _ => g i) = .ok PUnit.unit ↔ ∃ r, g 0 = .ok r := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simp only [Std.Legacy.Range.size, List.range']
  cases h : g 0 with
  | error e => simp [h, bind, Except.bind]
  | ok r => cases r <;> simp [h, bind, Except.bind, pure, Except.pure]

/-- **The deployed verdict on a one-table session, check by check.** -/
theorem verify_one_iff (spec : SessionSpec) (st : Setup) (text : String) (proofs : Array ByteArray) :
    Flock.verify spec #[st] text proofs = .ok () ↔ spec.tables.size = 1 ∧ ∃ sess sch c,
      Record.decode spec text = .ok sess ∧ fast100 st.m = some sch ∧
      (forIn (#[st].zip sess.publics) PUnit.unit fun x _ => do x.1.publics x.2; pure (ForInStep.yield PUnit.unit)) =
        (.ok PUnit.unit : Except String PUnit) ∧
      proofs.size = spec.repStreams.size ∧ sess.proofSha.size = spec.repStreams.size ∧
      (spec.repStreams.all fun x => sess.proofSha.any fun y => y.1 == x.2.2) = true ∧
      ((spec.repStreams.zip proofs).toList.all fun x =>
        !(Option.map (fun x => x.2) (Array.find? (fun y => y.1 == x.1.2.2) sess.proofSha) !=
          some (hexOf (spec.dg x.2)))) = true ∧
      verifyRep spec st sch sess 0 0 proofs[0]! = .ok c ∧ verifyRep spec st sch sess 0 1 proofs[1]! = .ok c := by
  unfold Flock.verify Flock.verifyFiles
  dsimp only
  by_cases c0 : (#[st].size != spec.tables.size || #[st].size == 0) = true
  · rw [ite_eq_left c0]
    exact ⟨fun h => (by cases h), fun h => absurd c0 (by simp [h.1])⟩
  rw [ite_eq_right c0]
  have ht : spec.tables.size = 1 := by simp at c0; omega
  have fast : ∀ b, (match fast100 st.m with
      | some sch => pure sch
      | none => throw (toString "m = " ++ₕ toString st.m ++ₕ toString ": no fast100 schedule") : Except String _) =
      .ok b ↔ fast100 st.m = some b := fun b => by
    cases fast100 st.m <;> simp [throw, throwThe, MonadExceptOf.throw, pure, Except.pure]
  have one : (#[st] : Array Setup).size = 1 := rfl
  simp only [ht, true_and, Verity.Local.bind_eq_ok, ite_throw_ok, mapM_one_ok, punit_ok, forIn_ite_arr_ok, one, forIn_one_ok,
    bne_eq_false_iff_eq, Bool.or_eq_false_iff, Bool.not_eq_false']
  constructor
  · rintro ⟨sess, hd, hp, _, ⟨sch, hf, rfl⟩, hn, ⟨hs, ha⟩, hh, ⟨-, c₀, h₀, c₁, h₁, hc, -⟩, -⟩
    have hc : c₀ = c₁ := FlockSoundness.Refine.bytes_eq_of_beq (by simpa [bne] using hc)
    subst hc
    exact ⟨sess, sch, c₀, hd, (fast sch).1 hf, hp, hn, hs, ha, hh, h₀, h₁⟩
  · rintro ⟨sess, sch, c, hd, hf, hp, hn, hs, ha, hh, h₀, h₁⟩
    exact ⟨sess, hd, hp, _, ⟨sch, (fast sch).2 hf, rfl⟩, hn, ⟨hs, ha⟩, hh, ⟨_, c, h₀, c, h₁, by simp [bne, show (c == c) = true from beq_self_eq_true c.data], rfl⟩, rfl⟩

end Constructions.FlockTyped.Deployed
