import security.Proofs.Examples.Prefix
import security.Proofs.Examples.Continuity

namespace Verity.Example.Chain
open Party Salted

variable {r k n : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (reg : Option (Bits k)) (t : Nat → Transcript commit child)

/-- A public output commitment is part of the original declaration.
    The verifier can read it without replaying the previous prover. -/
def output (a : Transcript commit child) (j : Fin 4) : Bits k :=
  resultCommitment (Period.messages a).declaration.2 j

/-- The verifier reads time forwards, starting at the original registration.
    A link selects one result of the preceding period. -/
def incoming (links : List (Fin 4)) : Nat → Option (Bits k)
  | 0 => reg
  | i+1 => links.reverse[i]?.map (output commit child (t i))

def evidence (links : List (Fin 4)) :=
  let p := system commit child 2
  p.verify (reg,()) (t 0) && links.reverse.zipIdx.all fun (j,i) =>
    p.verify (some (output commit child (t i) j),()) (t (i+1))

/-- One policy on the whole circuit. All periods use their original messages,
    including the original sample choices and attester reports. -/
def verify (links : List (Fin 4)) (group : (diagram links).Gate → Fin n) (c limit : Nat) :=
  (diagram links).policy (fun g => g.val == 0) group c limit &&
    evidence commit child reg t links

theorem evidence_iff (links : List (Fin 4)) :
    evidence commit child reg t links = true ↔ ∀ i, i ≤ links.length →
      (system commit child 2).verify (incoming commit child reg t links i,()) (t i) = true := by
  simp only [evidence,Bool.and_eq_true,List.all_eq_true,Prod.forall,List.mem_zipIdx_iff_getElem?]
  constructor
  · rintro ⟨first,rest⟩ (_|i) hi
    · exact first
    have h : i < links.reverse.length := by simp; omega
    rw [incoming,List.getElem?_eq_getElem h]
    exact rest _ _ (List.getElem?_eq_getElem h)
  · intro ok
    refine ⟨ok 0 (Nat.zero_le _),fun j i hit => ?_⟩
    have h := (List.getElem?_eq_some_iff.mp hit).choose
    rw [List.length_reverse] at h
    have pass := ok (i+1) (by omega)
    rw [incoming,hit] at pass
    exact pass

theorem evidence_nil : evidence commit child reg t [] =
    (system commit child 2).verify (reg,()) (t 0) := by simp [evidence]

theorem evidence_cons (j : Fin 4) (past : List (Fin 4)) :
    evidence commit child reg t (j::past) =
      (evidence commit child reg t past &&
       (system commit child 2).verify (some (output commit child (t past.length) j),
         ()) (t (past.length+1))) := by
  simp [evidence,List.zipIdx_append,List.zipIdx_cons,Bool.and_assoc]

/-- Split the records at any boundary. The next segment uses the same
    verifier, with the selected commitment as its starting input. -/
theorem evidence_append (past : List (Fin 4)) (j : Fin 4) (later : List (Fin 4)) :
    let offset := past.length + 1
    evidence commit child reg t (later ++ j::past) =
      (evidence commit child reg t past &&
       evidence commit child (some (output commit child (t past.length) j))
         (fun i => t (offset+i)) later) := by
  intro offset
  induction later with
  | nil =>
    rw [List.nil_append,evidence_cons]
    rw [evidence_nil]
  | cons a rest ih =>
    rw [List.cons_append,evidence_cons,ih,evidence_cons,Bool.and_assoc]
    rw [List.length_append,List.length_cons,Nat.add_comm rest.length]
    rfl

/-- At any cut, keep the prior decision and the output commitment the
    next period uses. If the link is chosen later, retain the candidate
    outputs. Recheck all groups that gain operations, including their old
    gates. Here labels are restricted from the full partition. Use
    policy_congr to rename earlier blocks without changing membership. -/
theorem verify_append (past : List (Fin 4)) (j : Fin 4) (later : List (Fin 4))
    (group : (diagram (later ++ j::past)).Gate → Fin n) (c limit : Nat) :
    let old := Fin.castLE (grows_append past j later).choose
    let prior := verify commit child reg t past (group ∘ old) c limit
    let root := output commit child (t past.length) j
    verify commit child reg t (later ++ j::past) group c limit =
      ((diagram (later ++ j::past)).incrementalPolicy (diagram past).size prior
         (fun g => g.val == 0) group c limit &&
       evidence commit child (some root) (fun i => t (past.length+1+i)) later) := by
  intro old prior root
  unfold verify
  have growth := grows_append past j later
  rw [evidence_append,← (diagram past).incrementalPolicy_eq growth growth.choose]
  simp only [CircuitDescription.incrementalPolicy,prior,verify,Bool.and_assoc]
  exact congrArg (_ && ·) (Bool.and_left_comm ..)

/-- Each period contributes exactly its own verifier transcript. -/
def seen : (links : List (Fin 4)) → (compose commit child links).order.Seen verifier
  | [] => t 0
  | _::past => (seen past,t (past.length+1))

/-- A verifier transcript determines exactly the records of its periods. -/
theorem seen_eq (l : List (Fin 4)) (a b : Nat → Transcript commit child) :
    seen commit child a l = seen commit child b l ↔ ∀ i, i ≤ l.length → a i = b i := by
  induction l with
  | nil => exact ⟨fun h i hi => by rw [Nat.eq_zero_of_le_zero hi]; exact h,fun f => f 0 (Nat.zero_le _)⟩
  | cons j p ih =>
    constructor
    · intro h i hi
      rcases Nat.eq_or_lt_of_le hi with rfl | earlier
      · exact congrArg Prod.snd h
      exact ih.mp (congrArg Prod.fst h) i (Nat.le_of_lt_succ earlier)
    · exact fun h => Prod.ext (ih.mpr fun i hi => h i (Nat.le_succ_of_le hi)) (h _ (Nat.le_refl _))

/-- Every scheduled transcript has a chronological reading, including
    histories produced by parties that depart from their reference functions. -/
theorem records (links : List (Fin 4)) (h : (compose commit child links).order.Seen verifier) :
    ∃ t, seen commit child t links = h := by
  induction links with
  | nil => exact ⟨fun _ => h,rfl⟩
  | cons j past ih =>
    obtain ⟨t,early⟩ := ih h.1
    let u := fun i => if i ≤ past.length then t i else h.2
    refine ⟨u, Prod.ext ?_ ?_⟩
    · exact ((seen_eq commit child past u t).mpr fun i hi => ite_eq_left hi).trans early
    · exact ite_eq_right (Nat.not_succ_le_self _)

private theorem forward (links : List (Fin 4)) (j : Fin 4) :
    ((compose commit child links).result verifier reg (seen commit child t links)).map
        (resultCommitment ·.sent j) = reg.map fun _ => output commit child (t links.length) j := by
  induction links generalizing j with
  | nil => cases reg <;> rfl
  | cons a past ih =>
    change ((system commit child 2).result verifier
      (((compose commit child past).result verifier reg
        (seen commit child t past)).map (resultCommitment ·.sent a),())
      (t (past.length+1))).map (resultCommitment ·.sent j) = _
    rw [ih]
    cases reg <;> rfl

theorem compose_eq (links : List (Fin 4)) :
    (compose commit child links).verify reg (seen commit child t links) =
      evidence commit child reg t links := by
  induction links with
  | nil => rw [evidence_nil]; rfl
  | cons j past ih =>
    let p := compose commit child past
    change (p.verify reg (seen commit child t past) &&
      (system commit child 2).verify
        (((compose commit child past).result verifier reg
          (seen commit child t past)).map (resultCommitment ·.sent j),()) (t (past.length+1))) = _
    rw [ih,forward,evidence_cons]
    cases reg with
    | some root => rfl
    | none =>
      have bad : evidence commit child none t past = false := by
        apply Bool.eq_false_iff.mpr
        intro ok
        have h := (evidence_iff commit child none t past).mp ok 0 (Nat.zero_le _)
        contradiction
      rw [bad]
      rfl

def protocol (links : List (Fin 4)) (group : (diagram links).Gate → Fin n) (c limit : Nat) :=
  (compose commit child links).requiring fun _ =>
    (diagram links).policy (fun g => g.val == 0) group c limit

theorem protocol_eq (links : List (Fin 4)) (group : (diagram links).Gate → Fin n) (c limit : Nat) :
    (protocol commit child links group c limit).verify reg (seen commit child t links) =
      verify commit child reg t links group c limit := by
  unfold verify protocol Protocol.requiring
  simp only [compose_eq]

/-- Every period refers to one declaration. Traffic accounting follows
    directly. Under the local proof and opening conditions, fill in each
    sampled mask, then join the assignments. Every opening of the initial
    commitment identifies the same input gate of this joint trace. -/
theorem account (links : List (Fin 4)) (ok : evidence commit child reg t links = true) :
    ∃ d : Fin (links.length+1) → Declaration k,
      (∀ i, (system commit child 2).result verifier
         (incoming commit child reg t links i.val,()) (t i.val) = some (d i) ∧
         incoming commit child reg t links i.val = some (d i).left ∧
         decisions commit child (d i) (t i.val)) ∧
      Traffic.accounting (links.length+1) slots k (Declaration.sent ∘ d)
        (fun i => frames commit child (t i.val)) ∧
      ∀ τ : Nat → Bits 19, (∀ i, supports commit child (d i) (t i.val) (τ i.val)) →
        let σ := fun i => complete (τ i) (picked commit child (t i))
        ∃ ρ, restricts σ links ρ ∧
          (∀ u, reg = some (commit u).get → ρ (atPeriod links 0 (0 : Fin 19)) = u.value) ∧
          ∀ i : Fin (links.length+1),
          onProduct ((diagram links).correctAt Binary.eval ρ ∘ atPeriod links i)
            (picked commit child (t i.val)) := by
  have pass := (evidence_iff commit child reg t links).mp ok
  have read (i : Fin (links.length+1)) := readPeriod commit child _ _ (pass i.val (by omega))
  let d := fun i => (read i).choose
  have check (i) := (read i).choose_spec
  refine ⟨d,fun i => ⟨(check i).1,(check i).2.1,(check i).2.2.1⟩,
    Traffic.periods _ _ _ _ _ (fun i => (check i).2.2.2.1),?_⟩
  intro τ support σ
  have good i := (check i).2.2.2.2 (τ i.val) (support i)
  suffices ∃ ρ, restricts σ links ρ by
    obtain ⟨ρ,h⟩ := this
    refine ⟨ρ,h,?_,fun i => (product_iff σ links ρ h i _).mpr ((complete_correct ..).mpr (good i).2)⟩
    intro u registered
    have root : reg = some (d 0).left := (check 0).2.1
    have left := (support 0).1.2.1 u (Option.some.inj (registered.symm.trans root))
    exact (congrFun (h 0) (0 : Fin 19)).trans ((complete_left ..).trans left.symm)
  apply combine
  intro i j hit
  simp only [σ,complete_left,complete_result]
  have h := (List.getElem?_eq_some_iff.mp hit).choose
  rw [List.length_reverse] at h
  let a : Fin (links.length+1) := ⟨i,by omega⟩
  let b : Fin (links.length+1) := ⟨i+1,by omega⟩
  refine shared commit j (support a).1 (support b).1 ?_ (good b).1
  have eq : incoming commit child reg t links (i+1) = some (d b).left := (check b).2.1
  rw [incoming,hit,Option.map_some] at eq
  exact (Option.some.inj eq).symm.trans
    (congrArg (resultCommitment · j) (declaration commit child (check a).1).2.2.symm)

end Verity.Example.Chain
