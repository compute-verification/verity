module

public import Proofs.Constructions.EndpointView
public import Proofs.Core.Game.Retry
public import Proofs.Core.Game.Record
public import security.Proofs.Transmission

/-! Checking guessed challenges against an adaptive verifier. Only delivered
bits must agree. An offer still pending at interruption is never a guess. -/

@[expose] public section
set_option autoImplicit false

namespace Verity.Endpoint
variable {L V X Y : Type} [DecidableEq L] [DecidableEq V] (a b : L)

private theorem wrong_send {q : Endpoint L V Y} {v w : V} (diff : v ≠ w)
    (ds : List (Delivery L V)) :
    next? b (.send a v q) (⟨b,a,w⟩ :: ds) = none := by
  have eq : history b (⟨b,a,w⟩ :: ds) = none :: history b ds := by simp [history,traffic]
  rw [next?,eq,replay]
  cases replay b q (history b ds) <;> simp [diff]

/-- Run the verifier with a guessed tape, then check the resulting log
against the original verifier. If the tape has enough space, this keeps
exactly those live runs whose delivered challenges match the guess. -/
theorem check_supply (ne : a ≠ b) (stop : Y) (p : Endpoint L V X) (q : Endpoint L V Y)
    (xs : List V)
    (bound : (sentValues b (connect a b p q).1).length ≤ xs.length) :
    let live := (connect a b p q).1
    let trial := (connect a b p (supply stop q xs)).1
    (if (next? b q (trial.map (between a b))).isSome then some trial else none) =
      if sentValues b live <+: xs then some live else none := by
  have empty (r : Endpoint L V Y) : (next? b r []).isSome = true := by
    simp [next?,history,traffic,replay]
  dsimp only
  induction q generalizing p xs with
  | done =>
    cases p <;> simp [supply,connect,empty,sentValues]
  | recv l k ih =>
    cases p <;> simp only [supply,connect,and_true] at bound ⊢
    all_goals try simp only [List.map_nil,empty,ite_true,sentValues,List.filterMap_nil,List.nil_prefix]
    rename_i l' v p
    split
    · rename_i h
      rw [ite_eq_left h] at bound
      obtain ⟨_,h₁,h₂⟩ := h; subst l l'
      simp only [sentValues,List.filterMap_cons,ite_eq_right ne] at bound
      rw [List.map_cons,show between a b (a,v) = ⟨a,b,v⟩ from by simp [between],next?_recv ne.symm]
      simp only [List.filterMap_cons,ite_eq_right ne]
      simpa only [apply_ite,Option.map_some,Option.map_none,sentValues] using
        congrArg (Option.map ((a,v) :: ·)) (ih v p xs bound)
    · simp [empty]
  | send l v q ih =>
    cases p <;> cases xs <;> simp only [supply,connect,and_true] at bound ⊢
    all_goals try simp only [List.map_nil,empty,ite_true,sentValues,List.filterMap_nil,List.nil_prefix]
    · split at bound
      · simp [sentValues] at bound
      · rename_i h
        simp [h]
    · rename_i l' k w xs
      split
      · rename_i h
        rw [ite_eq_left h] at bound
        obtain ⟨_,h₁,h₂⟩ := h; subst l l'
        simp only [sentValues,List.filterMap_cons,ite_true,List.length_cons,
          Nat.succ_le_succ_iff] at bound
        rw [List.map_cons,show between a b (b,w) = ⟨b,a,w⟩ from by simp [between,ne.symm]]
        by_cases eq : v = w
        · subst w
          rw [next?_send ne.symm]
          simp only [List.filterMap_cons,ite_true,List.cons_prefix_cons,true_and]
          simpa only [apply_ite,Option.map_some,Option.map_none,sentValues] using
            congrArg (Option.map ((b,v) :: ·)) (ih (k v) xs bound)
        · rw [wrong_send a b eq]
          simp [eq]
      · simp [empty]

/-- A test supported on prefixes of xs can be evaluated on the forced
log. A mismatch means the test is false, even for an interrupted run. -/
theorem observe_supply (ne : a ≠ b) (stop : Y) (p : Endpoint L V X) (q : Endpoint L V Y)
    (xs : List V) (bound : (sentValues b (connect a b p q).1).length ≤ xs.length)
    (test : List V → Bool) (supported : ∀ bs, test bs → bs <+: xs) :
    let trial := (connect a b p (supply stop q xs)).1
    test (sentValues b (connect a b p q).1) =
      (if (next? b q (trial.map (between a b))).isSome then some trial else none).elim
        false (fun log => test (sentValues b log)) := by
  dsimp only
  rw [check_supply a b ne stop p q xs bound]
  split
  · rfl
  · rename_i h
    exact Bool.eq_false_iff.mpr (fun ok => h (supported _ ok))

open scoped ENNReal
variable {I : Type} [Fintype I] [Nonempty I] [DecidableEq I]

/-- Assign an interrupted run to exactly one guess, even if many tapes
extend the delivered prefix. Check the verifier on the whole bit log. -/
def selectLog (q : Endpoint L V Y) (pick : List V → I) (i : I) (log : List (L × V)) :=
  (if (next? b q (log.map (between a b))).isSome then some log else none).bind
    fun ys => if i = pick (sentValues b ys) then some ys else none

/-- Selecting an exact delivered prefix requires one completion only.
Unread challenges have no effect on the retained log. -/
theorem select_prefix (ne : a ≠ b) (stop : Y) (p : Endpoint L V X) (q : Endpoint L V Y)
    (xs bs : List V) (bound : (sentValues b (connect a b p q).1).length ≤ xs.length)
    (pre : bs <+: xs) :
    selectLog a b q id bs (connect a b p (supply stop q xs)).1 =
      if bs = sentValues b (connect a b p q).1 then some (connect a b p q).1 else none := by
  unfold selectLog
  rw [check_supply a b ne stop p q xs bound]
  split
  · rfl
  · rename_i h
    rw [ite_eq_right (fun (eq : bs = sentValues b (connect a b p q).1) => h (eq ▸ pre))]
    rfl

noncomputable def guessLog (q : Endpoint L V Y) (pick : List V → I)
    (simulate : I → PMF (List (L × V))) (n : Nat) :=
  Verity.retry ((PMF.uniformOfFintype I).bind fun i =>
    (simulate i).map (selectLog a b q pick i)) [] n

/-- The index is chosen from the delivered bits *after* running the
verifier. Only real executions count towards the probability of a miss. -/
theorem guessLog_close (ne : a ≠ b) {Ω : Type} (real : PMF Ω) (p : Ω → Endpoint L V X)
    (q : Endpoint L V Y) (stop : Y) (tape : I → List V) (pick : List V → I)
    (simulate : I → PMF (List (L × V))) (n : Nat)
    {ε η : ℝ≥0∞} (fixed : ∀ i, StatClose ε
      (real.map fun r => (connect a b (p r) (supply stop q (tape i))).1) (simulate i))
    (width : ∀ r i, (sentValues b (connect a b (p r) q).1).length ≤ (tape i).length)
    (miss : real.toOuterMeasure {r | let bs := sentValues b (connect a b (p r) q).1
                                     ¬ bs <+: tape (pick bs)} ≤ η) :
    StatClose ((1 - (Fintype.card I : ℝ≥0∞)⁻¹)^n + (η + Fintype.card I * ε))
      (real.map fun r => (connect a b (p r) q).1)
      (guessLog a b q pick simulate n) := by
  let keep := fun log => decide (sentValues b log <+: tape (pick (sentValues b log)))
  apply StatClose.retry _ (fun log => pick (sentValues b log)) keep
  · rw [PMF.toOuterMeasure_map_apply]
    simpa only [Set.preimage_ofPred_eq,keep,decide_eq_true_eq] using miss
  intro i
  have eq (r : Ω) :
      selectLog a b q pick i (connect a b (p r) (supply stop q (tape i))).1 =
        if i = pick (sentValues b (connect a b (p r) q).1) ∧ keep (connect a b (p r) q).1
        then some (connect a b (p r) q).1 else none := by
    unfold selectLog
    rw [check_supply a b ne stop (p r) q (tape i) (width r i)]
    by_cases chosen : i = pick (sentValues b (connect a b (p r) q).1)
    · subst i
      split <;> simp_all only [keep,decide_eq_true_eq,true_and,Option.bind_some,Option.bind_none,
        ite_true,ite_false]
    · split <;> simp [chosen]
  have h := (fixed i).map (selectLog a b q pick i)
  simp only [PMF.map_comp,Function.comp_def,eq] at h ⊢
  exact h

section
variable {W : Type} (pad : W) (check : Nat → V → W → Bool)

/-- A trusted input check in front of the prover. Slot numbers advance
only on challenges. Failed offers are refused before delivery. -/
def checkedOffers : Endpoint L (V × W) Y → Nat → Endpoint L V (Option Y)
  | .done y, _ => .done (some y)
  | .recv l k, n => .recv l fun v => checkedOffers (k (v,pad)) n
  | .send l (v,w) q, n =>
    if check n v w then .send l v (checkedOffers q (n+1)) else .done none

/-- Reattach certificates from the original verifier. Only its successful
send count and received replies are read from the checked execution. -/
def certifiedLog (q : Endpoint L (V × W) Y) (log : List (L × V)) :=
  recover a b q (readDelivery a b ((sentValues b log).length,
    (sentValues a log).map fun v => (v,pad)))

omit [DecidableEq V] in
private theorem certifiedLog_cons (ne : a ≠ b) (s : L) (v : V)
    (log : List (L × V)) (side : s = a ∨ s = b) :
    (fun ss => readDelivery a b ((sentValues b ((s,v)::log)).length,
      (sentValues a ((s,v)::log)).map fun x => (x,pad)) (s::ss)) =
      readDelivery a b ((sentValues b log).length,(sentValues a log).map fun x => (x,pad)) := by
  funext ss out
  rcases side with rfl | rfl <;> cases out <;>
    simp [readDelivery,sentValues,ne,Ne.symm ne]

omit [DecidableEq V] in
/-- Every delivered bit has its own verified certificate, including on
incomplete runs. The replay uses neither the witness nor prover state. -/
theorem checkedOffers_valid (ne : a ≠ b) (p : Endpoint L V X)
    (q : Endpoint L (V × W) Y) (n : Nat) :
    let log := (connect a b p (checkedOffers pad check q n)).1
    let raw := sentValues b (certifiedLog a b pad q log)
    ∀ i (h : i < (sentValues b log).length),
      check (n+i) (sentValues b log)[i] (raw[i]?.map Prod.snd |>.getD pad) = true := by
  induction q generalizing p n with
  | done => cases p <;> simp [checkedOffers,connect,sentValues]
  | recv l k ih =>
    cases p <;> simp only [checkedOffers,connect,and_true] <;>
      try solve | simp [sentValues]
    rename_i t v p
    split
    · intro i h
      simp only [sentValues,List.filterMap_cons,ite_eq_right ne] at h
      unfold certifiedLog
      rw [recover]
      have read (log : List (L × V)) :
          readDelivery a b ((sentValues b ((a,v)::log)).length,
            (sentValues a ((a,v)::log)).map fun x => (x,pad)) [] none = some (v,pad) := by
        simp [readDelivery,sentValues]
      rw [read,certifiedLog_cons a b pad ne a v _ (.inl rfl)]
      simpa only [sentValues,List.filterMap_cons,ite_eq_right ne,certifiedLog] using
        ih (v,pad) p n i h
    · simp [sentValues]
  | send l pair q ih =>
    obtain ⟨v,w⟩ := pair
    simp only [checkedOffers]
    split
    · rename_i ok
      cases p <;> simp only [connect,and_true] <;> try solve | simp [sentValues]
      rename_i t k
      split
      · intro i h
        unfold certifiedLog
        rw [recover]
        have read (log : List (L × V)) :
            readDelivery a b ((sentValues b ((b,v)::log)).length,
              (sentValues a ((b,v)::log)).map fun x => (x,pad)) [] (some (v,w)) = some (v,w) := by
          simp [readDelivery,sentValues]
        rw [read,certifiedLog_cons a b pad ne b v _ (.inr rfl)]
        cases i with
        | zero => simpa [sentValues] using ok
        | succ i =>
          simp only [sentValues,List.filterMap_cons,ite_true,List.length_cons,Nat.succ_lt_succ_iff] at h
          simpa only [sentValues,List.filterMap_cons,ite_true,List.getElem_cons_succ,
            List.getElem?_cons_succ,certifiedLog,Nat.add_succ,Nat.succ_add] using ih (k v) (n+1) i h
      · simp [sentValues]
    · cases p <;> simp [connect,sentValues]

end

/-- Compare only slots delivered by both runs. Return both values and
their opening witnesses at the first difference, if any. -/
def openingPair {W : Type} (xs ys : List V) (left right : Nat → W) :
    Option (Nat × (V × W) × (V × W)) := do
  let pairs := xs.zip ys
  let i := pairs.findIdx fun p => decide (p.1 ≠ p.2)
  let (u,v) ← pairs[i]?
  return (i,(u,left i),(v,right i))

/-- Certificates are needed only for delivered values. A missing suffix
never requires an opening, even if the peer offered another bit. -/
theorem openingPair_valid {W : Type} (check : Nat → V → W → Prop)
    (xs ys : List V) (left right : Nat → W)
    (hx : ∀ i (h : i < xs.length), check i xs[i] (left i))
    (hy : ∀ i (h : i < ys.length), check i ys[i] (right i))
    (conflict : ¬ xs <+: ys ∧ ¬ ys <+: xs) :
    ∃ i u v, openingPair xs ys left right = some (i,u,v) ∧
      u.1 ≠ v.1 ∧ check i u.1 u.2 ∧ check i v.1 v.2 := by
  let diff := fun p : V × V => decide (p.1 ≠ p.2)
  let i := (xs.zip ys).findIdx diff
  have hit : i < (xs.zip ys).length := by
    apply List.findIdx_lt_length.mpr
    by_contra no
    have eq (j : Nat) (a : j < xs.length) (b : j < ys.length) : xs[j] = ys[j] := by
      by_contra ne
      have h : j < (xs.zip ys).length := by simp [a,b]
      exact no ⟨_,List.getElem_mem h,by simp [diff,List.getElem_zip,ne]⟩
    rcases Nat.le_total xs.length ys.length with le | le
    · exact conflict.1 (List.prefix_iff_getElem.mpr ⟨le,fun j a => eq j a (a.trans_le le)⟩)
    · exact conflict.2 (List.prefix_iff_getElem.mpr ⟨le,fun j b => (eq j (b.trans_le le) b).symm⟩)
  have ne : diff (xs.zip ys)[i] = true := List.findIdx_getElem
  simp only [List.getElem_zip,diff,decide_eq_true_eq] at ne
  obtain ⟨a,b⟩ := lt_min_iff.mp (List.length_zip ▸ hit : i < min xs.length ys.length)
  refine ⟨i,(xs[i],left i),(ys[i],right i),?_,ne,hx i a,hy i b⟩
  dsimp only [openingPair]
  erw [List.getElem?_eq_getElem hit,List.getElem_zip]
  rfl

section
variable {Ω : Type} [Fintype Ω] [Nonempty Ω]

/-- Only for learning prefixes of one sequence. Keep the longest
observation, using the empty prefix when there are no samples. -/
def longestPrefix {n : Nat} (seen : Fin n → List V) :=
  ((List.ofFn seen).argmax List.length).getD []

omit [DecidableEq L] [DecidableEq V] in
/-- A missed prediction needs a strict length record or two probes
that disagree even before the shorter one stops. -/
theorem longestPrefix_miss (probe : Ω → List V) (n : Nat) (fill : List V → List V)
    (extend : ∀ r, probe r <+: fill (probe r)) :
    (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure
      {z | ¬ probe z.2 <+: fill (longestPrefix (probe ∘ z.1))} ≤
      recordRisk n (fun r => (probe r).length) + n * (PMF.uniformOfFintype (Ω × Ω)).toOuterMeasure
        {z | ¬ probe z.1 <+: probe z.2 ∧ ¬ probe z.2 <+: probe z.1} := by
  let bad : Set (Ω × Ω) := {z | ¬ probe z.1 <+: probe z.2 ∧ ¬ probe z.2 <+: probe z.1}
  refine le_trans ?_ (add_le_add (uniform_record_risk n (fun r => (probe r).length)) (uniform_any_pair n bad))
  refine le_trans ?_ (MeasureTheory.measure_union_le (μ := (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure) _ _)
  apply MeasureTheory.OuterMeasure.mono
  rintro ⟨xs,r⟩ miss
  apply or_iff_not_imp_left.mpr
  change ¬ (∀ i, (probe (xs i)).length < (probe r).length) → _
  intro no
  obtain ⟨i,le⟩ := not_forall.mp no
  replace le := Nat.le_of_not_lt le
  have mem : probe (xs i) ∈ List.ofFn (probe ∘ xs) := List.mem_ofFn.mpr ⟨i,rfl⟩
  change ¬ probe r <+: fill (longestPrefix (probe ∘ xs)) at miss
  unfold longestPrefix at miss
  cases h : (List.ofFn (probe ∘ xs)).argmax List.length with
  | none => rw [List.argmax_eq_none.mp h] at mem; contradiction
  | some m =>
    have inMax : m ∈ (List.ofFn (probe ∘ xs)).argmax List.length := h
    have len := le.trans (List.le_of_mem_argmax mem inMax)
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp (List.argmax_mem inMax)
    rw [h,Option.getD_some] at miss
    have short : ¬ probe r <+: probe (xs j) := fun h' => miss (h'.trans (extend (xs j)))
    exact ⟨j,fun long => short (by rw [long.eq_of_length (Nat.le_antisymm long.length_le len)]),short⟩

/-- Learn a challenge sequence by probing the verifier n times. -/
noncomputable def learnLog (probe : Ω → List V) (n : Nat) (simulate : List V → PMF (List (L × V))) :=
  (PMF.uniformOfFintype (Fin n → Ω)).bind fun xs => simulate (longestPrefix (probe ∘ xs))

/-- Even for an adaptive verifier, the prediction cost is measured on
independent public probes. Only agreement with each fixed tape has to
transfer from the probes to the live session. -/
theorem learnLog_close (ne : a ≠ b) (p : Ω → Endpoint L V X) (q : Endpoint L V Y)
    (stop : Y) (probe : Ω → List V) (n : Nat) (simulate : List V → PMF (List (L × V)))
    (fill : List V → List V) {δ ε : ℝ≥0∞}
    (close : ∀ ys, StatClose δ
      ((PMF.uniformOfFintype Ω).map fun r => decide (sentValues b (connect a b (p r) q).1 <+: fill ys))
      ((PMF.uniformOfFintype Ω).map fun r => decide (probe r <+: fill ys)))
    (fixed : ∀ ys, StatClose ε ((PMF.uniformOfFintype Ω).map fun r =>
      (connect a b (p r) (supply stop q (fill ys))).1) (simulate ys)) :
    let miss := (PMF.uniformOfFintype ((Fin n → Ω) × Ω)).toOuterMeasure
      {z | ¬ probe z.2 <+: fill (longestPrefix (probe ∘ z.1))}
    StatClose (miss + δ + ε)
      ((PMF.uniformOfFintype Ω).map fun r => (connect a b (p r) q).1)
      (learnLog probe n simulate) := by
  let path := fun xs : Fin n → Ω => longestPrefix (probe ∘ xs)
  have h := StatClose.predict (fun r => (connect a b (p r) q).1) _ _ _ _
    (fun xs => close (path xs)) (fun xs r hit => by
      have pre := of_decide_eq_true hit
      have ok := check_supply a b ne stop (p r) q _ pre.length_le
      dsimp only at ok
      rw [ite_eq_left pre] at ok
      split at ok
      · exact (Option.some.inj ok).symm
      · contradiction) (fun xs => fixed (path xs))
  simpa only [decide_eq_true_eq,path,learnLog] using h

end
end Verity.Endpoint
