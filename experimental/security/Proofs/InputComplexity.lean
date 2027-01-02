module

public import security.Definitions.Goals
public import security.Definitions.InputComplexity
public import security.Proofs.Task

@[expose] public section

set_option autoImplicit false
namespace Verity.InputComplexity
open Program
variable {F : Description} {pending : List Delivery} {r r' : Result}

/-- Enumerate each binary string up to the indicated length. -/
def words : Nat → List Word
  | 0 => [[]]
  | n+1 =>
    let w := words n
    [] :: (w.map (false :: ·) ++ w.map (true :: ·))

theorem mem_words_of_length_le {n : Nat} {z : Word} (fits : z.length ≤ n) : z ∈ words n := by
  induction n generalizing z with
  | zero => simp [List.eq_nil_of_length_eq_zero (by omega : z.length = 0),words]
  | succ n ih =>
    cases z with
    | nil => simp [words]
    | cons b z =>
      have h := ih (z := z) (by simpa using fits)
      cases b <;> simp [words,h]

private theorem split_frame {a b x y : Word} (same : frame a ++ x = frame b ++ y) :
    a = b ∧ x = y := by
  simp only [frame,List.append_assoc] at same
  obtain ⟨len,tail⟩ := Description.number_unique same
  exact List.append_inj tail len

theorem emission_injective {a b : Word} {xs ys : List Delivery}
    (eq : emission a xs = emission b ys) : a = b ∧ xs = ys := by
  obtain ⟨result,same⟩ := split_frame eq
  clear eq
  refine ⟨result,?_⟩
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons y _ => cases eq : y.1 <;> simp [packet,eq,number] at same
  | cons x xs ih =>
    cases ys with
    | nil => cases eq : x.1 <;> simp [packet,eq,number] at same
    | cons y ys =>
      simp only [List.flatMap_cons,packet,List.append_assoc] at same
      obtain ⟨addr,tail⟩ := Description.number_unique same
      obtain ⟨msg,rest⟩ := split_frame tail
      rw [Prod.ext addr msg,ih rest]

/-- Neither the recipients nor the number of copies can supply advice. -/
theorem Executes.deterministic (a : Executes F pending r)
    (b : Executes F pending r') : r = r' := by
  induction a generalizing r' with
  | done => cases b; rfl
  | step ran sent _ ih =>
    cases b with
    | step ran' sent' next =>
      obtain rfl := Option.some.inj (ran.symm.trans ran')
      obtain ⟨rfl,rfl⟩ := emission_injective (sent.symm.trans sent')
      rw [ih next]

/-- To simulate a fold it suffices to implement one update at the same
    local limits in front of any continuation. Only the total costs add.
    The caller must still show the prepared ports are initial z (x w)
    with the same advice z throughout the experiment. -/
theorem Executes.foldl {S I : Type} (F : Description) (step : S → I → S)
    (ports : I → List Word) (carry : S → List Delivery) (answer : S → Word)
    (last : List Word) (update : Cost) (endC endK : Nat)
    (finish : ∀ s, ∃ r, Executes F (deliver (contiguous last) (carry s)) r ∧ r.output = answer s ∧
      r.cost.fits {update with cTot := endC, kTot := endK})
    (advance : ∀ s i tail r, Executes F (deliver (contiguous tail) (carry (step s i))) r →
      r.cost.cLoc ≤ update.cLoc → r.cost.kLoc ≤ update.kLoc →
      ∃ u, Executes F (deliver (contiguous (ports i ++ tail)) (carry s)) u ∧ u.output = r.output ∧
        u.cost.fits {update with cTot := update.cTot + r.cost.cTot, kTot := update.kTot + r.cost.kTot})
    (items : List I) (s : S) :
    ∃ r, Executes F (deliver (contiguous (items.flatMap ports ++ last)) (carry s)) r ∧
      r.output = answer (items.foldl step s) ∧
      r.cost.fits {update with
        cTot := update.cTot * items.length + endC
        kTot := update.kTot * items.length + endK} := by
  induction items generalizing s with
  | nil => simpa using finish s
  | cons i items ih =>
    obtain ⟨r,run,eq,cap⟩ := ih (step s i)
    obtain ⟨u,next,out,fits⟩ := advance s i _ r run cap.1 cap.2.1
    rw [List.flatMap_cons,List.append_assoc]
    refine ⟨u,next,out.trans eq,?_⟩
    simp only [Cost.fits,List.length_cons,Nat.mul_succ] at fits cap ⊢
    omega

def payloadBits (xs : List Delivery) := bits (xs.map Prod.snd)

private theorem enqueue_bits (d : Nat) (x : Word) (xs : List Delivery) :
    payloadBits (enqueue d x xs) = payloadBits xs + x.length := by
  induction xs generalizing d with
  | nil => simp [enqueue,payloadBits,bits]
  | cons a xs ih =>
    rw [enqueue]
    have h := ih (d-a.1-1)
    split <;> try split
    all_goals simp only [payloadBits,bits,List.map_cons,List.sum_cons,List.length_append] at h ⊢
    all_goals omega

theorem deliver_bits (xs ys : List Delivery) :
    payloadBits (deliver xs ys) = payloadBits xs + payloadBits ys := by
  induction ys generalizing xs with
  | nil => simp [deliver,payloadBits,bits]
  | cons y ys ih =>
    change payloadBits (deliver (enqueue y.1 y.2 xs) ys) = _
    rw [ih,enqueue_bits]
    simp [payloadBits,bits,Nat.add_assoc]

private theorem payload (xs : List Delivery) :
    payloadBits xs ≤ (xs.flatMap packet).length := by
  induction xs with
  | nil => simp [payloadBits,bits]
  | cons x xs ih =>
    simp only [payloadBits,bits,List.map_cons,List.sum_cons,List.flatMap_cons,packet,frame,
      List.length_append] at ih ⊢
    omega

theorem contiguous_bits (xs : List Word) : payloadBits (contiguous xs) = bits xs := by
  simp [payloadBits,contiguous,Function.comp_def]

theorem initial_bits {z x : List Word} (size : z.length = x.length) :
    bits (initial z x) = (z.flatMap frame).length + bits x := by
  induction z generalizing x with
  | nil => cases x <;> simp_all [bits,initial]
  | cons a z ih =>
    cases x with
    | nil => contradiction
    | cons b x =>
      have eq := ih (Nat.succ.inj size)
      simp only [initial,bits,List.zipWith_cons_cons,List.map_cons,List.sum_cons,List.flatMap_cons,
        List.length_append] at eq ⊢
      omega

/-- The address and both lengths are paid at emission. Only the
    payload reappears as input. -/
theorem Executes.conservation (ok : Executes F pending r) :
    r.compute + r.cost.kTot + r.output.length ≤ r.cost.cTot + payloadBits pending := by
  induction ok with
  | done => simp [payloadBits,bits,Result.empty]
  | @step gap x xs h out msgs rest _ sent _ ih =>
    have paid := payload msgs
    rw [deliver_bits] at ih
    change _ ≤ _ + (x.length + payloadBits xs)
    simp only [List.length_append,Result.prepend,Cost.prepend,History.workWithOutputs,History.work,sent,emission,frame] at ⊢
    omega

/-- Each port pays the length of its own advice frame and input. -/
theorem Run.supplied {z x : List Word} (ok : Run F z x r) :
    (z.flatMap frame).length + bits x ≤ r.cost.kTot := by
  rw [← initial_bits ok.1,← contiguous_bits]
  have run := ok.2
  clear ok
  generalize contiguous (initial z x) = pending at run ⊢
  induction run with
  | done => exact Nat.zero_le _
  | @step gap a as h _ msgs rest _ _ _ ih =>
    rw [deliver_bits] at ih
    change a.length + payloadBits as ≤ a.length + rest.cost.kTot
    omega

theorem Run.deterministic {z x : List Word} (a : Run F z x r) (b : Run F z x r') :
    r = r' := a.2.deterministic b.2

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

/-- The initial advice frames ensure that a nonempty execution starts
    with a nonempty inbox. Determinism then rules out silent copies. -/
theorem Run.empty_or_requires_input {z x : List Word} (ok : Run F z x r) :
    initial z x = [] ∨ F.run [] = none := by
  obtain ⟨len,run⟩ := ok
  cases z <;> cases x <;> simp only [List.length_cons,List.length_nil] at len
  · exact .inl rfl
  · contradiction
  · contradiction
  · rename_i a as b bs
    change Executes F ((0,frame a ++ b) :: _) r at run
    cases run with
    | step ran _ _ =>
      apply Or.inr
      apply needs_input ran
      cases ha : a.length <;> simp [frame,ha,number]

private theorem Executes.limits {c : Nat} (ok : Executes F pending r)
    (noEmpty : F.run [] = none) (cap : r.cost.cLoc ≤ c) :
    r.cost.kLoc ≤ r.cost.kTot ∧ r.cost.cTot ≤ c*r.cost.kTot := by
  induction ok with
  | done => simp [Result.empty]
  | @step gap x xs h out msgs rest ran sent _ ih =>
    obtain ⟨small,cap⟩ := Nat.max_le.mp (show max h.2.workWithOutputs rest.cost.cLoc ≤ c from cap)
    obtain ⟨k,bound⟩ := ih cap
    have pos : 1 ≤ x.length := by
      cases x with
      | nil => rw [noEmpty] at ran; contradiction
      | cons => simp
    have enough := Nat.mul_le_mul_left c pos
    simp only [Result.prepend,Cost.prepend,Nat.mul_add]
    omega

theorem Run.limits {z x : List Word} {c K : Nat} (ok : Run F z x r)
    (cap : r.cost.cLoc ≤ c) (le : r.cost.kTot ≤ K) : r.cost.fits (.limits c K) := by
  rcases ok.empty_or_requires_input with empty | ne
  · have run := ok.2
    rw [empty] at run
    change Executes F [] r at run
    cases run
    simp [Cost.fits,Result.empty,Cost.limits]
  · obtain ⟨k,bound⟩ := ok.2.limits ne cap
    exact ⟨cap,Nat.le_trans k le,Nat.le_trans bound (Nat.mul_le_mul_left _ le),le⟩

theorem Run.input_bound {z x : List Word} {T N : Nat} (ok : Run F z x r)
    (fits : r.cost.cTot + bits (initial z x) ≤ T) (forced : N ≤ r.compute) :
    r.cost.kTot + r.output.length ≤ T - N := by
  have h := ok.2.conservation
  rw [contiguous_bits] at h
  omega

variable {W A : Type} {runs : List W} {x : W → List Word} {out : W → Word}
  {R Q : W → Word → Prop} {one : W → Prop} {actual : W → A} {target : A → Prop}
  {c T N δ ε η t : Nat} {price low residual : Result → Prop}

theorem Solves.mono (h : Solves F runs x R t price)
    (task : ∀ w y, R w y → Q w y) (weaken : ∀ r, price r → residual r) :
    Solves F runs x Q t residual := by
  obtain ⟨z,h⟩ := h
  refine ⟨z,Nat.le_trans h (hits.mono _ ?_)⟩
  rintro w ⟨r,run,p,q⟩
  exact ⟨r,run,weaken r p,task w _ q⟩

theorem IC_le_iff {K : Nat} :
    IC_le F c runs x Q t K ↔ profile F runs x Q t (.limits c K) := by
  constructor
  · rintro ⟨z,h⟩
    refine ⟨z,Nat.le_trans h (hits.mono _ ?_)⟩
    rintro w ⟨r,run,⟨cap,le⟩,q⟩
    exact ⟨r,run,run.limits cap le,q⟩
  · intro h
    exact Solves.mono h (fun _ _ => id) (fun _ a => ⟨a.1,a.2.2.2⟩)

theorem Solves.all_iff :
    Solves F runs x Q runs.length price ↔
      ∃ z, ∀ w ∈ runs, ∃ r, Run F z (x w) r ∧ price r ∧ Q w r.output := by
  classical
  unfold Solves hits
  apply exists_congr
  intro z
  rw [show ∀ (p : W → Bool), runs.length ≤ runs.countP p ↔ runs.countP p = runs.length from
    fun _ => ⟨fun le => Nat.le_antisymm List.countP_le_length le,fun h => Nat.le_of_eq h.symm⟩, List.countP_eq_length]
  simp

/-- If the task fixes the answer on every draw, the total input cap
    also bounds the initial inputs in the joint computation. -/
theorem profile.realizes {b : Cost}
    (all : profile F runs x (fun w y => y = out w) runs.length b) :
    Realizes F b.cLoc x (fun w => w ∈ runs) out (b.cTot + b.kTot) := by
  obtain ⟨z,ok⟩ := Solves.all_iff.mp all
  refine ⟨z,?_⟩
  intro w hw
  obtain ⟨r,run,cap,eq⟩ := ok w hw
  refine ⟨r,run,eq,cap.1,Nat.add_le_add cap.2.2.1 ?_⟩
  rw [initial_bits run.1]
  exact Nat.le_trans run.supplied cap.2.2.2

theorem profile.upward {a b : Cost} (h : profile F runs x Q t a) (le : a.fits b) :
    profile F runs x Q t b := by
  apply Solves.mono h (fun _ _ => id)
  intro r fits
  unfold Cost.fits at *
  omega

theorem profile.joint {b : Cost} (h : profile F runs x (fun w y => R w y ∧ Q w y) t b) :
    profile F runs x R t b ∧ profile F runs x Q t b :=
  ⟨Solves.mono h (fun _ _ => And.left) (fun _ => id),
   Solves.mono h (fun _ _ => And.right) (fun _ => id)⟩

/-- A representation may preserve just the two solutions. The same advice
    must work throughout. price may allow different costs on different draws. -/
theorem joint_of_sound
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : ∃ z, ∀ w, one w → target (actual w) → Q w (out w) →
      ∃ r, Run F z (x w) r ∧ price r ∧ R w r.output ∧ Q w r.output)
    (many : δ + t ≤ hits runs (fun w => one w ∧ Q w (out w))) :
    Solves F runs x (fun w y => R w y ∧ Q w y) t price := by
  obtain ⟨z,rep⟩ := model
  let win := fun w => ∃ r, Run F z (x w) r ∧ price r ∧ R w r.output ∧ Q w r.output
  have cover : hits runs (fun w => one w ∧ Q w (out w)) ≤
      hits runs (fun w => one w ∧ ¬target (actual w)) + hits runs win := by
    apply hits.split
    rintro w ⟨yes,solved⟩
    by_cases ok : target (actual w)
    · exact .inr (rep w yes ok solved)
    · exact .inl ⟨yes,ok⟩
  change hits runs (fun w => one w ∧ ¬target (actual w)) ≤ δ at account
  exact ⟨z,show t ≤ hits runs win by omega⟩

/-- A common budget for all counted draws gives exclusion directly from
    the joint profile. H classifies actual computations. The model must
    supply a single representation of this feasible strategy. -/
theorem profile.excludes {H : A → Prop} {b : Cost}
    (feasible : ∀ w, H (actual w))
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : ∃ z, ∀ w, one w → H (actual w) → target (actual w) → Q w (out w) →
      ∃ r, Run F z (x w) r ∧ r.cost.fits b ∧ R w r.output ∧ Q w r.output)
    (hard : ¬profile F runs x (fun w y => R w y ∧ Q w y) (η+1) b) :
    Task.Joint runs id one out Q (δ + η) runs.length := by
  apply Task.joint_count.mpr
  simp only [id_eq]
  obtain ⟨z,rep⟩ := model
  apply Nat.le_of_not_lt
  intro many
  apply hard
  exact joint_of_sound (out := out) account ⟨z,fun w yes => rep w yes (feasible w)⟩ (by omega)

/-- Split on each run's price before counting. No independence assumption. -/
theorem Solves.split
    (joint : Solves F runs x (fun w y => R w y ∧ Q w y) (ε + t) (fun r => low r ∨ residual r))
    (forced : ¬Solves F runs x R (ε+1) low) :
    Solves F runs x Q t residual := by
  obtain ⟨z,h⟩ := joint
  let cheap := fun w => ∃ r, Run F z (x w) r ∧ low r ∧ R w r.output
  let win := fun w => ∃ r, Run F z (x w) r ∧ residual r ∧ Q w r.output
  have few : hits runs cheap ≤ ε := Nat.le_of_not_lt fun more => forced ⟨z,more⟩
  have bound : ε + t ≤ hits runs cheap + hits runs win := by
    apply Nat.le_trans h
    apply hits.split
    rintro w ⟨r,run,lo | ok,a,b⟩
    · exact .inl ⟨r,run,lo,a⟩
    · exact .inr ⟨r,run,ok,b⟩
  exact ⟨z,show t ≤ hits runs win by omega⟩

/-- Specialize to a bound on total work plus initial delivery. Subtract only
    NANDs and tests. Subtracting emissions too would charge a payload twice. -/
theorem input_bound_of_joint
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : Realizes F c x (fun w => one w ∧ target (actual w)) out T)
    (correct : ∀ w, one w → target (actual w) → R w (out w))
    (forced : ¬Solves F runs x R (ε+1) (fun r => r.cost.cLoc ≤ c ∧ r.compute < N))
    (many : δ + ε + t ≤ hits runs (fun w => one w ∧ Q w (out w))) :
    IC_le F c runs x Q t (T-N) := by
  unfold IC_le
  apply Solves.split _ forced
  apply joint_of_sound account _ (out := out) (by omega)
  obtain ⟨z,rep⟩ := model
  refine ⟨z,?_⟩
  intro w yes ok solved
  obtain ⟨r,run,eq,cap,total⟩ := rep w ⟨yes,ok⟩
  refine ⟨r,run,?_,eq.symm ▸ correct w yes ok,eq.symm ▸ solved⟩
  by_cases cheap : r.compute < N
  · exact .inl ⟨cap,cheap⟩
  have bound := run.input_bound total (Nat.le_of_not_lt cheap)
  exact .inr ⟨cap,by omega⟩

theorem excludes
    (account : Security.Sound one actual (fun a => ¬target a) (fun ev => hits runs ev ≤ δ))
    (model : Realizes F c x (fun w => one w ∧ target (actual w)) out T)
    (correct : ∀ w, one w → target (actual w) → R w (out w))
    (forced : ¬Solves F runs x R (ε+1) (fun r => r.cost.cLoc ≤ c ∧ r.compute < N))
    (hard : ¬IC_le F c runs x Q (η+1) (T-N)) :
    Task.Joint runs id one out Q (δ + ε + η) runs.length := by
  apply Task.joint_count.mpr
  simp only [id_eq]
  exact Nat.le_of_not_lt fun many =>
    hard (input_bound_of_joint account model correct forced (by omega))

end Verity.InputComplexity
