import security.Proofs.Examples.Influence

namespace Verity.Example.Chain
open Party PoUW

variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (salt : List (Fin 4) → Bool)
    (later : List (Fin 4) → Fin 4 →
      Bits child.order.challengeBits × Bits (13*k) × Memory.Clocks)

local notation "one" => system commit child 2

private def periodTape (xs : List (Fin 4)) (i : Nat) :=
  let h := xs.take i
  let j := xs[i]?.getD 0
  let (coins,frames,time) := later h j
  Memory.tape frames time (one).order (choices (salt h) j coins)

/-- Supply all the public choices and send-time observations for a full
    schedule. Counted paths always have exactly one sample per period. -/
def trials : (links : List (Fin 4)) → List (Fin 4) →
    (compose commit child links).order.Tape (Obs k)
  | [], xs => periodTape commit child salt later xs 0
  | _::past, xs => (trials past (xs.take (past.length+1)), periodTape commit child salt later xs (past.length+1))

private def period (send : List (Fin 4) → ∀ p, (one).order.Sends (Obs k) p)
    (xs : List (Fin 4)) (i : Nat) : Transcript commit child :=
  let h := xs.take i
  let j := xs[i]?.getD 0
  sample commit child (send h) (salt h) j (later h j)

/-- Each local execution uses functions fixed by earlier periods. Its
    sample and observations can vary without changing those functions. -/
private theorem by_period (links : List (Fin 4))
    (f : ∀ p, (compose commit child links).order.Sends (Obs k) p) :
    let s := (compose commit child links).order
    ∃ send, ∀ xs : List (Fin 4), links.length < xs.length →
      seen commit child (period commit child salt later send xs) links =
        s.visible verifier (s.play f (trials commit child salt later links xs)) := by
  induction links with
  | nil => exact ⟨fun _ => f,fun _ _ => rfl⟩
  | cons j past ih =>
    let s := (compose commit child past).order
    let earlier := fun p => (f p).1
    obtain ⟨before,law⟩ := ih earlier
    let send := fun h : List (Fin 4) =>
      if h.length ≤ past.length then before h else
        fun p => (f p).2 (s.visible p (s.play earlier (trials commit child salt later past h)))
    refine ⟨send,fun xs size => Prod.ext ?_ ?_⟩
    · have len : past.length + 1 ≤ xs.length := by simp at size; omega
      have shorter := law (xs.take (past.length+1)) (by rw [List.length_take_of_le len]; omega)
      refine Eq.trans ((seen_eq commit child past _ _).mpr ?_) shorter
      intro i hi
      have lt : i < past.length + 1 := Nat.lt_succ_of_le hi
      simp only [period, List.take_take, Nat.min_eq_left (Nat.le_of_lt lt), List.getElem?_take_of_lt lt]
      have small : (xs.take i).length ≤ past.length := by simp; omega
      simp only [send,small,↓reduceIte]
    · have late : ¬ (xs.take (past.length+1)).length ≤ past.length := by
        simp at size ⊢; omega
      change sample commit child (send (xs.take (past.length+1))) _ _ _ = _
      simp only [send,late,↓reduceIte]
      rfl

/-- Count the verdicts of the composed protocol itself. A single family
    of early assignments explains every period on every sample path.
    No assumption on the prover or the attesters' sending functions. -/
theorem frequency (reg : Option (Bits k)) (links : List (Fin 4))
    (pins : ∀ a, ∃ τ, fixed commit a τ)
    (proof : ∀ claim h, establishes child.verify (hasWitness (relation commit)) claim h) :
    let p := compose commit child links
    let runs := Audits.sequences (links.length + 1)
    ∀ f, let observations := fun xs =>
      p.order.visible verifier (p.order.play f (trials commit child salt later links xs))
    ∃ (t : List (Fin 4) → Nat → Transcript commit child) (early : List (Fin 4) → Bits 19),
      (∀ xs ∈ runs, seen commit child (t xs) links = observations xs ∧
        (∀ i j, xs[i]? = some j → picked commit child (t xs i) = j) ∧
        explained commit child links (fun _ => reg) t (before early) xs) ∧
      ∀ d, hits runs (fun xs => ∃ past, past <:+ links ∧
        d ≤ Audits.affected (M ∘ early) [] (xs.take (past.length+1)) ∧
        (compose commit child past).verify reg (seen commit child (t xs) past) = true)
        * 4^d ≤ 3^d * 4^(links.length+1) := by
  intro p runs f observations
  obtain ⟨send,play⟩ := by_period commit child salt later links f
  let t := period commit child salt later send
  let read := fun h : List (Fin 4) => (one).result verifier
    (incoming commit child reg (t h) links h.length,()) (t h h.length)
  have existsBits (h) : ∃ τ, ∀ a, read h = some a → fixed commit a τ := by
    cases read h with
    | none => exact ⟨fun _ => false, fun a eq => by contradiction⟩
    | some a => exact ⟨(pins a).choose,fun b eq => Option.some.inj eq ▸ (pins a).choose_spec⟩
  let early := fun h => (existsBits h).choose
  have checked := verified commit child links t early reg send salt later proof
  have samples (xs : List (Fin 4)) (_ : xs ∈ runs) (i : Nat) (j : Fin 4) (e : xs[i]? = some j) :
      t xs i = sample commit child (send (xs.take i)) (salt (xs.take i)) j (later (xs.take i) j) := by
    simp only [t,period,e,Option.getD_some]
  obtain ⟨facts,bound⟩ := checked samples (by
    intro xs mem i hi a ha
    apply (existsBits _).choose_spec
    have le : i ≤ xs.length := by rw [Audits.length mem]; omega
    have earlier : incoming commit child reg (t (xs.take i)) links i =
        incoming commit child reg (t xs) links i := by
      cases i with
      | zero => rfl
      | succ n =>
        simp only [incoming,t,period,List.take_take,Nat.min_eq_left (Nat.le_succ n),
          List.getElem?_take_of_lt (Nat.lt_succ_self n)]
    simp only [read,List.length_take_of_le le,earlier]
    simpa only [t,period,List.take_take,Nat.min_self,List.getElem?_take,Nat.lt_irrefl,
      ↓reduceIte,Option.getD_none] using ha)
  have actual (xs) (hx : xs ∈ runs) : seen commit child (t xs) links = observations xs :=
    play xs (by rw [Audits.length hx]; omega)
  exact ⟨t,early,fun xs mem => ⟨actual xs mem,facts xs mem⟩,bound⟩

section
local notation "plain" => (Opening.encode (r := r))
variable (argument : ProductProof (Obs (r+1)) r (r+1))

/-- Everything in the event is directly readable from the verifier's
    input and observations. An earlier discrepancy still counts if
    a later record fails, or if a later product makes it invisible. -/
theorem visible_outputs (proof : ∀ claim h, establishes argument.verify (hasWitness (relation plain)) claim h)
    (root : Bits (r+1)) (links : List (Fin 4))
    (saltFor : List (Fin 4) → Bool) (rest : List (Fin 4) → Fin 4 →
      Bits argument.order.challengeBits × Bits (13*(r+1)) × Memory.Clocks) :
    let p := compose plain argument links
    ∀ f, hits (Audits.sequences (links.length+1)) (fun xs =>
      let obs := p.order.visible verifier (p.order.play f (trials plain argument saltFor rest links xs))
      ∃ t, seen plain argument t links = obs ∧ ∃ past, past <:+ links ∧
        evidence plain argument (some root) t past = true ∧
        ∃ j, output plain argument (t past.length) j 0 ≠
          multiply (root 0) (fun i l => word (Period.messages (t i)).declaration.2 (rightSlot l) 0)
            (j::past)) * 4 ≤ 3 * 4^(links.length+1) := by
  intro p f
  obtain ⟨history,bits,read,_⟩ :=
    frequency plain argument saltFor rest (some root) links readable proof f
  refine Nat.le_trans ?_ (any_output plain argument links (some root) history bits
    (fun xs mem => (read xs mem).2.1))
  apply Nat.mul_le_mul_right
  apply List.countP_mono_left
  simp only [decide_eq_true_eq]
  rintro xs mem ⟨t,obs,past,sub,yes,j,changed⟩
  obtain ⟨view,_,support⟩ := read xs mem
  have same := (seen_eq plain argument links t (history xs)).mp (obs.trans view.symm)
  have sameAt (i) (hi : i ≤ past.length) := same i (Nat.le_trans hi sub.length_le)
  have ok : evidence plain argument (some root) (history xs) past = true := by
    rw [← compose_eq,← (seen_eq plain argument past t (history xs)).mpr sameAt,compose_eq]
    exact yes
  have prior := support.restrict sub
  refine ⟨past,sub,ok,prior,j,?_⟩
  obtain ⟨d,found,_⟩ := account plain argument (some root) (history xs) past ok
  let τ := before bits xs
  have fixedAt (i : Fin (past.length+1)) :=
    (prior i.val (Nat.le_of_lt_succ i.isLt) _ (found i).1).1
  have initial : root 0 = τ 0 0 := by
    have h : some root = some (d 0).left := (found 0).2.1
    rw [Option.some.inj h]
    exact (Opening.fixes_encode ..).mp (fixedAt 0).2.1
  have bit (i : Nat) (hi : i ≤ past.length) (a : Fin 13) :
      word (Period.messages (t i)).declaration.2 a 0 = τ i (early a) := by
    let l : Fin (past.length+1) := ⟨i,Nat.lt_succ_of_le hi⟩
    rw [sameAt i hi,← (declaration plain argument (found l).1).2.2]
    exact (Opening.fixes_encode ..).mp ((fixedAt l).2.2 a)
  have eq (path : List (Fin 4)) (le : path.length ≤ past.length+1) :
      multiply (root 0) (fun i l => word (Period.messages (t i)).declaration.2 (rightSlot l) 0)
        path = intended τ path := by
    induction path with
    | nil => exact initial
    | cons a prev ih =>
      simp only [List.length_cons] at le
      rw [multiply,ih (by omega),bit _ (by omega),early_rightSlot]
      rfl
  have final := bit past.length (Nat.le_refl _) (resultSlot j)
  rw [early_resultSlot] at final
  exact fun h => changed (final.trans (h.trans (eq (j::past) (Nat.le_refl _)).symm))
end

end Verity.Example.Chain
