import constructions.ForcedReads.Join
import constructions.ForcedReads.Passes

/-! The headline: an accepted run of the passes forces every pass's memory traffic, off a stated share
    of executions.

    One pass, counted (`pass`): any events and a staged device with its writer; the count over encoded
    memories (`Encoding`), the reads' seeds (`Seeds`) and the sample coin. The headline is ONE run of
    Core's graph over the declared passes against the strategy the devices induce (`Join`): a short run
    has a short pass (`run_short`), and the passes are counted one at a time (`Passes`). Then the
    parameter point (`valley`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

private theorem kinds {Load m k Z Q : Nat} : ∀ cs : List (Asked Load m k Z Q),
    cs.countP (answered fun x => (decodeOf x).isSome) = cs.countP isLoad + cs.countP isForward
  | [] => rfl
  | c :: cs => by
    have ih := kinds cs
    rcases c with (_ | _ | _) | _ | _ <;> simp only [List.countP_cons,ih] <;>
      simp [isLoad,isForward,answered,decodeOf] <;> omega

private theorem range_fin (p : Nat → Bool) : ∀ n : Nat,
    (List.range n).countP p = (List.finRange n).countP fun i => p i.val := by
  intro n
  induction n generalizing p with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map,List.finRange_succ,List.countP_cons,List.countP_cons,List.countP_map,
      List.countP_map,ih]
    rfl

private theorem join_counts {G A S P c X Dp : Nat} (first : G ≤ A*S + P*c) (hashed : A*Dp ≤ X*P) :
    G*Dp ≤ (c*Dp + X*S)*P :=
  calc G*Dp ≤ (A*S + P*c)*Dp := Nat.mul_le_mul_right _ first
    _ = A*Dp*S + c*Dp*P := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ X*P*S + c*Dp*P := Nat.add_le_add_right (Nat.mul_le_mul_right _ hashed) _
    _ = _ := (Nat.add_comm _ _).trans (by rw [Nat.add_mul (c*Dp) (X*S) P]; congr 1; ac_rfl)

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (samples coins : Nat) (events : List Event) (slots : 0 < N*n)

/-- Every read the pass's coin samples carries the right digest: H of the encoding the read is of. -/
def sampledRight (x : Oracles (N*n) Q R D × Nat) : Bool :=
  (uniform samples x.2 R).all fun j => if h : j < R then dev.right z H0 events slots x.1 ⟨j,h⟩ else true

/-- The device loads in the pass fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the
    distinct credited pairs its reads name. -/
def loadsFew (credit : Fin (N*n) → Bool) (K F a e s : Nat) (x : Oracles (N*n) Q R D) : Bool :=
  decide (b * (deviceCalls dev z H0 events slots x).countP isLoad <
    K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots x) -
      space - b*F - (a*(R + dev.opens.length) + K*e + s))

/-- **A pass is short.** Every read the pass's coin samples carries the right digest although the
    device loads few bits; or two of its reads share a seed, or the device calls H at a read's seed
    before the read is named. -/
def shortPass (credit : Fin (N*n) → Bool) (K F a e s : Nat) (x : Oracles (N*n) Q R D × Nat) : Bool :=
  clash z || early z (dev.ends z H0 events slots x.1) ||
    (sampledRight dev z H0 samples events slots x && loadsFew dev z H0 events slots credit K F a e s x.1)

/-- The headline's count for one sequence of distinct seeds: over the memories, the digests and the
    sample coin. -/
private theorem given_seeds (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, dev.decodes events M = dev.decodes events M')
    {K a s : Nat} (F e : Nat) (work : ∀ x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          sampledRight dev z H0 samples events slots x &&
          decide (b * (deviceCalls dev z H0 events slots x.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots x.1) -
              space - b*F - (a*(R + dev.opens.length) + K*e + s))) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let pn (w : Oracles (N*n) Q R D) := pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots w)
  let T (d : Nat) := (K*d - space - (a*(R + dev.opens.length) + K*e + s)) / b
  let fit (d : Nat) : Bool := decide (space + (a*(R + dev.opens.length) + K*e + s) ≤ K*d)
  let low (w : Oracles (N*n) Q R D) : Bool :=
    fit (pn w) && decide ((dev.ends z H0 events slots w).answers.length ≤ T (pn w)) && high e (dev.right z H0 events slots w)
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      sampledRight dev z H0 samples events slots (w,coin) &&
      decide (b * (deviceCalls dev z H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*(R + dev.opens.length) + K*e + s))) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : b * (deviceCalls dev z H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*(R + dev.opens.length) + K*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (dev.ends z H0 events slots w).answers.length ≤ T (pn w) := by
      have calls : (dev.ends z H0 events slots w).answers.length =
          (deviceCalls dev z H0 events slots w).countP (answered fun x => (decodeOf x).isSome) :=
        (answers_calls (fun g => dev.next (dev.held w.1) g (seen (posOf events) z g.sent.length)) (dev.tells w.1)
          (hashAt (posOf events) (slotOf events slots) w z H0) (dev.decs events w.1) (fun x => (decodeOf x).isSome)
          (fun sent x => by simp [Device.decs,decAt]) dev.steps {}).trans (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !dev.right z H0 events slots w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (dev.right z H0 events slots w) (List.finRange R)
      have fits : fit (pn w) = true := by simp only [fit,decide_eq_true_eq]; omega
      have : high e (dev.right z H0 events slots w) = false := by simpa [low,len,fits] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled_any R bad e many samples coins)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using List.all_eq_true.mp ok.1 j mem
    · simp [bad,h]
  have first := split (List.range coins) (fun x : Oracles (N*n) Q R D × Nat =>
    sampledRight dev z H0 samples events slots x &&
    decide (b * (deviceCalls dev z H0 events slots x.1).countP isLoad < K * pn x.1 - space - b*F - (a*(R + dev.opens.length) + K*e + s)))
    low _ rare (family.flatMap fun M => (tables R D).map (Prod.mk M))
  have small : ∀ d, fit d = true →
      2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^dev.opens.length)) * 2^s ≤ Q^(d-e) := fun d fits =>
    calc 2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^dev.opens.length)) * 2^s
        ≤ 2^space * ((2^b)^(T d) * ((2^a)^R * (2^a)^dev.opens.length)) * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul (Nat.pow_le_pow_left count R) (Nat.pow_le_pow_left count _))))
      _ = 2^(space + b*(T d) + a*R + a*dev.opens.length + s) := by simp only [← Nat.pow_mul,← Nat.pow_add,Nat.add_assoc]
      _ ≤ 2^(K*(d-e)) := Nat.pow_le_pow_right (by decide) (by
        have := Nat.mul_div_le (K*d - space - (a*(R + dev.opens.length) + K*e + s)) b
        have : K*(d-e) = K*d - K*e := Nat.mul_sub K d e
        have := of_decide_eq_true fits
        have : a*(R + dev.opens.length) = a*R + a*dev.opens.length := Nat.mul_add ..
        show space + b*((K*d - space - (a*(R + dev.opens.length) + K*e + s)) / b) + a*R + a*dev.opens.length + s ≤ K*(d-e)
        omega)
      _ = (2^K)^(d-e) := Nat.pow_mul ..
      _ ≤ Q^(d-e) := Nat.pow_le_pow_left word _
  have hashed := digests_need_encodings family credit whole (posOf events) (slotOf events slots) dev.held dev.tells
    decodeOf (dev.decodes events) dev.away dev.opens (fun M sent σ no => by simp [Device.decodes,no]) fixed z H0
    dev.next fit T dev.steps e (2^s) (Nat.pow_pos (by decide)) digests small
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed

private theorem with_seeds {G G1 G2 G3 Dp Zc X LD W coins RR Rt : Nat} (tot : G ≤ G2 + G3 + G1)
    (h1 : G1 * Dp ≤ W * (X * LD)) (h2 : G2 * Zc ≤ LD * coins * (RR * W)) (h3 : G3 * Zc ≤ LD * coins * (Rt * W)) :
    G * (Dp * Zc) ≤ (X * Zc + (Rt + RR) * Dp * coins) * (LD * W) :=
  calc G * (Dp * Zc) ≤ (G2 + G3 + G1) * (Dp * Zc) := Nat.mul_le_mul_right _ tot
    _ = G2 * Zc * Dp + G3 * Zc * Dp + G1 * Dp * Zc := by simp only [Nat.add_mul]; congr 1; congr 1 <;> ac_rfl; ac_rfl
    _ ≤ LD * coins * (RR * W) * Dp + LD * coins * (Rt * W) * Dp + W * (X * LD) * Zc :=
      Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_right _ h2) (Nat.mul_le_mul_right _ h3)) (Nat.mul_le_mul_right _ h1)
    _ = (X * Zc + (Rt + RR) * Dp * coins) * (LD * W) := by
      simp only [Nat.add_mul]
      rw [Nat.add_comm (LD * coins * (RR * W) * Dp),Nat.add_comm _ (W * (X * LD) * Zc)]
      congr 1
      · ac_rfl
      · congr 1 <;> ac_rfl

/-- **One pass, counted.** The pass's events (any writes, re-keys and reads) of N blocks and its
    credited (block, key) pairs (`credit`); a staged device with its writer, any functions (`headline`
    says what a device is). A COUNT over executions x = (z, ((M, v), coin)): z the reads' seeds, each
    uniform among Z; M the memory, of a family whole on the credited pairs; v the reads' digests, H at
    each read's seed and encoding; the sample coin, uniform below `coins`. The executions on which the
    pass is short (`shortPass`: every sampled read carries the right digest although the device loads
    few bits, or the seeds clash or are called early) are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s + R·(steps + R)/Z of all.
    `fixed`: what a decode returns does not vary over the family (`under_rules` gives it under both
    resealing rules; without it the count fails, `Toy.stackDecoderOn`). -/
theorem pass (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, dev.decodes events M = dev.decodes events M')
    {K a s : Nat} (F e : Nat) (work : ∀ z x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((tables R Z).flatMap fun z => (((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w))).map (Prod.mk z)).countP (fun x =>
          shortPass dev x.1 H0 samples events slots credit K F a e s x.2) * (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
        (R * dev.steps + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
  simp only [shortPass,loadsFew]
  rcases Nat.eq_zero_or_pos Z with rfl | zpos
  · simp
  let inner := (family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w => (List.range coins).map (Prod.mk w)
  let E (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool :=
    sampledRight dev x.1 H0 samples events slots x.2 &&
    decide (b * (deviceCalls dev x.1 H0 events slots x.2.1).countP isLoad <
      K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends x.1 H0 events slots x.2.1) -
        space - b*F - (a*(R + dev.opens.length) + K*e + s))
  have size : inner.length = family.length * D^R * coins := by
    simp only [inner]; rw [length_product,length_product,length_tables,List.length_range]
  have dp : 0 < D * 2^s := Nat.mul_pos digests (Nat.pow_pos (by decide))
  have one := count_rows (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => !clash x.1 && E x) inner
    (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
      (family.length * D^R) / (D * 2^s)) (tables R Z) fun z _ => by
    cases hc : clash z
    · exact (Nat.le_div_iff_mul_le dp).mpr (by
        simpa [hc,E] using given_seeds dev z H0 samples coins events slots family credit whole fixed F e
          (work z) word count digests pos)
    · simp [hc]
  have two := count_cols (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => clash x.1) (tables R Z)
    (R * R * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr clash_rare
  have three := count_cols (fun (z : Fin R → Fin Z) y => (z,y))
    (fun x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat => early x.1 (dev.ends x.1 H0 events slots x.2.1))
    (tables R Z) (R * dev.steps * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr
      (early_rare (posOf events) (slotOf events slots) dev.held dev.tells (dev.decs events) H0 dev.next dev.steps y.1)
  have tot := Nat.le_trans (List.countP_mono_left (l := (tables R Z).flatMap fun z => inner.map (Prod.mk z))
    (p := fun x => clash x.1 || early x.1 (dev.ends x.1 H0 events slots x.2.1) || E x)
    (q := fun x => (clash x.1 || early x.1 (dev.ends x.1 H0 events slots x.2.1)) || (!clash x.1 && E x))
    fun x _ h => by cases hc : clash x.1 <;> simp_all)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right (count_or _ _ _) _))
  rw [length_tables] at one two three
  rw [size] at two three
  refine with_seeds tot ?_ ?_ ?_
  · calc _ ≤ Z^R * (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
          (family.length * D^R) / (D * 2^s)) * (D * 2^s) := Nat.mul_le_mul_right _ one
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * R * Z^R / Z) * Z := Nat.mul_le_mul_right _ two
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * dev.steps * Z^R / Z) * Z := Nat.mul_le_mul_right _ three
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)

end

/-! Passes. -/

private theorem reorder {S A V : Type} (zs : List S) (fam : List A) (vs : List V) (coins : Nat)
    (p : S → A → V → Nat → Bool) :
    (fam.flatMap fun M => (zs.flatMap fun z => (vs.flatMap fun v => (List.range coins).map (Prod.mk v)).map
        (Prod.mk z)).map (Prod.mk M)).countP (fun w => p w.2.1 w.1 w.2.2.1 w.2.2.2) =
      (zs.flatMap fun z => ((fam.flatMap fun M => vs.map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).map (Prod.mk z)).countP (fun x => p x.1 x.2.1.1 x.2.1.2 x.2.2) := by
  let F (M : A) (z : S) : List (S × A × V × Nat) := vs.flatMap fun v => (List.range coins).map fun c => (z,M,v,c)
  have left : (fam.flatMap fun M => (zs.flatMap fun z => (vs.flatMap fun v => (List.range coins).map (Prod.mk v)).map
      (Prod.mk z)).map (Prod.mk M)) = (fam.flatMap fun M => zs.flatMap (F M)).map fun t => (t.2.1,t.1,t.2.2) := by
    simp only [F,List.map_flatMap,List.map_map,Function.comp_def]
  have right : (zs.flatMap fun z => ((fam.flatMap fun M => vs.map (Prod.mk M)).flatMap fun w =>
      (List.range coins).map (Prod.mk w)).map (Prod.mk z)) =
      (zs.flatMap fun z => fam.flatMap fun M => F M z).map fun t => (t.1,(t.2.1,t.2.2.1),t.2.2.2) := by
    simp only [F,List.map_flatMap,List.map_map,List.flatMap_assoc,List.flatMap_map,Function.comp_def]
  rw [left,right,List.countP_map,List.countP_map,count_swap]
  rfl

section
variable {N n R Z Q D k Load space b : Nat}
variable (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
  (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
  (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (samples coins C O : Nat) (slots : 0 < N*n)
  (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K F a e s : Nat)

/-- The passes of an execution: pass p's device is `dev` of the coins of the passes before it. -/
def stagesOf (ys : List (Pass R Z D)) : List (Stage N n R Z Q D k Load space b) :=
  ys.mapIdx fun p y => ⟨dev (ys.take p),y.1,y.2.1,y.2.2,reveal (ys.take p)⟩

/-- **The run is short.** The run of Core's graph over the declared passes against the strategy the
    devices induce is accepted and no pass opens a collision of the commitment, although in some pass
    the device loads fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct
    credited pairs the pass's reads name; or in some pass two reads share a seed, a read has the seed
    of a read of an earlier pass, or the device calls H at a read's seed before the read is named. -/
def runShort (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) : Bool :=
  somePass (fun h M y => clash y.1 || reused h y ||
    early y.1 ((dev h).ends y.1 H0 (upTo events h.length) slots (M,y.2.1))) M ys ||
  (runAccepted M H0 commit samples coins events (stagesOf dev reveal ys) C O slots &&
    ((List.range ys.length).all fun p => match (stagesOf dev reveal ys)[p]? with
      | some st => !opensCollision M H0 commit events (stagesOf dev reveal ys) C O slots p st
      | none => true) &&
    somePass (fun h M y => loadsFew (dev h) y.1 H0 (upTo events h.length) slots (credit h) K F a e s (M,y.2.1)) M ys)

/-- **A short run has a short pass.** If the run is short, then some pass is short as the count takes
    it (`shortPass`, for the pass's events with the earlier writes and re-keys restated at their head,
    `upTo`), or has the seed of a read of an earlier pass. ONE execution of Core's graph over the
    passes, each sample coin below `coins`; no assumption (`join_passes`). -/
theorem run_short (M : Fin (N*n) → Fin Q) (ys : List (Pass R Z D)) (lens : ys.length = events.length)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n) (below : ∀ y ∈ ys, y.2.2 < coins)
    (short : runShort events dev H0 commit reveal samples coins C O slots credit K F a e s M ys = true) :
    somePass (fun h M y => shortPass (dev h) y.1 H0 samples (upTo events h.length) slots (credit h) K F a e s
      ((M,y.2.1),y.2.2) || reused h y) M ys = true := by
  simp only [runShort,Bool.or_eq_true,Bool.and_eq_true] at short
  rcases short with seeds | ⟨⟨acc,free⟩,few⟩
  · obtain ⟨p,mp,hp⟩ := List.any_eq_true.mp seeds
    refine List.any_eq_true.mpr ⟨p,mp,?_⟩
    cases hy : ys[p]? with
    | none => simp [hy] at hp
    | some y =>
      simp only [hy,Bool.or_eq_true] at hp ⊢
      simp only [shortPass,Bool.or_eq_true]
      rcases hp with (c | r) | e
      · exact .inl (.inl (.inl c))
      · exact .inr r
      · exact .inl (.inl (.inr e))
  · obtain ⟨p,mp,hp⟩ := List.any_eq_true.mp few
    have lt := List.mem_range.mp mp
    refine List.any_eq_true.mpr ⟨p,mp,?_⟩
    obtain ⟨y,hy⟩ : ∃ y, ys[p]? = some y := ⟨ys[p],List.getElem?_eq_getElem lt⟩
    simp only [hy] at hp ⊢
    have len : (ys.take p).length = p := by rw [List.length_take]; omega
    rw [len] at hp ⊢
    cases hc : clash y.1
    rotate_left
    · simp [shortPass,hc]
    cases hr : reused (ys.take p) y
    rotate_left
    · simp
    have at_ : (stagesOf dev reveal ys)[p]? = some ⟨dev (ys.take p),y.1,y.2.1,y.2.2,reveal (ys.take p)⟩ := by
      simp [stagesOf,List.getElem?_mapIdx,hy]
    have nocol := List.all_eq_true.mp free p mp
    simp only [at_,Bool.not_eq_true'] at nocol
    have right := join_passes M H0 commit samples coins events (stagesOf dev reveal ys) C O slots
      (by simp [stagesOf,lens]) reads room
      (fun st m => by
        obtain ⟨q,ltq,rfl⟩ := List.mem_mapIdx.mp m
        exact below _ (List.getElem_mem ltq))
      acc at_ (distinct_of_no_clash hc)
      (fun q st' ltq atq i j eq => by
        have ltq' : q < ys.length := by omega
        simp only [stagesOf,List.getElem?_mapIdx,List.getElem?_eq_getElem ltq',Option.map_some,Option.some.injEq] at atq
        subst atq
        have : reused (ys.take p) y = true := List.any_eq_true.mpr ⟨i,List.mem_finRange i,by
          simp only [List.contains_eq_mem,decide_eq_true_eq,List.mem_flatMap,List.mem_map]
          exact ⟨ys[q],List.mem_take_iff_getElem.mpr ⟨q,by omega,rfl⟩,j,List.mem_finRange j,eq⟩⟩
        rw [hr] at this; cases this)
      nocol
    simp only [shortPass,sampledRight,Bool.or_eq_true,Bool.and_eq_true]
    refine .inl (.inr ⟨List.all_eq_true.mpr fun j mem => ?_,hp⟩)
    split
    · next h => exact right ⟨j,h⟩ mem
    · rfl

/-- **The headline: an accepted run forces every pass's traffic.** Declared: the events of each of the
    P passes (any writes, re-keys and reads: R reads a pass, at most n keys in the run) of N blocks,
    and the pairs credited in each pass. The execution: x = (M, y_1 … y_P), M the memory, a K-bit word
    for each (block, key) pair of the run, of a family whole on every pass's credited pairs; y_p the
    coins of pass p: its reads' seeds, each uniform among Z, their digests (H at each read's seed and
    encoding), and its own sample coin, uniform below `coins`. The prover in pass p, after the passes
    h = (y_1 … y_{p−1}), is the staged device `dev h` with its writer, any functions of h: it carries
    `(dev h).held M`, one of 2^space values, any function of the memory and of everything before the
    pass, into the pass, and then takes its steps, each chosen from all it has seen (what it carried,
    the memory's answers, decode and H answers, the words it put out, the seeds of the reads it has
    named): a load; a forward call; a decode call of a pair of `opens` and a word, answered with the
    pair's data if the word is the pair's and by `away`, fixed outside the count, if not; H at any
    seed and word; or its next word, in the order of the pass's events with the earlier writes and
    re-keys restated at their head (`upTo`): a write's data and salt (the writer's, `prior`, for a
    write of an earlier pass), a read's block and digest. Inside the pass it keeps all it gets.
    The run is ONE run of Core's graph over the passes (`passGraph`) against ONE strategy, the one the
    devices induce (`inducedRun`), checked with the execution's scheme (`schemeRun`).
    A COUNT over executions: those on which the run is short (`runShort`: accepted with no collision
    of the commitment opened although in some pass the device loads fewer than
    K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct credited pairs the pass's reads
    name; or a pass's seeds clash, repeat an earlier pass's, or are called before their read is named)
    are at most a share
    P·[(1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s + R·(2^a + R·P)/Z]. On every
    other execution an accepted run that opens no collision loads at least K·d − … bits in every pass.
    By kind. Hardware: the state outside the audited memory is `space` bits at each pass boundary; the
    device learns of the memory only by loads, decode calls and at most F forward calls a pass (`work`);
    it takes fewer than 2^a steps a pass. Idealized primitive, the codec's permutation: the family is
    whole on the credited pairs (`whole`), and a decode call away from the pair's word is answered by a
    function fixed outside the count; error (R+1)·2^-s a pass. Idealized primitive, H a random
    function: R/D for its digests and R·(2^a + R·P)/Z for its seeds, a pass; in a pass the device's
    calls at another pass's seed are answered by H0, fixed outside the count (`Open`, `OtherSeeds`).
    No assumption: the sample, error (1 − (e+1)/R)^samples·(1 + R^samples/coins) a pass. A break
    returned: a collision of the commitment opened. On the data, `fixed`: in each pass, what a decode
    of a pair of `opens` returns does not vary over the family; `under_rules` derives it, and `whole`,
    from both resealing rules. Proof: a short run has a short pass (`run_short`, ONE execution); fix
    what came before a pass, count the pass (`pass`), sum (`passes_count`). -/
theorem headline (family : List (Fin (N*n) → Fin Q)) (whole : ∀ h, Whole (credit h) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family,
      (dev h).decodes (upTo events h.length) M = (dev h).decodes (upTo events h.length) M')
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    (family.flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R * events.length) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) := by
  rcases Nat.eq_zero_or_pos (D * 2^s * Z) with z0 | dpos
  · rw [z0]; exact Nat.zero_le _
  have zpos : 0 < Z := Nat.pos_of_ne_zero fun h => by simp [h] at dpos
  generalize hnum : ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
    (R * 2^a + R * R) * (D * 2^s) * coins = NUM
  generalize hP : events.length = P
  let bad (h : List (Pass R Z D)) (M : Fin (N*n) → Fin Q) (y : Pass R Z D) : Bool :=
    shortPass (dev h) y.1 H0 samples (upTo events h.length) slots (credit h) K F a e s ((M,y.2.1),y.2.2) || reused h y
  have one : ∀ h, (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
      shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h) K F a e s
        ((w.1,w.2.2.1),w.2.2.2)) ≤ NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) := fun h => by
    refine (Nat.le_div_iff_mul_le dpos).mpr ?_
    have one := pass (dev h) H0 samples coins (upTo events h.length) slots family (credit h) (whole h)
      (fixed h) (K := K) (s := s) F e (work h) word (count h) digests pos
    have order := reorder (tables R Z) family (tables R D) coins fun z M v c =>
      shortPass (dev h) z H0 samples (upTo events h.length) slots (credit h) K F a e s ((M,v),c)
    refine Nat.le_trans (Nat.le_of_eq (congrArg (· * (D * 2^s * Z)) order)) (Nat.le_trans one
      (Nat.mul_le_mul_right _ ?_))
    rw [← hnum]
    have : R * (dev h).steps ≤ R * 2^a := Nat.mul_le_mul_left _ (by have := count h; omega)
    exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))) _
  have two : ∀ h : List (Pass R Z D), h.length < P →
      (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w => reused h w.2) ≤
      family.length * (D^R * coins * (R * ((P-1) * R) * Z^R / Z)) := fun h lt => by
    refine count_rows Prod.mk (fun w : (Fin (N*n) → Fin Q) × Pass R Z D => reused h w.2) _ _ family fun M _ => ?_
    have := count_cols (fun (z : Fin R → Fin Z) (y : (Fin R → Fin D) × Nat) => (z,y)) (fun y => reused h y)
      (tables R Z) (R * ((P-1) * R) * Z^R / Z) ((tables R D).flatMap fun v => (List.range coins).map (Prod.mk v))
      fun y _ => (Nat.le_div_iff_mul_le zpos).mpr (Nat.le_trans
        (reused_rare (R := R) (h.flatMap fun y' => (List.finRange R).map y'.1)) (by
          rw [length_tables]
          refine Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ ?_)
          have : ∀ l : List (Pass R Z D), (l.flatMap fun y' => (List.finRange R).map y'.1).length = l.length * R :=
            fun l => by
              induction l with
              | nil => simp
              | cons y' l ih =>
                rw [List.flatMap_cons,List.length_append,ih,List.length_map,List.length_finRange,List.length_cons,
                  Nat.succ_mul,Nat.add_comm]
          rw [this h]; exact Nat.mul_le_mul_right _ (by omega)))
    rw [length_product,length_tables,List.length_range] at this
    exact this
  have all := passes_count family (passes R Z D coins) bad
    (NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) + family.length * (D^R * coins * (R * ((P-1) * R) * Z^R / Z))) P
    fun h lt => Nat.le_trans (count_or _ _ _) (Nat.add_le_add (one h) (two h lt))
  have len : (passes R Z D coins).length = Z^R * (D^R * coins) := by
    simp only [passes]; rw [length_product,length_product,length_tables,length_tables,List.length_range]
  rw [len] at all
  have runs := List.countP_mono_left (l := family.flatMap fun M => (seqs (passes R Z D coins) P).map (Prod.mk M))
    (p := fun w => runShort events dev H0 commit reveal samples coins C O slots credit K F a e s w.1 w.2)
    (q := fun w => somePass bad w.1 w.2) fun w m short => by
      obtain ⟨M,_,m⟩ := List.mem_flatMap.mp m
      obtain ⟨ys,mys,rfl⟩ := List.mem_map.mp m
      obtain ⟨lens,each⟩ := mem_seqs _ _ _ mys
      exact run_short events dev H0 commit reveal samples coins C O slots credit K F a e s M ys (lens.trans hP.symm)
        reads room (fun y my => by
          have := each y my
          simp only [passes,List.mem_flatMap,List.mem_map] at this
          obtain ⟨_,_,_,⟨_,_,c,mc,rfl⟩,rfl⟩ := this
          exact List.mem_range.mp mc) short
  rcases P with _ | P
  · rw [Nat.le_zero.mp (Nat.le_trans runs (Nat.le_trans all (by simp)))]; simp
  have seeds : R * ((P+1-1) * R) * Z^R / Z * Z ≤ R * R * P * Z^R :=
    Nat.le_trans (Nat.div_mul_le_self ..) (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl))
  have num : NUM + R * R * P * (D * 2^s) * coins =
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
        (R * 2^a + R * R * (P+1)) * (D * 2^s) * coins := by
    rw [← hnum,Nat.mul_succ (R*R) P,Nat.add_assoc,← Nat.add_mul,← Nat.add_mul]
    congr 3; omega
  rw [← num]
  generalize Z^R * (D^R * coins) = Y at all ⊢
  have hA : NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) * (D * 2^s * Z) ≤ NUM * (family.length * D^R * Z^R) :=
    Nat.div_mul_le_self ..
  generalize NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) = A at all hA ⊢
  generalize R * ((P+1-1) * R) * Z^R / Z = X at all seeds ⊢
  have eB : family.length * (D^R * coins * X) * (D * 2^s * Z) = family.length * D^R * coins * (D * 2^s) * (X * Z) := by
    ac_rfl
  have eW : family.length * D^R * coins * (D * 2^s) * (R * R * P * Z^R) =
      R * R * P * (D * 2^s) * coins * (family.length * D^R * Z^R) := by ac_rfl
  calc _ ≤ (P+1) * (Y^(P+1-1) * (A + family.length * (D^R * coins * X))) * (D * 2^s * Z) :=
        Nat.mul_le_mul_right _ (Nat.le_trans runs all)
    _ = (P+1) * Y^(P+1-1) * (A * (D * 2^s * Z) + family.length * D^R * coins * (D * 2^s) * (X * Z)) := by
        rw [← eB,← Nat.add_mul]; ac_rfl
    _ ≤ (P+1) * Y^(P+1-1) * (NUM * (family.length * D^R * Z^R) +
          family.length * D^R * coins * (D * 2^s) * (R * R * P * Z^R)) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add hA (Nat.mul_le_mul_left _ seeds))
    _ = _ := by rw [eW,← Nat.add_mul]; ac_rfl

end

/-! The parameter point. -/

private theorem errors {G c S P W D Zc T m1 m p p' : Nat}
    (h : G*(D*p*Zc) ≤ ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*(P*W))
    (sample : c*(4*p') ≤ 2*S) (union : m1*(8*p') ≤ p) (digest : m*(8*p') ≤ D) (seeds : T*(4*p') ≤ Zc)
    (pos : 0 < D) (ppos : 0 < p) (zpos : 0 < Zc) : G*p' ≤ S*(P*W) := by
  have d1 : c*(8*p') = 2*(c*(4*p')) := by rw [show 8*p' = 2*(4*p') by omega,Nat.mul_left_comm]
  have d4 : T*(8*p') = 2*(T*(4*p')) := by rw [show 8*p' = 2*(4*p') by omega,Nat.mul_left_comm]
  have t1 : c*(8*p')*(D*p*Zc*(P*W)) ≤ 4*S*(D*p*Zc*(P*W)) := Nat.mul_le_mul_right _ (by omega)
  have t2 : m1*(8*p')*(D*S*Zc*(P*W)) ≤ p*(D*S*Zc*(P*W)) := Nat.mul_le_mul_right _ union
  have t3 : m*(8*p')*(p*S*Zc*(P*W)) ≤ D*(p*S*Zc*(P*W)) := Nat.mul_le_mul_right _ digest
  have t4 : T*(8*p')*(D*p*S*(P*W)) ≤ 2*Zc*(D*p*S*(P*W)) := Nat.mul_le_mul_right _ (by omega)
  have e0 : D*p*Zc*(8*(G*p')) = G*(D*p*Zc)*(8*p') := by ac_rfl
  have e1 : ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*(P*W)*(8*p') =
      c*(8*p')*(D*p*Zc*(P*W)) + (m1*(8*p')*(D*S*Zc*(P*W)) + m*(8*p')*(p*S*Zc*(P*W))) + T*(8*p')*(D*p*S*(P*W)) := by
    simp only [Nat.add_mul]
    congr 1
    · congr 1
      · ac_rfl
      · congr 1 <;> ac_rfl
    · ac_rfl
  have e2 : 4*S*(D*p*Zc*(P*W)) = 4*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have e3 : p*(D*S*Zc*(P*W)) = D*p*Zc*(S*(P*W)) := by ac_rfl
  have e4 : D*(p*S*Zc*(P*W)) = D*p*Zc*(S*(P*W)) := by ac_rfl
  have e5 : 2*Zc*(D*p*S*(P*W)) = 2*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have e6 : D*p*Zc*(8*(S*(P*W))) = 8*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have h' := Nat.mul_le_mul_right (8*p') h
  have : D*p*Zc*(8*(G*p')) ≤ D*p*Zc*(8*(S*(P*W))) := by
    rw [e0,e6]; rw [e1] at h'; rw [e2] at t1; rw [e3] at t2; rw [e4] at t3; rw [e5] at t4
    omega
  have := Nat.le_of_mul_le_mul_left this (Nat.mul_pos (Nat.mul_pos pos ppos) zpos)
  omega

/-- If the failing reads are at least one in k and t = k·j reads are sampled, all sampled reads pass on
    at most a share 2^-j of the coins, given (1 − 1/k)^k ≤ 1/2. -/
private theorem thin {m c k j t : Nat} (reads : t = k*j) (share : c*k ≤ m*(k-1)) (half : (k-1)^k * 2 ≤ k^k)
    (pos : 0 < k) : c^t * 2^j ≤ m^t := by
  subst reads
  refine Nat.le_of_mul_le_mul_right ?_ (Nat.pow_pos pos : 0 < k^(k*j))
  calc c^(k*j) * 2^j * k^(k*j) = (c*k)^(k*j) * 2^j := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ (m*(k-1))^(k*j) * 2^j := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left share _)
    _ = m^(k*j) * ((k-1)^k * 2)^j := by rw [Nat.mul_pow m,Nat.mul_pow _ 2,Nat.pow_mul (k-1),Nat.mul_assoc]
    _ ≤ m^(k*j) * (k^k)^j := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left half _)
    _ = m^(k*j) * k^(k*j) := by rw [← Nat.pow_mul k]

private theorem total {A c f p Y : Nat} (y : Y = A * (A * c)) :
    c * ((p+1) * Y^p * f * A * A) = (p+1) * (f * Y^(p+1)) := by
  rw [Nat.pow_succ,y]; ac_rfl

/-- **The parameter point**, the headline's value at the 5-minute valley's sizes, with nothing
    evaluated: P passes, each of any declared events with at most 3·2^20 reads of K-bit blocks (96 GiB
    is 3·2^20 blocks of K = 2^18 bits), 256-bit digests and seeds, 4096·128 reads opened by the pass's
    sample coin of any range that holds R^(4096·128), a staged device of fewer than 2^40 steps a pass,
    e = 767 reads missed (one in 4096 of all), s = 152. A COUNT over executions: those on which some
    pass is short (accepted with no collision opened although the device loads in it fewer than
    K·d − space − b·F − (40·(R + #opens) + K·767 + 152) bits, d the credited pairs the pass's reads name; or its
    seeds clash or are called early) are at most a share P·2^-126; a pass: 2^-127 for the sample and
    its coin's range, R/2^256 for H's digests, (R+1)·2^-152 for the permutation and R·(2^40 + R)/2^256
    for the seeds. Hypotheses as in `headline`. -/
theorem valley {N n R k Load space b K : Nat} (le : R ≤ 3 * 2^20) (events : List (List Event))
    (few : events.length ≤ 2^64)
    (dev : List (Pass R (2^256) (2^256)) → Device (N*n) R (2^256) (2^K) (2^256) k Load space b)
    (H0 : Fin (2^256) × Fin (2^K) → Fin (2^256)) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R (2^256) (2^256)) → Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin (2^K))) (credit : List (Pass R (2^256) (2^256)) → Fin (N*n) → Bool)
    (whole : ∀ h, Whole (credit h) family)
    (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family,
      (dev h).decodes (upTo events h.length) M = (dev h).decodes (upTo events h.length) M') (F : Nat)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^40) (wide : R^(4096*128) ≤ coins) (pos : 0 < b) :
    (family.flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal (4096*128) coins C O slots credit K F 40 767 152 w.1 w.2) * 2^126 ≤
      events.length * (family.length * ((2^256)^R * ((2^256)^R * coins))^events.length) := by
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  rw [← samples] at wide ⊢
  have h := headline events dev H0 commit reveal S coins C O slots credit K F 40 767 152 family whole fixed
    reads room work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos
  generalize events.length = P at h few ⊢
  rcases P with _ | P
  · have dp : 0 < 2^256 * 2^152 * 2^256 :=
      Nat.mul_pos (Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))) (Nat.pow_pos (by decide))
    rcases Nat.mul_eq_zero.mp (Nat.le_zero.mp (by simpa using h)) with zero | zero
    · rw [zero]; simp
    · exact absurd zero (Nat.ne_of_gt dp)
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by clear h few; omega) half (by decide)
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  have calls : R * 2^40 + R * R * (P+1) ≤ 2^109 := by
    have r : R ≤ 2^22 := by omega
    calc R * 2^40 + R * R * (P+1) ≤ 2^22 * 2^40 + 2^22 * 2^22 * 2^64 :=
          Nat.add_le_add (Nat.mul_le_mul_right _ r) (Nat.mul_le_mul (Nat.mul_le_mul r r) few)
      _ ≤ 2^109 := by decide
  generalize hY : ((2^256)^R * ((2^256)^R * coins)) = Y at h ⊢
  have shaped : ∀ G NUM : Nat, G * (2^256 * 2^152 * 2^256) ≤ (P+1) * (Y^(P+1-1) * NUM) * (family.length * (2^256)^R * (2^256)^R) →
      G * (2^256 * 2^152 * 2^256) ≤ NUM * ((P+1) * Y^P * family.length * (2^256)^R * (2^256)^R) := fun G NUM h =>
    Nat.le_trans h (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl))
  have := errors (shaped _ _ h) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (by omega : R+1 ≤ 2^23)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^120)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ calls) (by decide))
    (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))
  exact Nat.le_trans this (Nat.le_of_eq (total hY.symm))

end Verity.ForcedReads
