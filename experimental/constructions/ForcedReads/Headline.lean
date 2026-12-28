import constructions.ForcedReads.Seeds
import constructions.ForcedReads.Passes

/-! The headline: in every pass an accepted run forces the pass's memory traffic, off a stated share of
    executions.

    One pass (`pass`): any declared events (writes, re-keys and reads) and a staged device with its
    writer; it joins the run on Core's graph (`Sound`, `Device`) to the count over encoded memories
    (`Encoding`) and over the reads' seeds (`Seeds`). The headline is the run of P passes, each closed by
    its own sample coin, the device carrying `space` bits across each boundary (`Passes`). Then the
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
  (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) Q R D → Nat → List Nat)
  (samples coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)

/-- **A pass is short.** The pass's run is accepted with no collision opened although the device loads
    fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct credited pairs its
    reads name; or two of its reads share a seed, or the device calls H at a read's seed before the
    read is named. -/
def shortPass (credit : Fin (N*n) → Bool) (K F a e s : Nat) (x : Oracles (N*n) Q R D × Nat) : Bool :=
  clash z || early z (dev.ends z H0 events slots x.1) ||
    (acceptedNoCollision dev z H0 commit reveal samples coins events C O slots x &&
    decide (b * (deviceCalls dev z H0 events slots x.1).countP isLoad <
      K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots x.1) -
        space - b*F - (a*(R + dev.opens.length) + K*e + s)))

/-- The headline's count for one sequence of distinct seeds: over the memories, the digests and the
    sample coin. -/
private theorem given_seeds (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, dev.decodes events M = dev.decodes events M')
    {K a s : Nat} (F e : Nat) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (distinct : Function.Injective z) (work : ∀ x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev z H0 commit reveal samples coins events C O slots x &&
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
      acceptedNoCollision dev z H0 commit reveal samples coins events C O slots (w,coin) &&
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
    · simpa [bad,h] using join dev z H0 commit reveal samples coins events C O slots reads room distinct (w,coin)
        (List.mem_range.mp below) ok.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range coins) (fun x : Oracles (N*n) Q R D × Nat =>
    acceptedNoCollision dev z H0 commit reveal samples coins events C O slots x &&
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

/-- **One pass.** Declared: the pass's events (any writes, re-keys and reads: R reads, at most n keys)
    of N blocks, a write at their head restating each block held, and which (block, key) pairs are
    credited (`credit`). The prover is a staged device with its writer, any functions. The writer
    (`dev.prior`) fixed, before the pass, the data and salt of the blocks held: any function of the
    memory. The device carries `dev.held M`, one of 2^space values, into the pass, and then takes its
    steps, each chosen from all it has seen (what it carried, the memory's answers, decode and H
    answers, the words it put out, the seeds of the reads it has named): a load; a forward call; a
    decode call of a pair of `dev.opens` and a word, answered with the pair's data if the word is the
    pair's and by `dev.away`, fixed outside the count, if not; H at any seed and word; or its next
    word: the data or salt of a write it makes in the pass, the block a read names or the read's
    digest, put out before the next event's. Inside the pass it keeps all it gets.
    A COUNT over executions x = (z, ((M, v), coin)): z the reads' seeds, each uniform among Z; M the
    memory, of a family whole on the credited pairs, a K-bit word for each (block, key) pair, the
    encoding under the key of the data committed; v the reads' digests, H at each read's seed and
    encoding; the sample coin, uniform below `coins`. Each is one run of Core's graph for the events
    against the strategy the device induces (`induced`). The executions on which the pass is short
    (`shortPass`) are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s + R·(steps + R)/Z of all.
    `fixed`: what a decode returns does not vary over the family (`under_rules` gives it under both
    resealing rules; without it the count fails, `Toy.stackDecoder`). -/
theorem pass (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, dev.decodes events M = dev.decodes events M')
    {K a s : Nat} (F e : Nat) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (work : ∀ z x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((tables R Z).flatMap fun z => (((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w))).map (Prod.mk z)).countP (fun x =>
          shortPass dev x.1 H0 commit reveal samples coins events C O slots credit K F a e s x.2) * (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
        (R * dev.steps + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
  simp only [shortPass]
  rcases Nat.eq_zero_or_pos Z with rfl | zpos
  · simp
  let inner := (family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w => (List.range coins).map (Prod.mk w)
  let E (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool :=
    acceptedNoCollision dev x.1 H0 commit reveal samples coins events C O slots x.2 &&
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
        simpa [hc,E] using given_seeds dev z H0 commit reveal samples coins events C O slots family credit whole fixed F e
          reads room (distinct_of_no_clash hc) (work z) word count digests pos)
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

/-- A pass's coins: its reads' seeds, their digests, its sample coin. -/
abbrev Pass (R Z D : Nat) := (Fin R → Fin Z) × (Fin R → Fin D) × Nat

/-- Every pass: seeds among Z, digests among D, the sample coin below `coins`. -/
def passes (R Z D coins : Nat) : List (Pass R Z D) :=
  (tables R Z).flatMap fun z => ((tables R D).flatMap fun v => (List.range coins).map (Prod.mk v)).map (Prod.mk z)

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

/-- **The headline: every pass forces its traffic.** A run of P passes of N blocks. The execution:
    x = (M, y_1 … y_P), M the memory, a K-bit word for each (block, key) pair of the run, of a family
    whole on every pass's credited pairs; y_p the coins of pass p: its reads' seeds, each uniform among
    Z, their digests (H at each read's seed and encoding), and its own sample coin, uniform below
    `coins`. Pass p, after the passes h = (y_1 … y_{p−1}): declared events `events h` (R reads, at most
    n keys; a write at their head restates each block held) and credited pairs `credit h`; the prover
    in it is the staged device `dev h` with its writer, any functions of h (`pass` says what a device
    is). So the state carried into the pass, `(dev h).held M`, is `space` bits, any function of the
    memory and of everything before the pass; inside the pass the device keeps all it loads, decodes
    and puts out. The pass's run is Core's graph for its events against the strategy `dev h` induces.
    A COUNT over executions: those on which SOME pass is short (`shortPass`: accepted with no collision
    of the commitment opened although the device loads in that pass fewer than
    K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the distinct credited pairs the pass's reads
    name; or its seeds clash or are called before their read is named) are at most a share
    P·[(1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s + R·(2^a + R)/Z]: P times one
    pass's (`pass`, P = 1). On every other execution, every accepted pass loads at least K·d − … bits.
    By kind. Hardware: the state outside the audited memory is `space` bits at each pass boundary; the
    device learns of the memory only by loads, decode calls and at most F forward calls a pass (`work`);
    it takes fewer than 2^a steps a pass. Idealized primitive, the codec's permutation: the family is
    whole on the credited pairs (`whole`), and a decode call away from the pair's word is answered by a
    function fixed outside the count; error (R+1)·2^-s a pass. Idealized primitive, H a random
    function: R/D for its digests and R·(2^a + R)/Z for its seeds, a pass. No assumption: the sample,
    error (1 − (e+1)/R)^samples·(1 + R^samples/coins) a pass. A break returned: a collision of the
    commitment opened. On the data, `fixed`: in each pass, what a decode of a pair of `opens` returns
    does not vary over the family; `under_rules` derives it, and `whole`, from both resealing rules for
    the family given the words under keys no longer in use. Proof: fix what came before a pass, count
    the pass (`pass`), sum (`passes_count`). -/
theorem headline {N n R Z Q D k Load space b : Nat} (P : Nat)
    (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b) (H0 : Fin Z × Fin Q → Fin D)
    (commit : Nat → Nat → Nat) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)
    (samples coins : Nat) (events : List (Pass R Z D) → List Event) (C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin Q)) (credit : List (Pass R Z D) → Fin (N*n) → Bool)
    (whole : ∀ h, Whole (credit h) family) (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, (dev h).decodes (events h) M = (dev h).decodes (events h) M')
    {K a s : Nat} (F e : Nat)
    (reads : ∀ h, (events h).count .read = R) (room : ∀ h, keyCount (events h) ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (events h) slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : ∀ h, (dev h).steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    (family.flatMap fun M => (seqs (passes R Z D coins) P).map (Prod.mk M)).countP (fun w =>
        somePass (fun h M y => shortPass (dev h) y.1 H0 commit (reveal h) samples coins (events h) C O slots
          (credit h) K F a e s ((M,y.2.1),y.2.2)) w.1 w.2) * (D * 2^s * Z) ≤
      P * ((Z^R * (D^R * coins))^(P-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins)) * (family.length * D^R * Z^R) := by
  rcases Nat.eq_zero_or_pos (D * 2^s * Z) with z0 | dpos
  · rw [z0]; exact Nat.zero_le _
  generalize hnum : ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
    (R * 2^a + R * R) * (D * 2^s) * coins = NUM
  have each : ∀ h, (family.flatMap fun M => (passes R Z D coins).map (Prod.mk M)).countP (fun w =>
      shortPass (dev h) w.2.1 H0 commit (reveal h) samples coins (events h) C O slots (credit h) K F a e s
        ((w.1,w.2.2.1),w.2.2.2)) ≤ NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) := fun h => by
    refine (Nat.le_div_iff_mul_le dpos).mpr ?_
    have one := pass (dev h) H0 commit (reveal h) samples coins (events h) C O slots family (credit h) (whole h)
      (fixed h) (K := K) (s := s) F e (reads h) (room h) (work h) word (count h) digests pos
    have order := reorder (tables R Z) family (tables R D) coins fun z M v c =>
      shortPass (dev h) z H0 commit (reveal h) samples coins (events h) C O slots (credit h) K F a e s ((M,v),c)
    refine Nat.le_trans (Nat.le_of_eq (congrArg (· * (D * 2^s * Z)) order)) (Nat.le_trans one
      (Nat.mul_le_mul_right _ ?_))
    rw [← hnum]
    have : R * (dev h).steps ≤ R * 2^a := Nat.mul_le_mul_left _ (by have := count h; omega)
    exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))) _
  have all := passes_count family (passes R Z D coins) (fun h M y => shortPass (dev h) y.1 H0 commit (reveal h)
    samples coins (events h) C O slots (credit h) K F a e s ((M,y.2.1),y.2.2)) _ each P
  have len : (passes R Z D coins).length = Z^R * (D^R * coins) := by
    simp only [passes]; rw [length_product,length_product,length_tables,length_tables,List.length_range]
  rw [len] at all
  calc _ ≤ P * ((Z^R * (D^R * coins))^(P-1) * (NUM * (family.length * D^R * Z^R) / (D * 2^s * Z))) * (D * 2^s * Z) :=
        Nat.mul_le_mul_right _ all
    _ = P * (Z^R * (D^R * coins))^(P-1) * (NUM * (family.length * D^R * Z^R) / (D * 2^s * Z) * (D * 2^s * Z)) := by
        ac_rfl
    _ ≤ P * (Z^R * (D^R * coins))^(P-1) * (NUM * (family.length * D^R * Z^R)) :=
        Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
    _ = _ := by ac_rfl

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
theorem valley {N n R k Load space b K : Nat} (le : R ≤ 3 * 2^20) (P : Nat)
    (dev : List (Pass R (2^256) (2^256)) → Device (N*n) R (2^256) (2^K) (2^256) k Load space b)
    (H0 : Fin (2^256) × Fin (2^K) → Fin (2^256)) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R (2^256) (2^256)) → Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins : Nat) (events : List (Pass R (2^256) (2^256)) → List Event) (C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin (2^K))) (credit : List (Pass R (2^256) (2^256)) → Fin (N*n) → Bool)
    (whole : ∀ h, Whole (credit h) family) (fixed : ∀ h, ∀ M ∈ family, ∀ M' ∈ family, (dev h).decodes (events h) M = (dev h).decodes (events h) M') (F : Nat)
    (reads : ∀ h, (events h).count .read = R) (room : ∀ h, keyCount (events h) ≤ n)
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (events h) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^40) (wide : R^(4096*128) ≤ coins) (pos : 0 < b) :
    (family.flatMap fun M => (seqs (passes R (2^256) (2^256) coins) P).map (Prod.mk M)).countP (fun w =>
        somePass (fun h M y => shortPass (dev h) y.1 H0 commit (reveal h) (4096*128) coins (events h) C O slots
          (credit h) K F 40 767 152 ((M,y.2.1),y.2.2)) w.1 w.2) * 2^126 ≤
      P * (family.length * ((2^256)^R * ((2^256)^R * coins))^P) := by
  rcases P with _ | P
  · have := headline 0 dev H0 commit reveal (4096*128) coins events C O slots family credit whole fixed (K := K) (s := 152)
      F 767 reads room work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos
    have dp : 0 < 2^256 * 2^152 * 2^256 :=
      Nat.mul_pos (Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))) (Nat.pow_pos (by decide))
    rcases Nat.mul_eq_zero.mp (Nat.le_zero.mp (by simpa using this)) with zero | zero
    · rw [zero]; simp
    · exact absurd zero (Nat.ne_of_gt dp)
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples] at wide ⊢
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  have calls : R * 2^40 + R * R ≤ 2^63 := by
    have r : R ≤ 2^22 := by omega
    calc R * 2^40 + R * R ≤ 2^22 * 2^40 + 2^22 * 2^22 := Nat.add_le_add (Nat.mul_le_mul_right _ r) (Nat.mul_le_mul r r)
      _ ≤ 2^63 := by decide
  have h := headline (P+1) dev H0 commit reveal S coins events C O slots family credit whole fixed (K := K) (s := 152)
    F 767 reads room work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos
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
