import constructions.ForcedReads.Join
import constructions.ForcedReads.Passes

/-! One pass, counted (`pass`): any events and a staged device with its writer; the count over encoded
    memories (`Encoding`), the reads' seeds (`Seeds`) and the sample coin. COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

private theorem kinds {Load m k Z Q : Nat} : ∀ cs : List (Asked Load m k Z Q),
    cs.countP (answered fun x => (decodeOf x).isSome) = cs.countP isLoad + cs.countP isForward
  | [] => rfl
  | c :: cs => by
    have ih := kinds cs
    rcases c with (_ | _ | _) | _ | _ <;> simp only [List.countP_cons,ih] <;>
      simp [isLoad,isForward,answered,decodeOf] <;> omega

private theorem range_fin (p : Nat → Bool) (n : Nat) : (List.range n).countP p = (List.finRange n).countP fun i => p i.val := by
  rw [show List.range n = (List.finRange n).map Fin.val from List.ext_getElem (by simp) (by simp),List.countP_map]; rfl

private theorem join_counts {G A S P c X Dp : Nat} (first : G ≤ A*S + P*c) (hashed : A*Dp ≤ X*P) :
    G*Dp ≤ (c*Dp + X*S)*P :=
  calc G*Dp ≤ (A*S + P*c)*Dp := Nat.mul_le_mul_right _ first
    _ = A*Dp*S + c*Dp*P := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ X*P*S + c*Dp*P := Nat.add_le_add_right (Nat.mul_le_mul_right _ hashed) _
    _ = _ := (Nat.add_comm _ _).trans (by rw [Nat.add_mul (c*Dp) (X*S) P]; congr 1; ac_rfl)

private theorem reorder {S A V : Type} (zs : List S) (fam : List A) (vs : List V) (coins : Nat)
    (p : S → A → V → Nat → Bool) :
    (product fam (product zs (product vs (List.range coins)))).countP (fun w => p w.2.1 w.1 w.2.2.1 w.2.2.2) =
      (product zs (product (product fam vs) (List.range coins))).countP (fun x => p x.1 x.2.1.1 x.2.1.2 x.2.2) := by
  let F (M : A) (z : S) : List (S × A × V × Nat) := vs.flatMap fun v => (List.range coins).map fun c => (z,M,v,c)
  have left : product fam (product zs (product vs (List.range coins))) =
      (fam.flatMap fun M => zs.flatMap (F M)).map fun t => (t.2.1,t.1,t.2.2) := by
    simp only [F,product,List.map_flatMap,List.map_map,Function.comp_def]
  have right : product zs (product (product fam vs) (List.range coins)) =
      (zs.flatMap fun z => fam.flatMap fun M => F M z).map fun t => (t.1,(t.2.1,t.2.2.1),t.2.2.2) := by
    simp only [F,product,List.map_flatMap,List.map_map,List.flatMap_assoc,List.flatMap_map,Function.comp_def]
  rw [left,right,List.countP_map,List.countP_map,count_swap]
  rfl

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (samples coins : Nat) (events : List Event) (slots : 0 < N*n)

/-- Every read the pass's coin samples carries the right digest: H of the encoding the read is of. -/
def sampledRight (x : Oracles (N*n) Q R D × Nat) : Bool :=
  (baseDigits R samples x.2).all fun j => if h : j < R then dev.right z H0 events slots x.1 ⟨j,h⟩ else true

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
private theorem given_seeds (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool)
    (whole : Whole (fun σ => credit σ || decide (σ ∈ dev.opens)) family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit σ = true → dev.decodes events M sent σ = dev.decodes events M' sent σ)
    {K a s : Nat} (timed : dev.Timed) {Y : Nat} (opened : dev.opens.length ≤ Y)
    (F e : Nat) (work : ∀ x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    (product (product family (tables R D)) (List.range coins)).countP (fun x =>
          sampledRight dev z H0 samples events slots x && loadsFew dev z H0 events slots credit K F a e s x.1) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let pn (w : Oracles (N*n) Q R D) := pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots w)
  let T (d : Nat) := (K*d - space - (a*(R + dev.opens.length) + K*e + s)) / b
  let fit (d : Nat) : Bool := decide (space + (a*(R + dev.opens.length) + K*e + s) ≤ K*d)
  let low (w : Oracles (N*n) Q R D) : Bool :=
    fit (pn w) && decide ((dev.ends z H0 events slots w).answers.length ≤ T (pn w)) && high e (dev.right z H0 events slots w)
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      sampledRight dev z H0 samples events slots (w,coin) && loadsFew dev z H0 events slots credit K F a e s w) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : loadsFew dev z H0 events slots credit K F a e s w = true
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    replace thr : b * (deviceCalls dev z H0 events slots w).countP isLoad <
      K * pn w - space - b*F - (a*(R + dev.opens.length) + K*e + s) := of_decide_eq_true thr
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
  have first := count_split Prod.mk (fun x : Oracles (N*n) Q R D × Nat =>
    sampledRight dev z H0 samples events slots x && loadsFew dev z H0 events slots credit K F a e s x.1)
    low (List.range coins) _ (product family (tables R D)) fun a _ => rare a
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
  have hashed := digests_need_encodings family credit (fun σ => credit σ || decide (σ ∈ dev.opens))
    (dev.young events family credit) whole (fun _ h => by simp [h])
    (fun _ h => by simp only [Device.young,Bool.and_eq_true,decide_eq_true_eq] at h; simp [h.1.1])
    (fun _ h => by simp only [Device.young,Bool.and_eq_true,Bool.not_eq_true'] at h; exact h.1.2)
    (posOf events) (slotOf events slots)
    dev.held dev.tells decodeOf (dev.decodes events) dev.away dev.opens (fun M sent σ no => by simp [Device.decodes,no])
    (fun M m M' m' sent σ hy => by
      cases hc : credit σ
      · exact old_fixed dev events m m' sent hc hy
      · exact fixed M m M' m' sent σ hc)
    (fun M m sent σ B hy hB => decodes_lt dev events hB)
    (fun M _ M' _ sent σ _ => young_ready dev events M M' sent σ)
    (fun M m sent sent' σ B B' hy hB hB' => young_stable dev events timed hy hB hB')
    z H0 dev.next fit T dev.steps e (2^s) (Nat.pow_pos (by decide)) digests small
  have ys := Nat.le_trans (opens_le dev.opens (dev.young events family credit)) opened
  replace hashed := Nat.le_trans hashed (Nat.mul_le_mul_right _ (Nat.add_le_add_right
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.succ_le_succ ys))) _))
  rw [List.length_range,product_size,length_tables] at first
  exact join_counts first hashed

/-- **One pass, counted.** The pass's events (any writes, re-keys and reads) of N blocks and its
    credited (block, key) pairs (`credit`); a staged device with its writer, any functions (`headline_unbroken`
    says what a device is). A COUNT over executions (M, (z, v, coin)): M the memory, of a family whole on
    the credited pairs; z the reads' seeds, each uniform among Z; v the reads' digests, H at
    each read's seed and encoding; the sample coin, uniform below `coins`. The executions on which the
    pass is short (`shortPass`: every sampled read carries the right digest although the device loads
    few bits, or the seeds clash or are called early) are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·(Y+1)·2^-s + R·(2^a + R)/Z of all, Y at
    least #opens. The family is whole on the credited pairs and those of `opens` (`whole`). `fixed`: what
    a decode of a credited pair returns does not vary over the family (`under_rules` gives it and
    `whole` under both resealing rules; without them the count fails, `Toy.stackDecoderOn`); a pair of
    `opens` not credited may vary; whether a write is the writer's does not vary with the memory (`timed`). -/
theorem pass (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool)
    (whole : Whole (fun σ => credit σ || decide (σ ∈ dev.opens)) family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit σ = true → dev.decodes events M sent σ = dev.decodes events M' sent σ)
    {K a s : Nat} (timed : dev.Timed) {Y : Nat} (opened : dev.opens.length ≤ Y) (F e : Nat) (work : ∀ z x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    (product family (passes R Z D coins)).countP (fun w =>
        shortPass dev w.2.1 H0 samples events slots credit K F a e s ((w.1,w.2.2.1),w.2.2.2)) * (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
        (R * 2^a + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
  rw [passes,reorder (tables R Z) family (tables R D) coins fun z M v c => shortPass dev z H0 samples events slots credit K F a e s ((M,v),c)]
  let inner := product (product family (tables R D)) (List.range coins)
  let E (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool :=
    sampledRight dev x.1 H0 samples events slots x.2 && loadsFew dev x.1 H0 events slots credit K F a e s x.2.1
  let earlyCall (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool := early x.1 (dev.ends x.1 H0 events slots x.2.1)
  have one := share_rows Prod.mk (fun x => !clash x.1 && E x) inner (tables R Z) fun z _ => by
    cases hc : clash z
    · simpa [hc,E] using given_seeds dev z H0 samples coins events slots family credit whole fixed timed opened F e
        (work z) word count digests pos
    · simp [hc]
  have two := share_cols Prod.mk (fun x => clash x.1) (tables R Z) inner fun y _ => clash_rare
  have three := share_cols Prod.mk earlyCall (tables R Z) inner fun y _ => early_rare (posOf events) (slotOf events slots)
    dev.held dev.tells (dev.decs events) H0 dev.next dev.steps y.1
  have size : inner.length = family.length * D^R * coins := by
    simp only [inner]; rw [product_size,product_size,length_tables,List.length_range]
  rw [length_tables] at one two three
  rw [size] at two three
  have seeds : (product (tables R Z) inner).countP (fun x => clash x.1 || earlyCall x) * Z ≤
      (R * 2^a + R * R) * coins * (family.length * D^R * Z^R) := by
    refine Nat.le_trans (Nat.mul_le_mul_right Z (count_or _ _ _)) ?_
    rw [Nat.add_mul,Nat.add_comm (R * 2^a),Nat.mul_assoc _ coins,Nat.add_mul]
    exact Nat.add_le_add (Nat.le_trans two (Nat.le_of_eq (by ac_rfl)))
      (Nat.le_trans three (Nat.le_trans (Nat.le_of_eq (by ac_rfl))
        (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left R (Nat.le_of_succ_le count)))))
  have tot := Nat.le_trans (List.countP_mono_left (l := product (tables R Z) inner)
    (p := fun x => clash x.1 || earlyCall x || E x) (q := fun x => (clash x.1 || earlyCall x) || (!clash x.1 && E x))
    fun x _ h => by cases hc : clash x.1 <;> simp_all) (count_or _ _ _)
  have := share_or (a' := (coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) tot seeds
    (Nat.le_trans one (Nat.le_of_eq (by rw [Nat.mul_comm (Z^R),Nat.mul_assoc])))
  rwa [Nat.mul_comm Z,Nat.mul_right_comm _ coins] at this

end

end Constructions.ForcedReads
