import constructions.ForcedReads.Device

/-! The reads' seeds, counted. Each read's seed is uniform among Z values and drawn when the read is
    named. The device may call H at any seed. A call at a seed no named read has is answered by H0;
    if a read not yet named turns out to have that seed (`early`), the execution's H is not one
    function. Such executions, and those in which two reads share a seed (`clash`), are few (COUNTs
    over the seeds), and on every other execution each answer the device got is the value of the one
    function the verifier checks with (`answers_are_hashOf`, ONE execution). -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

section
variable {n q N r D R Z : Nat} {Call : Type}

/-- The device called H at read i's seed before read i was named. -/
def earlyAt (z : Fin R → Fin Z) (F : Had r R Z q D) (i : Fin R) : Bool :=
  F.words.any fun w => w.1.isNone && z i == w.2.1

/-- The device called H at some read's seed before that read was named. -/
def early (z : Fin R → Fin Z) (F : Had r R Z q D) : Bool := (List.finRange R).any (earlyAt z F)

/-- Two reads share a seed. -/
def clash (z : Fin R → Fin Z) : Bool :=
  (List.finRange R).any fun i => (List.finRange R).any fun j => decide (i ≠ j) && z i == z j

theorem distinct_of_no_clash {z : Fin R → Fin Z} (no : clash z = false) : Function.Injective z := fun i j eq => by
  refine Classical.byContradiction fun ne => ?_
  have : clash z = true := List.any_eq_true.mpr ⟨i,List.mem_finRange i,
    List.any_eq_true.mpr ⟨j,List.mem_finRange j,by simp [ne,eq]⟩⟩
  rw [no] at this; cases this

/-- **Seeds that clash are few**: at most a share R²/Z of the sequences of seeds. A COUNT. -/
theorem clash_rare : (tables R Z).countP (clash (R := R)) * Z ≤ R * R * (tables R Z).length := by
  rcases Nat.eq_zero_or_pos Z with rfl | pos
  · simp
  have each : ∀ i j : Fin R, (tables R Z).countP (fun z => decide (i ≠ j) && z i == z j) ≤ (tables R Z).length / Z :=
    fun i j => (Nat.le_div_iff_mul_le pos).mpr (fiber _ j fun u v pu pv off => by
      simp only [Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at pu pv
      funext k
      by_cases kj : k = j
      · rw [kj,← pu.2,← pv.2]; exact off i pu.1
      · exact off k kj)
  have rows : ∀ i : Fin R, (tables R Z).countP (fun z => (List.finRange R).any fun j => decide (i ≠ j) && z i == z j) ≤
      R * ((tables R Z).length / Z) := fun i => by
    have := count_any (fun j z => decide (i ≠ j) && z i == z j) (tables R Z) _ (each i) (List.finRange R)
    rwa [List.length_finRange] at this
  have all := count_any (fun i z => (List.finRange R).any fun j => decide (i ≠ j) && z i == z j) (tables R Z) _ rows
    (List.finRange R)
  rw [List.length_finRange] at all
  calc (tables R Z).countP clash * Z ≤ R * (R * ((tables R Z).length / Z)) * Z := Nat.mul_le_mul_right Z all
    _ = R * R * ((tables R Z).length / Z * Z) := by ac_rfl
    _ ≤ _ := Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)

theorem seen_congr (pos : Fin R → Nat) (u w : Fin R → Fin Z) (i : Fin R) (off : ∀ j, j ≠ i → u j = w j) {ℓ : Nat}
    (not : ¬ pos i < ℓ) : seen pos u ℓ = seen pos w ℓ :=
  List.map_congr_left fun j m => off j fun eq => not (eq ▸ of_decide_eq_true (List.mem_filter.mp m).2)

theorem resolve_congr (pos : Fin R → Nat) (u w : Fin R → Fin Z) (i : Fin R) (off : ∀ j, j ≠ i → u j = w j)
    {sent : List Nat} (not : ¬ pos i < sent.length) (s : Fin Z) : resolve pos u sent s = resolve pos w sent s := by
  unfold resolve
  congr 1
  funext j
  by_cases ji : j = i
  · subst ji; simp [not]
  · rw [off j ji]

private theorem step_congr (ask ask' : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H H' : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) (g : Had r R Z q D)
    (a : ask g = ask' g) (h : H g.sent = H' g.sent) : step ask tells H Dec g = step ask' tells H' Dec g := by
  unfold step; rw [a,h]

/-- Until read i is named the device takes the same steps whatever read i's seed is; afterwards no
    call at that seed is at a seed of no named read. So a call counted as early for read i under the
    seeds w is one the device makes under the seeds u, which differ from w at i alone. -/
private theorem early_same (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (x : Oracles n q R D)
    (H0 : Fin Z × Fin q → Fin D) (ask : Had r R Z q D → List (Fin Z) → Step Call Z q) (tells : Call → Fin r) (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat))
    (u w : Fin R → Fin Z) (i : Fin R) (off : ∀ j, j ≠ i → u j = w j) (c : Fin q) : ∀ (t : Nat) (gu gw : Had r R Z q D),
    (gu = gw ∨ pos i < gw.sent.length) →
    (none,w i,c) ∈ (play (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec t gw).words →
    (none,w i,c) ∈ gw.words ∨
      (none,w i,c) ∈ (play (fun g => ask g (seen pos u g.sent.length)) tells (hashAt pos slot x u H0) Dec t gu).words := by
  intro t
  induction t with
  | zero => exact fun _ _ _ m => .inl m
  | succ t ih =>
    intro gu gw rel m
    rw [play] at m ⊢
    by_cases named : pos i < gw.sent.length
    · have keeps : pos i < (step (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec gw).sent.length := by
        obtain ⟨_,_,s,_,eq,_⟩ := grows (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec 1 gw
        rw [show step (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec gw =
          play (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec 1 gw from rfl,eq]
        simp; omega
      rcases ih _ _ (.inr keeps) m with m | m
      · refine .inl ?_
        unfold step at m
        split at m
        · split at m <;> exact m
        · next c' _ =>
          simp only [Had.words,List.map_append,List.mem_append,List.map_cons,List.map_nil,List.mem_singleton] at m
          rcases m with m | m
          · exact m
          · exfalso
            unfold hashAt at m
            cases hr : resolve pos w gw.sent c'.1 with
            | some i' => simp [hr] at m
            | none =>
              simp only [hr,Prod.mk.injEq,true_and] at m
              have nf := List.find?_eq_none.mp hr i (List.mem_finRange i)
              simp [named,← m] at nf
        · exact m
      · exact .inr m
    · have same : gu = gw := rel.resolve_right named
      subst same
      have step_ : step (fun g => ask g (seen pos u g.sent.length)) tells (hashAt pos slot x u H0) Dec gu =
          step (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec gu := by
        refine step_congr _ _ tells _ _ Dec gu (by simp only [seen_congr pos u w i off named]) ?_
        funext c'
        simp only [hashAt,resolve_congr pos u w i off named]
      rw [step_]
      rcases ih _ _ (.inl rfl) m with m | m
      · obtain ⟨_,h,_,_,eq,_⟩ := grows (fun g => ask g (seen pos u g.sent.length)) tells (hashAt pos slot x u H0) Dec t
          (step (fun g => ask g (seen pos w g.sent.length)) tells (hashAt pos slot x w H0) Dec gu)
        exact .inr (by rw [eq]; simp only [Had.words,List.map_append,List.mem_append]; exact .inl m)
      · exact .inr m

/-- **Early calls are few.** The memory and the digests fixed, the sequences of seeds under which a
    device of t steps calls H at some read's seed before that read is named are at most a share R·t/Z:
    until a read is named the device's steps do not vary with the read's seed, so the seed must be one
    of the at most t seeds it calls. A COUNT over the reads' seeds; no assumption. -/
theorem early_rare (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (dec : (Fin n → Fin q) → List Nat → Call → Option ((Nat × Fin q) × Nat))
    (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D) :
    (tables R Z).countP (fun z => early z (endState pos slot held tells dec z H0 ask t x)) * Z ≤
      R * t * (tables R Z).length := by
  refine fiber_any (fun i z => earlyAt z (endState pos slot held tells dec z H0 ask t x) i) t fun i u => ?_
  · refine ⟨((endState pos slot held tells dec u H0 ask t x).words.filter fun w => w.1.isNone).map (·.2.1),?_,fun w pw off => ?_⟩
    · obtain ⟨_,h,_,_,eq,len,_⟩ := grows (fun g => ask (held x.1) g (seen pos u g.sent.length)) (tells x.1)
        (hashAt pos slot x u H0) (dec x.1) t {}
      rw [List.length_map]
      refine Nat.le_trans (List.length_filter_le _ _) ?_
      unfold endState Had.words
      rw [eq]; simpa using len
    · obtain ⟨rec,mem,ok⟩ := List.any_eq_true.mp pw
      obtain ⟨o,s,c⟩ := rec
      simp only [Bool.and_eq_true,Option.isNone_iff_eq_none,beq_iff_eq] at ok
      obtain ⟨rfl,rfl⟩ := ok
      rcases early_same pos slot x H0 (ask (held x.1)) (tells x.1) (dec x.1) u w i off c t {} {} (.inl rfl) mem with m | m
      · simp [Had.words] at m
      · exact List.mem_map.mpr ⟨_,List.mem_filter.mpr ⟨m,rfl⟩,rfl⟩

/-- Every word hashed was hashed when some of the final words were out. -/
theorem hashed_from (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) : ∀ (t : Nat) (g : Had r R Z q D),
    ∀ e ∈ (play ask tells H Dec t g).hashed, e ∈ g.hashed ∨
      ∃ pre c rest, (play ask tells H Dec t g).sent = pre ++ rest ∧ e = H pre c := by
  intro t
  induction t with
  | zero => exact fun _ _ m => .inl m
  | succ t ih =>
    intro g e m
    rw [play] at m ⊢
    rcases ih _ e m with m | m
    · unfold step at m
      split at m
      · split at m <;> exact .inl m
      · next c hk =>
        rcases List.mem_append.mp m with m | m
        · exact .inl m
        · obtain ⟨_,_,s,_,eq,_⟩ := grows ask tells H Dec t (step ask tells H Dec g)
          refine .inr ⟨g.sent,c,s,?_,List.mem_singleton.mp m⟩
          rw [eq]; simp [step,hk]
      · exact .inl m
    · exact .inr m

end

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (events : List Event) (slots : 0 < N*n)

/-- Where the reads' seeds are distinct, the read found at read i's seed is i. -/
theorem find_seed {z : Fin R → Fin Z} {s : Fin Z} {i : Fin R} (only : ∀ i', z i' = s → i' = i) (eq : z i = s) :
    (List.finRange R).find? (fun i' => z i' == s) = some i := by
  cases f : (List.finRange R).find? (fun i' => z i' == s) with
  | none => exact absurd (by simp [eq]) (List.find?_eq_none.mp f i (List.mem_finRange i))
  | some i' => rw [only i' (by simpa using List.find?_some f)]

/-- `answers_are_hashOf` of one call, for what a device F has that sent the words `dev` sends: a call it made when
    `pre` of its words were out is answered by `hashOf`. -/
theorem hashAt_is_hashOf (distinct : Function.Injective z) (x : Oracles (N*n) Q R D) {F : Had (2^b) R Z Q D}
    (same : (dev.ends z H0 events slots x).sent = F.sent) (none : early z F = false) {pre rest : List Nat} {c : Fin Z × Fin Q}
    (sent : F.sent = pre ++ rest) (m : hashAt (posOf events) (slotOf events slots) x z H0 pre c ∈ F.hashed) :
    (hashAt (posOf events) (slotOf events slots) x z H0 pre c).2 = hashOf dev z H0 events slots x c := by
  unfold hashAt hashOf
  cases hr : resolve (posOf events) z pre c.1 with
  | none =>
    cases hf : (List.finRange R).find? (fun i => z i == c.1) with
    | none => rfl
    | some i =>
      exfalso
      have : early z F = true := List.any_eq_true.mpr ⟨i,List.mem_finRange i,
        List.any_eq_true.mpr ⟨(Option.none,c),List.mem_map.mpr ⟨_,m,by simp [hashAt,hr]⟩,
          by simpa using List.find?_some hf⟩⟩
      rw [none] at this; cases this
  | some i =>
    obtain ⟨named,eq⟩ := resolve_some hr
    have slot : (dev.ends z H0 events slots x).slot (posOf events) (slotOf events slots) i =
        slotOf events slots i (pre.getD (posOf events i) 0) := by
      unfold Had.slot
      rw [same,sent,List.getD_eq_getElem?_getD,List.getD_eq_getElem?_getD,List.getElem?_append_left named]
    simp only [find_seed (fun i' e => distinct (e.trans eq.symm)) eq,slot]

/-- **H answered as one function.** On an execution whose seeds are distinct and on which the device
    made no early call, every answer it got from H is the value of `hashOf`, the function the verifier
    checks with. ONE execution; no assumption. -/
theorem answers_are_hashOf (distinct : Function.Injective z) (x : Oracles (N*n) Q R D)
    (none : early z (dev.ends z H0 events slots x) = false) :
    ∀ e ∈ (dev.ends z H0 events slots x).hashed, e.2 = hashOf dev z H0 events slots x e.1.2 := by
  intro e m
  rcases hashed_from _ _ _ _ dev.steps {} e m with m | ⟨pre,c,rest,sent,rfl⟩
  · simp at m
  rw [hashAt_is_hashOf dev z H0 events slots distinct x rfl none sent m]
  congr 1
  unfold hashAt; split <;> rfl

end

end Constructions.ForcedReads
