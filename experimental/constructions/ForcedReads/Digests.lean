import constructions.ForcedReads.Encoding

/-! The count of the encoding argument: right digests need the encodings, with decodes of slots whose
    data varies over the family counted by the words they return. A COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

variable {n q N r D R Z : Nat} {Call : Type}

/-- What a decode of slot σ returns along the words `sent`: the first value returned at a prefix. -/
def dval (data : List Nat → Fin n → Option Nat) (sent : List Nat) (σ : Fin n) : Option Nat :=
  (List.range (sent.length+1)).findSome? fun ℓ => data (sent.take ℓ) σ

theorem dval_eq {data : List Nat → Fin n → Option Nat} {sent S : List Nat} {σ : Fin n} {B : Nat}
    (stable : ∀ s s' B B', data s σ = some B → data s' σ = some B' → B = B') (pre : sent <+: S)
    (h : data sent σ = some B) : dval data S σ = some B := by
  have tk : S.take sent.length = sent := (List.prefix_iff_eq_take.mp pre).symm
  have len : sent.length < S.length + 1 := Nat.lt_succ_of_le pre.length_le
  cases f : dval data S σ with
  | none =>
    have := List.findSome?_eq_none_iff.mp f sent.length (List.mem_range.mpr len)
    rw [tk,h] at this; cases this
  | some B0 =>
    obtain ⟨ℓ,_,hℓ⟩ := List.exists_of_findSome?_eq_some f
    rw [stable _ _ _ _ hℓ h]

/-- Two memories that call slot σ's word at one place on one run agree there. -/
theorem dhit_word {M M' : Fin n → Fin q} {F : Had r R Z q D} {σ : Fin n} {k : Nat}
    (h : dhit M F σ = some k) (h' : dhit M' F σ = some k) : M σ = M' σ := by
  unfold dhit dplace at h h'
  by_cases m : (σ.val,M σ) ∈ F.decoded.map Prod.fst
  rotate_left
  · simp [m] at h
  by_cases m' : (σ.val,M' σ) ∈ F.decoded.map Prod.fst
  rotate_left
  · simp [m'] at h'
  simp only [m,m',↓reduceIte] at h h'
  · have e : (F.decoded.map Prod.fst).idxOf (σ.val,M σ) = (F.decoded.map Prod.fst).idxOf (σ.val,M' σ) :=
      (Option.some.inj h).trans (Option.some.inj h').symm
    have l1 := List.idxOf_lt_length_of_mem m
    have l2 := List.idxOf_lt_length_of_mem m'
    have g1 := List.getElem_idxOf l1
    have g2 := List.getElem_idxOf l2
    simp only [e] at g1
    have := g1.symm.trans g2
    simpa using this

theorem count_or_disj {A : Type} (p q : A → Bool) (dis : ∀ a, p a = true → q a = false) :
    ∀ l : List A, l.countP (fun a => p a || q a) = l.countP p + l.countP q
  | [] => rfl
  | a :: l => by
    have := count_or_disj p q dis l
    simp only [List.countP_cons,this]
    cases hp : p a
    · cases q a <;> simp <;> omega
    · simp [dis a hp]; omega

theorem known_some {pos : Fin R → Nat} {slot : Fin R → Nat → Fin n} {credit : Fin n → Bool} {F : Had r R Z q D}
    {hit : Fin R → Nat} {s : Fin n} (h : (known pos slot credit F hit s).isSome = true) : credit s = true := by
  unfold known at h
  split at h
  · assumption
  · cases h

/-- **Right digests need the encodings.** A COUNT over the memories of a family whole on the slots
    `live` and the D^R sequences of digests. The device holds one of N values and takes t steps, each
    chosen from what it has: a call the memory answers, a decode call, H, or a word out. Let d be the
    number of distinct credited slots its reads name on an execution. The executions on which d is one
    that `fit` takes, the device gets at most `T d` answers from the memory, and all but e reads are
    sent the right digest are at most a share (R+1)·(Y+1)/c + R/D, Y the slots of `opn` that are
    `young`, when for each d that `fit` takes N·r^(T d)·(t+1)^(R + #opn)·c ≤ q^(d−e). The first term
    counts a device that knows the encodings, for each d and each number y of young slots whose word it
    calls: its code (held value, answers, log2 (t+1) bits a read for the place of its encoding among the
    words hashed, as many for each slot it can decode, for the place of the slot's word among the decode
    calls, and log2 q bits for each young slot called, what it returns) fixes its steps, and with them
    the words of all but e of the d slots and the y words called. The second: a right digest of an
    encoding never hashed at its read's seed, one digest in D for each read. Idealized: the codec's
    permutation (`Whole`; a decode call answered by D0 away from the slot's word) and H a random
    function at each read's seed. On the data: what a decode returns does not vary over the family but
    at a young slot (`fixed`), which is live and not credited; there it is a word (`bounded`), whether
    it returns does not vary (`ready`), and what it returns does not vary with the words out (`stable`);
    no slot but those of `opn` is decoded (`closed`). Nothing about the device but its numbers of
    steps and answers. Any seeds z. -/
theorem digests_need_encodings (family : List (Fin n → Fin q)) (credit live young : Fin n → Bool)
    (whole : Whole live family) (cl : ∀ s, credit s = true → live s = true) (yl : ∀ s, young s = true → live s = true)
    (yc : ∀ s, young s = true → credit s = false)
    (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n)
    (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (kind : Call → Option (Fin n × Fin q)) (data : (Fin n → Fin q) → List Nat → Fin n → Option Nat)
    (D0 : Fin n × Fin q → Nat) (opn : List (Fin n)) (closed : ∀ M sent σ, σ ∉ opn → data M sent σ = none)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, young σ = false → data M sent σ = data M' sent σ)
    (bounded : ∀ M ∈ family, ∀ sent σ B, young σ = true → data M sent σ = some B → B < q)
    (ready : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, young σ = true → (data M sent σ).isSome = (data M' sent σ).isSome)
    (stable : ∀ M ∈ family, ∀ sent sent' σ B B', young σ = true → data M sent σ = some B → data M sent' σ = some B' → B = B')
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (fit : Nat → Bool) (T : Nat → Nat) (t e c : Nat) (rpos : 0 < r)
    (digests : 0 < D) (budget : ∀ d, fit d = true → N * (r^(T d) * ((t+1)^R * (t+1)^opn.length)) * c ≤ q^(d-e)) :
    (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP (fun x =>
        fit (pairsNamed pos slot credit (endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x)) &&
        decide ((endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x).answers.length ≤
          T (pairsNamed pos slot credit (endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x))) &&
        high e (digestRight pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x)) * (D * c) ≤
      ((R+1) * ((List.finRange n).countP (fun σ => decide (σ ∈ opn) && young σ) + 1) * D + R * c) *
        (family.length * D^R) := by
  rcases Nat.eq_zero_or_pos c with rfl | cpos
  · simp
  generalize hY : (List.finRange n).countP (fun σ => decide (σ ∈ opn) && young σ) = Y
  let dec (M : Fin n → Fin q) := decAt kind (data M) D0 M
  let F (x : Oracles n q R D) := endState pos slot held tells dec z H0 ask t x
  let pn (x : Oracles n q R D) := pairsNamed pos slot credit (F x)
  let yh (x : Oracles n q R D) : Nat :=
    (List.finRange n).countP fun σ => decide (σ ∈ opn) && young σ && (dhit x.1 (F x) σ).isSome
  let bad (i : Fin R) (x : Oracles n q R D) : Bool :=
    !hashedAt pos slot z x.1 (F x) i && digestRight pos slot held tells dec z H0 ask t x i
  let enc (x : Oracles n q R D) : Bool :=
    fit (pn x) && decide ((F x).answers.length ≤ T (pn x)) && high e (hashedAt pos slot z x.1 (F x))
  have guesses : ∀ i : Fin R, (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP (bad i) ≤
      family.length * (D^R / D) := fun i => count_rows _ _ _ _ _ fun M _ => by
    refine (Nat.le_div_iff_mul_le digests).mpr ?_
    rw [← length_tables]
    refine fiber _ i fun u v pu pv off => ?_
    simp only [bad,Bool.and_eq_true,Bool.not_eq_true'] at pu pv
    exact guessed pos slot held tells dec z H0 ask t M i u v pu.1 pu.2 pv.2 off
  have lens : ∀ x, ((F x).hashed.map Prod.fst).length ≤ t ∧ ((F x).decoded.map Prod.fst).length ≤ t := fun x => by
    obtain ⟨a,h,s,d,eq,len,dl⟩ := grows (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1)
      (hashAt pos slot x z H0) (dec x.1) t {}
    show ((endState pos slot held tells dec z H0 ask t x).hashed.map Prod.fst).length ≤ t ∧
      ((endState pos slot held tells dec z H0 ask t x).decoded.map Prod.fst).length ≤ t
    unfold endState; rw [eq]; simpa using ⟨len,dl⟩
  have short : ∀ x i, place pos slot z x.1 (F x) i ≤ t := fun x i => Nat.le_trans List.idxOf_le_length (lens x).1
  have dshort : ∀ x σ k, dhit x.1 (F x) σ = some k → k < t := fun x σ k h =>
    Nat.lt_of_lt_of_le (dhit_lt h) (by have := (lens x).2; simpa using this)
  have encodings : (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP enc * c ≤
      (R+1) * (Y+1) * family.length * D^R := by
    have each : ∀ (v : Fin R → Fin D) (d y : Nat),
        family.countP (fun M => decide (pn (M,v) = d) && decide (yh (M,v) = y) && enc (M,v)) ≤ family.length / c :=
      fun v d y => by
      cases fd : fit d
      · rw [List.countP_eq_zero.mpr fun M _ h => by
          simp only [enc,Bool.and_eq_true,decide_eq_true_eq] at h
          obtain ⟨⟨hd,_⟩,⟨hf,_⟩,_⟩ := h
          rw [hd,fd] at hf; cases hf]
        exact Nat.zero_le _
      by_cases some : ∃ M1, (decide (pn (M1,v) = d) && decide (yh (M1,v) = y) && enc (M1,v)) = true
      rotate_left
      · rw [List.countP_eq_zero.mpr fun M _ h => some ⟨M,h⟩]; exact Nat.zero_le _
      obtain ⟨M1,_⟩ := some
      have qpos : 0 < q^(d-e) := Nat.lt_of_lt_of_le (Nat.mul_pos (Nat.mul_pos (held M1).pos
        (Nat.mul_pos (Nat.pow_pos rpos) (Nat.mul_pos (Nat.pow_pos (Nat.succ_pos t)) (Nat.pow_pos (Nat.succ_pos t))))) cpos)
        (budget d fd)
      let ys (M : Fin n → Fin q) : List (Fin n) :=
        (List.finRange n).filter fun σ => decide (σ ∈ opn) && young σ && (dhit M (F (M,v)) σ).isSome
      let yv (M : Fin n → Fin q) (σ : Fin n) : Fin q :=
        ⟨(dval (data M) (F (M,v)).sent σ).getD 0 % q,Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) (M σ).isLt)⟩
      let code (M : Fin n → Fin q) : Fin N × List (Fin r) × List (Fin (t+1)) × List (Fin (t+1)) × List (Fin q) :=
        (held M,((F (M,v)).answers ++ List.replicate (T d - (F (M,v)).answers.length) (⟨0,rpos⟩ : Fin r)).take (T d),
          List.ofFn (fun i => (⟨min (place pos slot z M (F (M,v)) i) t,by omega⟩ : Fin (t+1))),
          opn.map (fun σ => dcode t (dhit M (F (M,v)) σ)),(ys M).map (yv M))
      let advs : List (Fin N × List (Fin r) × List (Fin (t+1)) × List (Fin (t+1)) × List (Fin q)) :=
        (List.finRange N).flatMap fun k => ((seqs (List.finRange r) (T d)).flatMap fun p => ((seqs (List.finRange (t+1)) R).flatMap fun l =>
          ((seqs (List.finRange (t+1)) opn.length).flatMap fun dl => (seqs (List.finRange q) y).map (Prod.mk dl)).map (Prod.mk l)).map
            (Prod.mk p)).map (Prod.mk k)
      have len : advs.length = N * (r^(T d) * ((t+1)^R * ((t+1)^opn.length * q^y))) := by
        rw [length_product,length_product,length_product,length_product,length_lists,length_lists,length_lists,
          length_lists,List.length_finRange]
      have one : ∀ a, family.countP (fun M => (decide (pn (M,v) = d) && decide (yh (M,v) = y) && enc (M,v)) &&
          code M == a) ≤ family.length / q^(d-e+y) := fun a => by
        by_cases ex : ∃ M0, M0 ∈ family ∧
          ((decide (pn (M0,v) = d) && decide (yh (M0,v) = y) && enc (M0,v)) && code M0 == a) = true
        rotate_left
        · rw [List.countP_eq_zero.mpr fun M mem h => ex ⟨M,mem,h⟩]; exact Nat.zero_le _
        obtain ⟨M0,mem0,ok0⟩ := ex
        simp only [enc,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok0
        rcases Nat.eq_zero_or_pos (d-e+y) with z | p
        · rw [z,Nat.pow_zero,Nat.div_one]; exact List.countP_le_length
        have qp : 0 < q := Nat.pos_of_ne_zero fun q0 => by
          have none : ∀ σ : Fin n, False := fun σ => absurd (M0 σ).isLt (by omega)
          have y0 : yh (M0,v) = 0 := List.countP_eq_zero.mpr fun σ _ _ => none σ
          have d0 : pn (M0,v) = 0 := List.countP_eq_zero.mpr fun σ _ _ => none σ
          have := ok0.1.1.1; have := ok0.1.1.2
          omega
        let F0 := F (M0,v)
        let known' : Fin n → Option (Fin q) := fun s =>
          if credit s then known pos slot credit F0 (place pos slot z M0 F0) s
          else if (decide (s ∈ opn) && young s && (dhit M0 F0 s).isSome) then some (M0 s) else none
        have names : d - e + y ≤ defined known' := by
          have base := known_defined pos slot z credit M0 F0 e ok0.1.2.2
          have split : defined known' = defined (known pos slot credit F0 (place pos slot z M0 F0)) + yh (M0,v) := by
            unfold defined
            rw [← count_or_disj _ _ fun s h => ?_]
            · refine List.countP_congr fun s _ => ?_
              by_cases hc : credit s = true
              · have : young s = false := Bool.eq_false_iff.mpr fun h => by rw [yc s h] at hc; cases hc
                simp [known',hc,this]
              · have : known pos slot credit F0 (place pos slot z M0 F0) s = none := by simp [known,hc]
                cases hh : (decide (s ∈ opn) && young s && (dhit M0 F0 s).isSome) <;>
                  simp only [known',hc,this,hh,Bool.false_eq_true,↓reduceIte] <;> rfl
            · have : young s = false := Bool.eq_false_iff.mpr fun hy => by
                have := known_some h; rw [yc s hy] at this; cases this
              simp [this]
          have hd : pairsNamed pos slot credit F0 = d := ok0.1.1.1
          have hy : yh (M0,v) = y := ok0.1.1.2
          omega
        refine (Nat.le_div_iff_mul_le (Nat.pow_pos qp)).mpr (Nat.le_trans (Nat.mul_le_mul
          (List.countP_mono_left (q := agrees known') fun M memM ok => ?_) (Nat.pow_le_pow_right qp names))
          (whole _ fun s off => ?_))
        rotate_left
        · have hc : credit s = false := Bool.eq_false_iff.mpr fun h => by rw [cl s h] at off; cases off
          have hy : young s = false := Bool.eq_false_iff.mpr fun h => by rw [yl s h] at off; cases off
          simp [known',hc,hy]
        simp only [enc,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok
        have codes : code M = code M0 := ok.2.trans ok0.2.symm
        have h1 : held M = held M0 := congrArg Prod.fst codes
        have h2 := congrArg (fun c => c.2.1) codes
        have h3 : ∀ i, place pos slot z M (F (M,v)) i = place pos slot z M0 (F (M0,v)) i := fun i => by
          have := congrArg (fun c => (c.2.2.1[i.val]?).map Fin.val) codes
          have a := short (M,v) i
          have b := short (M0,v) i
          simp only [code,List.getElem?_ofFn,i.is_lt,↓reduceDIte,Option.map_some,Option.some.injEq,Fin.eta] at this
          dsimp only at a b
          omega
        have h4 : ∀ σ ∈ opn, dhit M (F (M,v)) σ = dhit M0 (F (M0,v)) σ := fun σ mem =>
          dcode_inj (dshort (M,v) σ) (dshort (M0,v) σ) (List.map_inj_left.mp (congrArg (fun c => c.2.2.2.1) codes) σ mem)
        have yseq : ys M = ys M0 := List.filter_congr fun σ _ => by
          by_cases mem : σ ∈ opn
          · simp only [mem,decide_true,Bool.true_and,h4 σ mem]
          · simp [mem]
        have yveq : ∀ σ ∈ ys M, yv M σ = yv M0 σ := fun σ m => by
          have := congrArg (fun c => c.2.2.2.2) codes
          simp only [code] at this
          rw [← yseq] at this
          exact List.map_inj_left.mp this σ m
        have lenM : (F (M,v)).answers.length ≤ T d := by have := ok.1.2.1.2; rwa [ok.1.1.1] at this
        have lenM0 : (F (M0,v)).answers.length ≤ T d := by have := ok0.1.2.1.2; rwa [ok0.1.1.1] at this
        have run : F (M,v) = F (M0,v) := by
          show play (fun g => ask (held M) g (seen pos z g.sent.length)) (tells M) (hashAt pos slot (M,v) z H0)
              (decAt kind (data M) D0 M) t {} =
            play (fun g => ask (held M0) g (seen pos z g.sent.length)) (tells M0) (hashAt pos slot (M0,v) z H0)
              (decAt kind (data M0) D0 M0) t {}
          rw [← h1]
          refine same_run pos slot (fun g => ask (held M) g (seen pos z g.sent.length)) (tells M) (tells M0) kind (data M)
            (data M0) D0 M M0 v z H0 (code M0).2.1 opn (closed M) (fun sent σ => ?_) t {} ?_ ?_ ?_ ?_
            fun σ mem hit sent _ p2 p3 B B' hB hB' => ?_
          · cases hy : young σ
            · rw [fixed M memM M0 mem0 sent σ hy]
            · exact ready M memM M0 mem0 sent σ hy
          · rw [← show (code M).2.1 = (code M0).2.1 from h2]
            exact pad_prefix (⟨0,rpos⟩ : Fin r) lenM
          · rw [h1]
            exact pad_prefix (⟨0,rpos⟩ : Fin r) lenM0
          · intro i
            have := h3 i
            simp only [F,endState,dec] at this
            rw [h1] at this
            rw [h1]
            exact this
          · intro σ mem
            have := h4 σ mem
            simp only [F,endState,dec] at this
            rw [h1] at this
            rw [h1]
            exact this
          · cases hy : young σ
            · rw [fixed M memM M0 mem0 sent σ hy,hB'] at hB; exact (Option.some.inj hB).symm
            · have inM : σ ∈ ys M := List.mem_filter.mpr ⟨List.mem_finRange _,by
                simp only [mem,hy,decide_true,Bool.true_and]
                simp only [dhit,dec,F,endState]
                simp [hit]⟩
              have e := congrArg Fin.val (yveq σ inM)
              have v1 : dval (data M) (F (M,v)).sent σ = some B :=
                dval_eq (fun s s' b b' => stable M memM s s' σ b b' hy) p2 hB
              rw [h1] at p3
              have v2 : dval (data M0) (F (M0,v)).sent σ = some B' :=
                dval_eq (fun s s' b b' => stable M0 mem0 s s' σ b b' hy) p3 hB'
              simp only [yv,v1,v2,Option.getD_some] at e
              rwa [Nat.mod_eq_of_lt (bounded M memM sent σ B hy hB),
                Nat.mod_eq_of_lt (bounded M0 mem0 sent σ B' hy hB')] at e
        simp only [agrees,List.all_eq_true]
        intro s _
        by_cases hc : credit s = true
        · have := List.all_eq_true.mp (known_agrees pos slot z credit M (F (M,v))) s (List.mem_finRange s)
          rw [show place pos slot z M (F (M,v)) = place pos slot z M0 (F (M0,v)) from funext h3,run] at this
          simp only [known',hc,↓reduceIte]
          exact this
        · cases hh : (decide (s ∈ opn) && young s && (dhit M0 F0 s).isSome)
          · simp only [known',hc,hh,Bool.false_eq_true,↓reduceIte]
          · simp only [Bool.and_eq_true,decide_eq_true_eq] at hh
            obtain ⟨⟨mem,yy⟩,isS⟩ := hh
            obtain ⟨k,hk⟩ := Option.isSome_iff_exists.mp isS
            have hkM : dhit M F0 s = some k := by rw [← hk,← h4 s mem,run]
            have := dhit_word hk hkM
            simp [known',hc,mem,yy,isS,this]
      have all := count_any (fun a M => (decide (pn (M,v) = d) && decide (yh (M,v) = y) && enc (M,v)) && code M == a)
        family _ one advs
      rw [len] at all
      refine Nat.le_trans (List.countP_mono_left fun M _ ok => ?_) (Nat.le_trans all ?_)
      · have yy : yh (M,v) = y := by simp only [Bool.and_eq_true,decide_eq_true_eq] at ok; exact ok.1.2
        refine List.any_eq_true.mpr ⟨code M,?_,by simp [ok]⟩
        exact List.mem_flatMap.mpr ⟨_,List.mem_finRange _,List.mem_map_of_mem (List.mem_flatMap.mpr
          ⟨_,mem_lists _ (by simp; omega),List.mem_map_of_mem (List.mem_flatMap.mpr
            ⟨_,mem_lists _ (by simp),List.mem_map_of_mem (List.mem_flatMap.mpr
              ⟨_,mem_lists _ (by simp),List.mem_map_of_mem (mem_lists _ (by
                rw [List.length_map,← yy]; simp only [ys,yh,List.countP_eq_length_filter]))⟩)⟩)⟩)⟩
      · refine (Nat.le_div_iff_mul_le cpos).mpr ?_
        calc N * (r^(T d) * ((t+1)^R * ((t+1)^opn.length * q^y))) * (family.length / q^(d-e+y)) * c
            = N * (r^(T d) * ((t+1)^R * (t+1)^opn.length)) * c * q^y * (family.length / q^(d-e+y)) := by ac_rfl
          _ ≤ q^(d-e) * q^y * (family.length / q^(d-e+y)) :=
            Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (budget d fd))
          _ = q^(d-e+y) * (family.length / q^(d-e+y)) := by rw [Nat.pow_add]
          _ ≤ family.length := Nat.mul_div_le ..
    have every : ∀ v : Fin R → Fin D, family.countP (fun M => enc (M,v)) ≤ (R+1) * (Y+1) * (family.length / c) :=
      fun v => by
      have all := count_any (fun dy M => decide (pn (M,v) = dy.1) && decide (yh (M,v) = dy.2) && enc (M,v)) family _
        (fun dy => each v dy.1 dy.2) ((List.range (R+1)).flatMap fun d => (List.range (Y+1)).map (Prod.mk d))
      rw [length_product,List.length_range,List.length_range] at all
      refine Nat.le_trans (List.countP_mono_left fun M _ ok => ?_) all
      have yle : yh (M,v) ≤ Y := hY ▸ List.countP_mono_left fun σ _ h => by
        simp only [Bool.and_eq_true] at h ⊢; exact h.1
      exact List.any_eq_true.mpr ⟨(pn (M,v),yh (M,v)),List.mem_flatMap.mpr ⟨_,
        List.mem_range.mpr (Nat.lt_succ_of_le (pairsNamed_le ..)),List.mem_map_of_mem
          (List.mem_range.mpr (Nat.lt_succ_of_le yle))⟩,by simp [ok]⟩
    have cols := count_cols (fun (M : Fin n → Fin q) (v : Fin R → Fin D) => (M,v)) enc family _ (tables R D)
      fun v _ => every v
    rw [length_tables] at cols
    calc _ ≤ D^R * ((R+1) * (Y+1) * (family.length / c)) * c := Nat.mul_le_mul_right _ cols
      _ = (R+1) * (Y+1) * (family.length / c * c) * D^R := by ac_rfl
      _ ≤ _ := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _))
  have cover : ∀ x, (fit (pn x) && decide ((F x).answers.length ≤ T (pn x)) &&
      high e (digestRight pos slot held tells dec z H0 ask t x)) = true →
      (((List.finRange R).any fun i => bad i x) || enc x) = true := by
    intro x ok
    simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    cases any : (List.finRange R).any fun i => bad i x with
    | true => rfl
    | false =>
      simp only [enc,Bool.false_or,Bool.and_eq_true,decide_eq_true_eq]
      refine ⟨ok.1,high_mono (fun i yes => ?_) ok.2⟩
      have := (List.any_eq_false.mp any) i (List.mem_finRange i)
      simpa [bad,yes] using this
  have guessesAll := count_any bad _ _ guesses (List.finRange R)
  have total := Nat.le_trans (List.countP_mono_left fun x _ => cover x)
    (count_or (fun x => (List.finRange R).any fun i => bad i x) enc
      (family.flatMap fun M => (tables R D).map (Prod.mk M)))
  rw [List.length_finRange] at guessesAll
  exact two_parts total guessesAll encodings

end Constructions.ForcedReads
