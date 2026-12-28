import constructions.ForcedReads.Staged

/-! The encoding argument: what the device holds, the memory's answers and, for each read, the place of
    its encoding among the words hashed and, for each slot it may decode, the place of the slot's word
    among its decode calls fix the device's steps, and with them the slots the reads name and the words
    at those slots. Every theorem is a COUNT over executions: the memories of a family and the reads'
    digests. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

variable {n q N r D R Z : Nat} {Call : Type}

/-- The place of read i's encoding among the words hashed; their number when it is not among them. -/
def place (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M : Fin n → Fin q) (F : Had r R Z q D) (i : Fin R) : Nat :=
  F.words.idxOf (target pos slot z M F i)

/-- The place of slot σ's word among the decode calls; their number when it is not among them. -/
def dplace (M : Fin n → Fin q) (F : Had r R Z q D) (σ : Fin n) : Nat := (F.decoded.map Prod.fst).idxOf (σ.val,M σ)

private theorem first_same {A : Type} [BEq A] [LawfulBEq A] (L L' wg s s' : List A) (a t t' : A)
    (pl : L.idxOf t = L'.idxOf t') (hL : L = wg ++ [a] ++ s) (hL' : L' = wg ++ [a] ++ s') (hit : a = t) : a = t' := by
  subst hit hL hL'
  have mem : a ∈ wg ++ [a] := by simp
  have lt := List.idxOf_lt_length_of_mem mem
  have idx : ((wg ++ [a]) ++ s).idxOf a = (wg ++ [a]).idxOf a := by
    rw [List.idxOf_append]; simp only [mem,↓reduceIte]
  rw [idx] at pl
  have lt' : ((wg ++ [a]) ++ s').idxOf t' < ((wg ++ [a]) ++ s').length := by
    rw [← pl,List.length_append]; omega
  have got : ((wg ++ [a]) ++ s')[((wg ++ [a]) ++ s').idxOf t']? = some a := by
    rw [← pl,List.getElem?_append_left lt,List.getElem?_eq_getElem lt,List.getElem_idxOf lt]
  rw [List.getElem?_eq_getElem lt',List.getElem_idxOf lt'] at got
  exact (Option.some.inj got).symm

private theorem hit_same (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M M' : Fin n → Fin q) (F F' : Had r R Z q D)
    (wg s s' : List (Hashed R Z q)) (i : Fin R) (σ : Fin n) (w : Fin q)
    (sl : F.slot pos slot i = σ) (sl' : F'.slot pos slot i = σ)
    (ws : F.words = wg ++ [(some i,z i,w)] ++ s) (ws' : F'.words = wg ++ [(some i,z i,w)] ++ s')
    (pl : place pos slot z M F i = place pos slot z M' F' i) (hit : w = M σ) : w = M' σ := by
  have tg : target pos slot z M F i = (some i,z i,w) := by simp [target,sl,hit]
  have tg' : target pos slot z M' F' i = (some i,z i,M' σ) := by simp [target,sl']
  unfold place at pl
  rw [tg,tg'] at pl
  simpa using first_same _ _ wg s s' (some i,z i,w) (some i,z i,w) (some i,z i,M' σ) pl ws ws' rfl

/-- Slot σ's word is among the decode calls, at this place. -/
def dhit (M : Fin n → Fin q) (F : Had r R Z q D) (σ : Fin n) : Option Nat :=
  if (σ.val,M σ) ∈ F.decoded.map Prod.fst then some (dplace M F σ) else none

/-- **Two memories with one code take the same steps.** If the device holds the same value on M and
    M', the memory's answers are prefixes of one sequence P, each read's encoding has the same place
    among the words hashed, each slot that can be decoded has its word among the decode calls on both
    or neither, at the same place, whether a decode returns does not vary, and at a slot whose word is
    called what the two return agree, the device ends with the same answers, words and digests. -/
theorem same_run (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells tells' : Call → Fin r)
    (kind : Call → Option (Fin n × Fin q)) (data data' : List Nat → Fin n → Option Nat) (D0 : Fin n × Fin q → Nat)
    (M M' : Fin n → Fin q) (v : Fin R → Fin D) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (P : List (Fin r))
    (opn : List (Fin n)) (closed : ∀ sent σ, σ ∉ opn → data sent σ = none)
    (ready : ∀ sent σ, (data sent σ).isSome = (data' sent σ).isSome) :
    ∀ (t : Nat) (g : Had r R Z q D),
      (∀ (k : Nat) a, (play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g).answers[k]? = some a → P[k]? = some a) →
      (∀ (k : Nat) a, (play ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t g).answers[k]? = some a → P[k]? = some a) →
      (∀ i, place pos slot z M (play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g) i =
        place pos slot z M' (play ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t g) i) →
      (∀ σ ∈ opn, dhit M (play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g) σ =
        dhit M' (play ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t g) σ) →
      (∀ σ ∈ opn, (σ.val,M σ) ∈ (play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g).decoded.map Prod.fst →
        ∀ sent, g.sent <+: sent → sent <+: (play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g).sent →
        sent <+: (play ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t g).sent →
        ∀ B B', data sent σ = some B → data' sent σ = some B' → B = B') →
      play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t g =
        play ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t g := by
  intro t
  induction t with
  | zero => exact fun _ _ _ _ _ _ => rfl
  | succ t ih =>
    intro g pa pa' pl dpl agree
    simp only [play] at pa pa' pl dpl agree
    have pre : g.sent <+: (step ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) g).sent := by
      obtain ⟨_,_,s1,_,eq1,_⟩ := grows ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) 1 g
      exact ⟨s1,by rw [show step ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) g =
        play ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) 1 g from rfl,eq1]⟩
    have same : step ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) g =
        step ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') g := by
      obtain ⟨a,h,s,d,eq,_⟩ := grows ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) t
        (step ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) g)
      obtain ⟨a',h',s',d',eq',_⟩ := grows ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') t
        (step ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') g)
      rw [eq] at pa pl dpl agree
      rw [eq'] at pa' pl dpl agree
      cases hk : ask g with
      | inl x =>
        cases hkx : kind x with
        | none =>
          simp only [step,hk,decAt,hkx,Option.map_none] at pa pa'
          have one := pa g.answers.length (tells x) (by simp)
          have two := pa' g.answers.length (tells' x) (by simp)
          have : tells x = tells' x := Option.some.inj (one.symm.trans two)
          simp [step,hk,decAt,hkx,this]
        | some c =>
          cases hd : data g.sent c.1 with
          | none =>
            have hd' : data' g.sent c.1 = none := by
              have := ready g.sent c.1
              rw [hd] at this
              cases h' : data' g.sent c.1 with
              | none => rfl
              | some _ => rw [h'] at this; cases this
            simp [step,hk,decAt,hkx,hd,hd']
          | some B =>
            obtain ⟨B',hd'⟩ : ∃ B', data' g.sent c.1 = some B' := by
              have := ready g.sent c.1
              rw [hd] at this
              cases h' : data' g.sent c.1 with
              | none => rw [h'] at this; cases this
              | some B' => exact ⟨B',rfl⟩
            have mem : c.1 ∈ opn := Classical.byContradiction fun no => by
              rw [closed g.sent c.1 no] at hd; cases hd
            have dp := dpl c.1 mem
            have hL : ((step ask tells (hashAt pos slot (M,v) z H0) (decAt kind data D0 M) g).decoded ++ d).map Prod.fst =
                g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ d.map Prod.fst := by simp [step,hk,decAt,hkx]
            have hL' : ((step ask tells' (hashAt pos slot (M',v) z H0) (decAt kind data' D0 M') g).decoded ++ d').map Prod.fst =
                g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ d'.map Prod.fst := by simp [step,hk,decAt,hkx]
            simp only [dhit,dplace,hL,hL'] at dp
            have toward : ∀ (L L' : List (Nat × Fin q)) (w w' : Fin q),
                ((if (c.1.val,w) ∈ g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ L then
                  some ((g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ L).idxOf (c.1.val,w)) else none) =
                 if (c.1.val,w') ∈ g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ L' then
                  some ((g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ L').idxOf (c.1.val,w')) else none) →
                c.2 = w → c.2 = w' := fun L L' w w' e hit => by
              have inn : (c.1.val,w) ∈ g.decoded.map Prod.fst ++ [(c.1.val,c.2)] ++ L := by simp [hit]
              simp only [inn,↓reduceIte] at e
              split at e
              · have := first_same _ _ (g.decoded.map Prod.fst) L L' (c.1.val,c.2) (c.1.val,w) (c.1.val,w')
                  (Option.some.inj e) rfl rfl (by rw [hit])
                simpa using this
              · cases e
            have both : c.2 = M c.1 ↔ c.2 = M' c.1 :=
              ⟨toward (d.map Prod.fst) (d'.map Prod.fst) (M c.1) (M' c.1) dp,
                toward (d'.map Prod.fst) (d.map Prod.fst) (M' c.1) (M c.1) dp.symm⟩
            have bb : c.2 = M c.1 → B = B' := fun hit => agree c.1 mem (by
                simp only [step,hk,decAt,hkx,Option.map_some,List.map_append,List.mem_append]; simp [hit])
              g.sent (List.prefix_refl _) (by simp [step,hk,decAt,hkx]) (by simp [step,hk,decAt,hkx]) B B' hd hd'
            by_cases hit : c.2 = M c.1
            · simp [step,hk,decAt,hkx,hd,hd',hit,← both.mp hit,bb hit]
            · have : ¬ c.2 = M' c.1 := fun h => hit (both.mpr h)
              simp [step,hk,decAt,hkx,hd,hd',hit,this]
      | inr y =>
        cases y with
        | inr w => simp [step,hk]
        | inl c =>
          have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M',v) z H0 g.sent c := by
            obtain ⟨c1,c2⟩ := c
            cases hr : resolve pos z g.sent c1 with
            | none => simp [hashAt,hr]
            | some i =>
              obtain ⟨named,rfl⟩ := resolve_some hr
              have both : c2 = M (slot i (g.sent[pos i]?.getD 0)) ↔ c2 = M' (slot i (g.sent[pos i]?.getD 0)) := by
                simp only [step,hk] at pl
                constructor
                · exact hit_same pos slot z M M' _ _ (g.hashed.map Prod.fst) (h.map Prod.fst) (h'.map Prod.fst) i _ c2
                    (by simp [Had.slot,List.getElem?_append_left named]) (by simp [Had.slot,List.getElem?_append_left named])
                    (by simp [Had.words,hashAt,hr]) (by simp [Had.words,hashAt,hr]) (pl i)
                · exact hit_same pos slot z M' M _ _ (g.hashed.map Prod.fst) (h'.map Prod.fst) (h.map Prod.fst) i _ c2
                    (by simp [Had.slot,List.getElem?_append_left named]) (by simp [Had.slot,List.getElem?_append_left named])
                    (by simp [Had.words,hashAt,hr]) (by simp [Had.words,hashAt,hr]) (pl i).symm
              simp [hashAt,hr,both]
          simp [step,hk,this]
    rw [play,play,← same]
    rw [← same] at pa' pl dpl agree
    exact ih _ pa pa' pl dpl fun σ mem hit sent p1 p2 p3 => agree σ mem hit sent (pre.trans p1) p2 p3

/-- What the reads' hashed encodings tell of the memory: a credited slot s holds the word hashed at
    the place `hit i` of a read i that names s. -/
def known (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (credit : Fin n → Bool) (F : Had r R Z q D)
    (hit : Fin R → Nat) (s : Fin n) : Option (Fin q) :=
  if credit s then (List.finRange R).findSome? fun i => if F.slot pos slot i = s then F.words[hit i]?.map (·.2.2) else none
  else none

/-- The number of distinct credited slots the reads name. -/
def pairsNamed (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (credit : Fin n → Bool) (F : Had r R Z q D) : Nat :=
  (List.finRange n).countP fun s => credit s && (List.finRange R).any fun i => F.slot pos slot i == s

/-- The reads name at most as many slots as there are reads. -/
theorem pairsNamed_le (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (credit : Fin n → Bool) (F : Had r R Z q D) :
    pairsNamed pos slot credit F ≤ R := by
  have := count_image (F.slot pos slot) (fun _ => true) (List.finRange n) (List.nodup_finRange n) (List.finRange R)
  simp only [Bool.and_true,List.countP_true,List.length_finRange] at this
  exact Nat.le_trans (List.countP_mono_left fun s _ h => by
    simp only [Bool.and_eq_true] at h; exact h.2) this

theorem known_agrees (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (credit : Fin n → Bool) (M : Fin n → Fin q)
    (F : Had r R Z q D) : agrees (known pos slot credit F (place pos slot z M F)) M = true := by
  simp only [agrees,List.all_eq_true]
  intro s _
  cases hk : known pos slot credit F (place pos slot z M F) s with
  | none => rfl
  | some w =>
    unfold known at hk
    split at hk
    rotate_left
    · cases hk
    obtain ⟨i,_,fi⟩ := List.exists_of_findSome?_eq_some hk
    split at fi
    · next sl =>
      cases he : F.words[place pos slot z M F i]? with
      | none => simp [he] at fi
      | some e =>
        obtain ⟨lt,at_⟩ := List.getElem?_eq_some_iff.mp he
        have : e = target pos slot z M F i := by rw [← at_]; exact List.getElem_idxOf lt
        simp only [he,Option.map_some,Option.some.injEq] at fi
        simp [← fi,this,target,sl]
    · cases fi

theorem known_defined (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (credit : Fin n → Bool) (M : Fin n → Fin q)
    (F : Had r R Z q D) (e : Nat) (most : high e (hashedAt pos slot z M F) = true) :
    pairsNamed pos slot credit F - e ≤ defined (known pos slot credit F (place pos slot z M F)) := by
  have cover : ∀ s : Fin n, (credit s && (List.finRange R).any fun i => F.slot pos slot i == s) = true →
      ((known pos slot credit F (place pos slot z M F) s).isSome ||
        (List.finRange R).any fun i => F.slot pos slot i == s && !hashedAt pos slot z M F i) = true := by
    intro s named
    simp only [Bool.and_eq_true] at named
    obtain ⟨i,_,sl⟩ := List.any_eq_true.mp named.2
    cases hh : hashedAt pos slot z M F i with
    | false => simp only [Bool.or_eq_true,List.any_eq_true]; exact .inr ⟨i,List.mem_finRange i,by simp [sl,hh]⟩
    | true =>
      have lt : place pos slot z M F i < F.words.length := List.idxOf_lt_length_of_mem (of_decide_eq_true hh)
      have : (known pos slot credit F (place pos slot z M F) s).isSome = true := by
        unfold known
        simp only [named.1,↓reduceIte]
        exact List.findSome?_isSome_iff.mpr ⟨i,List.mem_finRange i,by simp [beq_iff_eq.mp sl,List.getElem?_eq_getElem lt]⟩
      simp [this]
  have split := Nat.le_trans (List.countP_mono_left fun s _ => cover s)
    (count_or (fun s => (known pos slot credit F (place pos slot z M F) s).isSome)
      (fun s => (List.finRange R).any fun i => F.slot pos slot i == s && !hashedAt pos slot z M F i) (List.finRange n))
  have lost := count_image (F.slot pos slot) (fun i => !hashedAt pos slot z M F i) (List.finRange n) (List.nodup_finRange n)
    (List.finRange R)
  have total := List.length_eq_countP_add_countP (hashedAt pos slot z M F) (l := List.finRange R)
  have : (List.finRange R).countP (fun i => !hashedAt pos slot z M F i) =
      (List.finRange R).countP (fun a => decide ¬hashedAt pos slot z M F a = true) :=
    List.countP_congr fun a _ => by cases hashedAt pos slot z M F a <;> simp
  simp only [high,decide_eq_true_eq] at most
  rw [List.length_finRange] at total
  unfold pairsNamed defined
  omega

/-- A hit's place, in t+1 values: t for no hit. -/
def dcode (t : Nat) (o : Option Nat) : Fin (t+1) := ⟨(o.map (min · t)).getD t,by cases o <;> simp; omega⟩

theorem dcode_inj {t : Nat} {o o' : Option Nat} (lt : ∀ k, o = some k → k < t) (lt' : ∀ k, o' = some k → k < t)
    (eq : dcode t o = dcode t o') : o = o' := by
  have ev := congrArg Fin.val eq
  cases o with
  | none => cases o' with
    | none => rfl
    | some k' => have := lt' k' rfl; simp [dcode] at ev; omega
  | some k => cases o' with
    | none => have := lt k rfl; simp [dcode] at ev; omega
    | some k' =>
      have := lt k rfl; have := lt' k' rfl
      simp [dcode] at ev; congr; omega

theorem dhit_lt {M : Fin n → Fin q} {F : Had r R Z q D} {σ : Fin n} {k : Nat} (h : dhit M F σ = some k) :
    k < F.decoded.length := by
  unfold dhit at h
  split at h
  · next mem => cases h; have := List.idxOf_lt_length_of_mem mem; simpa [dplace] using this
  · cases h

theorem high_mono {e : Nat} {p p' : Fin R → Bool} (sub : ∀ i, p i = true → p' i = true)
    (h : high e p = true) : high e p' = true := by
  unfold high at *
  have := List.countP_mono_left (l := List.finRange R) fun i _ => sub i
  simp only [decide_eq_true_eq] at *
  omega

theorem pad_prefix {A : Type} {l : List A} {T : Nat} (z : A) (le : l.length ≤ T) (k : Nat) (a : A)
    (at_ : l[k]? = some a) : ((l ++ List.replicate (T - l.length) z).take T)[k]? = some a := by
  obtain ⟨lt,_⟩ := List.getElem?_eq_some_iff.mp at_
  rw [List.take_of_length_le (by simp; omega),List.getElem?_append_left lt,at_]

theorem two_parts {G G1 Z D Q' C R L W : Nat} (total : G ≤ G1 + Z) (g1 : G1 ≤ R * (L * (W / D)))
    (z : Z * Q' ≤ C * L * W) : G * (D * Q') ≤ (C * D + R * Q') * (L * W) := by
  have div := Nat.div_mul_le_self W D
  calc G * (D * Q') ≤ (G1 + Z) * (D * Q') := Nat.mul_le_mul_right _ total
    _ = G1 * D * Q' + Z * Q' * D := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ R * (L * (W / D)) * D * Q' + C * L * W * D :=
      Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ g1)) (Nat.mul_le_mul_right _ z)
    _ = R * L * Q' * (W / D * D) + C * L * W * D := by congr 1; ac_rfl
    _ ≤ R * L * Q' * W + C * L * W * D := Nat.add_le_add_right (Nat.mul_le_mul_left _ div) _
    _ = (C * D + R * Q') * (L * W) := by rw [Nat.add_mul,Nat.add_comm]; congr 1 <;> ac_rfl

end Constructions.ForcedReads
