import constructions.ForcedReads.Count

/-! The staged device, with two primitives idealized: the codec's permutation and H.

    The memory M holds one word for each slot: a (block, key) pair's encoding. The device holds one of
    N values, any function of M, and then takes steps, each chosen from what it has and the seeds it
    has seen: a call about the memory, a call to H at a seed and a word, or the next word it puts out.
    So the block a read names, and every call, may depend on everything the device has seen. A read's
    seed is drawn when the read is named. H at the seed of a named read is a random function: the
    read's digest at the encoding the read is of; a call at any other seed is answered by a function
    fixed outside the count (`Seeds` counts the executions on which that is not one function). Every
    theorem is a COUNT over executions: the memories of a family and the reads' digests. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

variable {n q N r D R Z : Nat} {Call : Type}

/-- A word hashed: the read at whose seed it was hashed (none: a seed of no read named so far), the
    seed, and the word. -/
abbrev Hashed (R Z q : Nat) := Option (Fin R) × Fin Z × Fin q

/-- What the device has after some steps: the memory's answers, the words it hashed with their
    digests, and the words it sent. -/
structure Had (r R Z q D : Nat) where
  answers : List (Fin r) := []
  hashed : List (Hashed R Z q × Fin D) := []
  sent : List Nat := []

/-- A step: a call about the memory, H at a seed and a word, or the next word put out. -/
abbrev Step (Call : Type) (Z q : Nat) := Call ⊕ (Fin Z × Fin q) ⊕ Nat

/-- An execution's oracles: the memory M, a word for each slot, and for each read the digest v of
    the encoding it is of, at the read's fresh seed. -/
abbrev Oracles (n q R D : Nat) := (Fin n → Fin q) × (Fin R → Fin D)

/-- The first read named so far (its block is among the words out) whose seed is s. -/
def resolve (pos : Fin R → Nat) (z : Fin R → Fin Z) (sent : List Nat) (s : Fin Z) : Option (Fin R) :=
  (List.finRange R).find? fun i => decide (pos i < sent.length) && z i == s

/-- The seeds the device has seen when ℓ words are out: those of the reads named. -/
def seen (pos : Fin R → Nat) (z : Fin R → Fin Z) (ℓ : Nat) : List (Fin Z) :=
  ((List.finRange R).filter fun i => pos i < ℓ).map z

/-- H in an execution with the seeds z, called at the seed c.1 and the word c.2 by a device that has
    put out `sent`. At the seed of a read i named so far: the digest v i at the word of the slot read i
    names, and H0, fixed outside every count, elsewhere. At any other seed: H0. -/
def hashAt (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (x : Oracles n q R D) (z : Fin R → Fin Z)
    (H0 : Fin Z × Fin q → Fin D) (sent : List Nat) (c : Fin Z × Fin q) : Hashed R Z q × Fin D :=
  match resolve pos z sent c.1 with
  | some i => ((some i,c),if c.2 = x.1 (slot i (sent.getD (pos i) 0)) then x.2 i else H0 c)
  | none => ((none,c),H0 c)

theorem resolve_some {pos : Fin R → Nat} {z : Fin R → Fin Z} {sent : List Nat} {s : Fin Z} {i : Fin R}
    (h : resolve pos z sent s = some i) : pos i < sent.length ∧ z i = s := by
  have := List.find?_some h
  simpa using this

def step (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (g : Had r R Z q D) : Had r R Z q D :=
  match ask g with
  | .inl x => {g with answers := g.answers ++ [tells x]}
  | .inr (.inl c) => {g with hashed := g.hashed ++ [H g.sent c]}
  | .inr (.inr a) => {g with sent := g.sent ++ [a]}

def play (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : Nat → Had r R Z q D → Had r R Z q D
  | 0, g => g
  | t+1, g => play ask tells H t (step ask tells H g)

theorem grows (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : ∀ (t : Nat) (g : Had r R Z q D), ∃ a h s,
      play ask tells H t g = ⟨g.answers ++ a,g.hashed ++ h,g.sent ++ s⟩ ∧ h.length ≤ t := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],[],[],by simp [play],Nat.le_refl _⟩
  | succ t ih =>
    intro g
    obtain ⟨a,h,s,eq,len⟩ := ih (step ask tells H g)
    rw [play,eq]
    cases hk : ask g with
    | inl x => exact ⟨tells x :: a,h,s,by simp [step,hk],by omega⟩
    | inr y =>
      cases y with
      | inl c => exact ⟨a,H g.sent c :: h,s,by simp [step,hk],by simp; omega⟩
      | inr w => exact ⟨a,h,w :: s,by simp [step,hk],by omega⟩

/-- The device's steps, in order. -/
def calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : Nat → Had r R Z q D → List (Step Call Z q)
  | 0, _ => []
  | t+1, g => ask g :: calls ask tells H t (step ask tells H g)

/-- The memory's answers the device ends with are one for each of its calls about the memory. -/
theorem answers_calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : ∀ (t : Nat) (g : Had r R Z q D),
      (play ask tells H t g).answers.length = g.answers.length + (calls ask tells H t g).countP Sum.isLeft := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    rw [play,ih,calls,List.countP_cons]
    cases hk : ask g with
    | inl x => simp [step,hk]; omega
    | inr y => cases y <;> simp [step,hk]

/-- What the device has after its t steps. Each step is chosen from what it holds, what it has, and
    the seeds it has seen. -/
def endState (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D) : Had r R Z q D :=
  play (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1) (hashAt pos slot x z H0) t {}

/-- The slot read i names: that of the word the device sent for its block (0 when it sent none). -/
def Had.slot (F : Had r R Z q D) (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (i : Fin R) : Fin n := slot i (F.sent.getD (pos i) 0)

def Had.words (F : Had r R Z q D) : List (Hashed R Z q) := F.hashed.map Prod.fst

/-- Read i's encoding, hashed at read i's seed once drawn. -/
def target (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M : Fin n → Fin q) (F : Had r R Z q D) (i : Fin R) : Hashed R Z q :=
  (some i,z i,M (F.slot pos slot i))

/-- The device hashed read i's encoding at read i's seed. -/
def hashedAt (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M : Fin n → Fin q) (F : Had r R Z q D) (i : Fin R) : Bool :=
  decide (target pos slot z M F i ∈ F.words)

/-- The digest the device sent for read i is the right one: H of the encoding read i is of. -/
def digestRight (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D)
    (i : Fin R) : Bool :=
  decide ((endState pos slot held tells z H0 ask t x).sent.getD (pos i + 1) 0 % D = (x.2 i).val)

/-- A device that never hashes read i's encoding at read i's seed takes the same steps whatever the
    digest of read i is. -/
theorem unasked (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (M : Fin n → Fin q) (u v : Fin R → Fin D) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (i : Fin R)
    (off : ∀ j, j ≠ i → u j = v j) : ∀ (t : Nat) (g : Had r R Z q D),
      hashedAt pos slot z M (play ask tells (hashAt pos slot (M,u) z H0) t g) i = false →
      play ask tells (hashAt pos slot (M,v) z H0) t g = play ask tells (hashAt pos slot (M,u) z H0) t g := by
  intro t
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih =>
    intro g miss
    rw [play] at miss
    have same : step ask tells (hashAt pos slot (M,v) z H0) g = step ask tells (hashAt pos slot (M,u) z H0) g := by
      cases hk : ask g with
      | inl x => simp [step,hk]
      | inr y =>
        cases y with
        | inr w => simp [step,hk]
        | inl c =>
          have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M,u) z H0 g.sent c := by
            obtain ⟨c1,c2⟩ := c
            unfold hashAt
            cases hr : resolve pos z g.sent c1 with
            | none => rfl
            | some i' =>
              obtain ⟨named,rfl⟩ := resolve_some hr
              simp only [List.getD_eq_getElem?_getD]
              by_cases hit : c2 = M (slot i' (g.sent[pos i']?.getD 0))
              · by_cases ci : i' = i
                · exfalso
                  obtain ⟨a,h,s,eq,_⟩ := grows ask tells (hashAt pos slot (M,u) z H0) t (step ask tells (hashAt pos slot (M,u) z H0) g)
                  rw [eq] at miss
                  subst ci hit
                  simp [hashedAt,target,Had.slot,Had.words,step,hk,hashAt,hr,List.getElem?_append_left named] at miss
                · simp [hit,off i' ci]
              · simp [hit]
          simp [step,hk,this]
    rw [play,same,play]
    exact ih _ miss

/-- A digest for read i that is right though the device never hashed read i's encoding at read i's
    seed: the other digests fixed, that holds for at most one value of v i. -/
theorem guessed (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (M : Fin n → Fin q)
    (i : Fin R) (u v : Fin R → Fin D)
    (missU : hashedAt pos slot z M (endState pos slot held tells z H0 ask t (M,u)) i = false)
    (rightU : digestRight pos slot held tells z H0 ask t (M,u) i = true)
    (rightV : digestRight pos slot held tells z H0 ask t (M,v) i = true)
    (off : ∀ j, j ≠ i → u j = v j) : u = v := by
  have same : endState pos slot held tells z H0 ask t (M,v) = endState pos slot held tells z H0 ask t (M,u) :=
    unasked pos slot _ _ M u v z H0 i off t {} missU
  funext j
  by_cases eq : j = i
  · subst eq
    simp only [digestRight,decide_eq_true_eq] at rightU rightV
    rw [same] at rightV
    exact Fin.ext (rightU.symm.trans rightV)
  · exact off j eq

/-! The encoding argument: what the device holds, the memory's answers and, for each read, the place
    of its encoding among the words hashed fix the device's steps, and with them the slots the reads
    name and the words at those slots. -/

/-- The place of read i's encoding among the words hashed; their number when it is not among them. -/
def place (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M : Fin n → Fin q) (F : Had r R Z q D) (i : Fin R) : Nat :=
  F.words.idxOf (target pos slot z M F i)

private theorem hit_same (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M M' : Fin n → Fin q) (F F' : Had r R Z q D)
    (wg s s' : List (Hashed R Z q)) (i : Fin R) (σ : Fin n) (w : Fin q)
    (sl : F.slot pos slot i = σ) (sl' : F'.slot pos slot i = σ)
    (ws : F.words = wg ++ [(some i,z i,w)] ++ s) (ws' : F'.words = wg ++ [(some i,z i,w)] ++ s')
    (pl : place pos slot z M F i = place pos slot z M' F' i) (hit : w = M σ) : w = M' σ := by
  have tg : target pos slot z M F i = (some i,z i,w) := by simp [target,sl,hit]
  have tg' : target pos slot z M' F' i = (some i,z i,M' σ) := by simp [target,sl']
  unfold place at pl
  rw [tg,tg',ws,ws'] at pl
  have mem : (some i,z i,w) ∈ wg ++ [(some i,z i,w)] := by simp
  have lt := List.idxOf_lt_length_of_mem mem
  have idx : ((wg ++ [(some i,z i,w)]) ++ s).idxOf (some i,z i,w) = (wg ++ [(some i,z i,w)]).idxOf (some i,z i,w) := by
    rw [List.idxOf_append]; simp only [mem,↓reduceIte]
  rw [idx] at pl
  have lt' : ((wg ++ [(some i,z i,w)]) ++ s').idxOf (some i,z i,M' σ) < ((wg ++ [(some i,z i,w)]) ++ s').length := by
    rw [← pl,List.length_append]; omega
  have got : ((wg ++ [(some i,z i,w)]) ++ s')[((wg ++ [(some i,z i,w)]) ++ s').idxOf (some i,z i,M' σ)]? = some (some i,z i,w) := by
    rw [← pl,List.getElem?_append_left lt,List.getElem?_eq_getElem lt,List.getElem_idxOf lt]
  rw [List.getElem?_eq_getElem lt',List.getElem_idxOf lt'] at got
  simpa using (Option.some.inj got).symm

/-- **Two memories with one code take the same steps.** If the device holds the same value on M and
    M', the memory's answers are prefixes of one sequence P, and each read's encoding has the same
    place among the words hashed, the device ends with the same answers, words and digests. -/
theorem same_run (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells tells' : Call → Fin r)
    (M M' : Fin n → Fin q) (v : Fin R → Fin D) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (P : List (Fin r)) :
    ∀ (t : Nat) (g : Had r R Z q D),
      (∀ (k : Nat) a, (play ask tells (hashAt pos slot (M,v) z H0) t g).answers[k]? = some a → P[k]? = some a) →
      (∀ (k : Nat) a, (play ask tells' (hashAt pos slot (M',v) z H0) t g).answers[k]? = some a → P[k]? = some a) →
      (∀ i, place pos slot z M (play ask tells (hashAt pos slot (M,v) z H0) t g) i =
        place pos slot z M' (play ask tells' (hashAt pos slot (M',v) z H0) t g) i) →
      play ask tells (hashAt pos slot (M,v) z H0) t g = play ask tells' (hashAt pos slot (M',v) z H0) t g := by
  intro t
  induction t with
  | zero => exact fun _ _ _ _ => rfl
  | succ t ih =>
    intro g pa pa' pl
    simp only [play] at pa pa' pl
    have same : step ask tells (hashAt pos slot (M,v) z H0) g = step ask tells' (hashAt pos slot (M',v) z H0) g := by
      obtain ⟨a,h,s,eq,_⟩ := grows ask tells (hashAt pos slot (M,v) z H0) t (step ask tells (hashAt pos slot (M,v) z H0) g)
      obtain ⟨a',h',s',eq',_⟩ := grows ask tells' (hashAt pos slot (M',v) z H0) t (step ask tells' (hashAt pos slot (M',v) z H0) g)
      rw [eq] at pa pl
      rw [eq'] at pa' pl
      cases hk : ask g with
      | inl x =>
        simp only [step,hk] at pa pa'
        have one := pa g.answers.length (tells x) (by simp)
        have two := pa' g.answers.length (tells' x) (by simp)
        have : tells x = tells' x := Option.some.inj (one.symm.trans two)
        simp [step,hk,this]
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
    rw [← same] at pa' pl
    exact ih _ pa pa' pl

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

theorem high_mono {e : Nat} {p p' : Fin R → Bool} (sub : ∀ i, p i = true → p' i = true)
    (h : high e p = true) : high e p' = true := by
  unfold high at *
  have := List.countP_mono_left (l := List.finRange R) fun i _ => sub i
  simp only [decide_eq_true_eq] at *
  omega

private theorem pad_prefix {A : Type} {l : List A} {T : Nat} (z : A) (le : l.length ≤ T) (k : Nat) (a : A)
    (at_ : l[k]? = some a) : ((l ++ List.replicate (T - l.length) z).take T)[k]? = some a := by
  obtain ⟨lt,_⟩ := List.getElem?_eq_some_iff.mp at_
  rw [List.take_of_length_le (by simp; omega),List.getElem?_append_left lt,at_]

private theorem two_parts {G G1 Z D Q' C R L W : Nat} (total : G ≤ G1 + Z) (g1 : G1 ≤ R * (L * (W / D)))
    (z : Z * Q' ≤ C * L * W) : G * (D * Q') ≤ (C * D + R * Q') * (L * W) := by
  have div := Nat.div_mul_le_self W D
  calc G * (D * Q') ≤ (G1 + Z) * (D * Q') := Nat.mul_le_mul_right _ total
    _ = G1 * D * Q' + Z * Q' * D := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ R * (L * (W / D)) * D * Q' + C * L * W * D :=
      Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ g1)) (Nat.mul_le_mul_right _ z)
    _ = R * L * Q' * (W / D * D) + C * L * W * D := by congr 1; ac_rfl
    _ ≤ R * L * Q' * W + C * L * W * D := Nat.add_le_add_right (Nat.mul_le_mul_left _ div) _
    _ = (C * D + R * Q') * (L * W) := by rw [Nat.add_mul,Nat.add_comm]; congr 1 <;> ac_rfl

/-- **Right digests need the encodings.** A COUNT over the memories of a family whole on the credited
    slots and the D^R sequences of digests. The device holds one of N values and takes t steps, each
    chosen from what it has. Let d be the number of distinct credited slots its reads name on an
    execution. The executions on which d is one that `fit` takes, the device gets at most `T d`
    answers about the memory, and all but e reads are sent the right digest are at most a share
    (R+1)/c + R/D, when for each d that `fit` takes N·r^(T d)·(t+1)^R·c ≤ q^(d−e). The first term
    counts a device that knows the encodings, for each of the R+1 values of d: its code (held value,
    answers, and log2 (t+1) bits a read for the place of its encoding among the words hashed) fixes its
    steps, so the slots it names cost no bits, and fixes the words of all but e of the d slots. The
    second: a right digest of an encoding never hashed at its read's seed, one digest in D for each
    read. Idealized: the codec's permutation (`Whole`) and H a random function at each read's seed;
    nothing about the device but its numbers of steps and answers. Any seeds z. -/
theorem digests_need_encodings (family : List (Fin n → Fin q)) (credit : Fin n → Bool) (whole : Whole credit family)
    (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n)
    (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (fit : Nat → Bool) (T : Nat → Nat) (t e c : Nat) (rpos : 0 < r)
    (digests : 0 < D) (budget : ∀ d, fit d = true → N * (r^(T d) * (t+1)^R) * c ≤ q^(d-e)) :
    (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP (fun x =>
        fit (pairsNamed pos slot credit (endState pos slot held tells z H0 ask t x)) &&
        decide ((endState pos slot held tells z H0 ask t x).answers.length ≤
          T (pairsNamed pos slot credit (endState pos slot held tells z H0 ask t x))) &&
        high e (digestRight pos slot held tells z H0 ask t x)) * (D * c) ≤
      ((R+1) * D + R * c) * (family.length * D^R) := by
  rcases Nat.eq_zero_or_pos c with rfl | cpos
  · simp
  let F (x : Oracles n q R D) := endState pos slot held tells z H0 ask t x
  let pn (x : Oracles n q R D) := pairsNamed pos slot credit (F x)
  let bad (i : Fin R) (x : Oracles n q R D) : Bool :=
    !hashedAt pos slot z x.1 (F x) i && digestRight pos slot held tells z H0 ask t x i
  let enc (x : Oracles n q R D) : Bool :=
    fit (pn x) && decide ((F x).answers.length ≤ T (pn x)) && high e (hashedAt pos slot z x.1 (F x))
  have guesses : ∀ i : Fin R, (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP (bad i) ≤
      family.length * (D^R / D) := fun i => count_rows _ _ _ _ _ fun M _ => by
    refine (Nat.le_div_iff_mul_le digests).mpr ?_
    rw [← length_tables]
    refine fiber _ i fun u v pu pv off => ?_
    simp only [bad,Bool.and_eq_true,Bool.not_eq_true'] at pu pv
    exact guessed pos slot held tells z H0 ask t M i u v pu.1 pu.2 pv.2 off
  have short : ∀ x i, place pos slot z x.1 (F x) i ≤ t := fun x i => by
    obtain ⟨a,h,s,eq,len⟩ := grows (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1) (hashAt pos slot x z H0) t {}
    refine Nat.le_trans List.idxOf_le_length ?_
    show ((endState pos slot held tells z H0 ask t x).hashed.map Prod.fst).length ≤ t
    unfold endState; rw [eq]; simpa using len
  have encodings : (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP enc * c ≤
      (R+1) * family.length * D^R := by
    have each : ∀ (v : Fin R → Fin D) (d : Nat), family.countP (fun M => decide (pn (M,v) = d) && enc (M,v)) ≤
        family.length / c := fun v d => by
      cases fd : fit d
      · rw [List.countP_eq_zero.mpr fun M _ h => by
          simp only [enc,Bool.and_eq_true,decide_eq_true_eq] at h
          rw [h.1] at h; rw [fd] at h; exact absurd h.2.1.1 (by simp)]
        exact Nat.zero_le _
      by_cases some : ∃ M1, (decide (pn (M1,v) = d) && enc (M1,v)) = true
      rotate_left
      · rw [List.countP_eq_zero.mpr fun M _ h => some ⟨M,h⟩]; exact Nat.zero_le _
      obtain ⟨M1,_⟩ := some
      have qpos : 0 < q^(d-e) := Nat.lt_of_lt_of_le (Nat.mul_pos (Nat.mul_pos (held M1).pos
        (Nat.mul_pos (Nat.pow_pos rpos) (Nat.pow_pos (Nat.succ_pos t)))) cpos) (budget d fd)
      let code (M : Fin n → Fin q) : Fin N × List (Fin r) × List (Fin (t+1)) :=
        (held M,((F (M,v)).answers ++ List.replicate (T d - (F (M,v)).answers.length) (⟨0,rpos⟩ : Fin r)).take (T d),
          List.ofFn fun i => (⟨min (place pos slot z M (F (M,v)) i) t,by omega⟩ : Fin (t+1)))
      let advs : List (Fin N × List (Fin r) × List (Fin (t+1))) := (List.finRange N).flatMap fun k =>
        ((lists r (T d)).flatMap fun p => (lists (t+1) R).map (Prod.mk p)).map (Prod.mk k)
      have len : advs.length = N * (r^(T d) * (t+1)^R) := by
        rw [length_product,length_product,length_lists,length_lists,List.length_finRange]
      have one : ∀ a, family.countP (fun M => (decide (pn (M,v) = d) && enc (M,v)) && code M == a) ≤
          family.length / q^(d-e) := fun a => by
        by_cases ex : ∃ M0, ((decide (pn (M0,v) = d) && enc (M0,v)) && code M0 == a) = true
        rotate_left
        · rw [List.countP_eq_zero.mpr fun M _ h => ex ⟨M,h⟩]; exact Nat.zero_le _
        obtain ⟨M0,ok0⟩ := ex
        simp only [enc,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok0
        rcases Nat.eq_zero_or_pos (d-e) with z | p
        · rw [z,Nat.pow_zero,Nat.div_one]; exact List.countP_le_length
        have qp : 0 < q := Nat.pos_of_ne_zero fun h => by
          rw [h,Nat.zero_pow p] at qpos; exact absurd qpos (Nat.lt_irrefl 0)
        have names : d - e ≤ defined (known pos slot credit (F (M0,v)) (place pos slot z M0 (F (M0,v)))) := by
          have := known_defined pos slot z credit M0 (F (M0,v)) e ok0.1.2.2
          rw [← ok0.1.1]; exact this
        refine (Nat.le_div_iff_mul_le qpos).mpr (Nat.le_trans (Nat.mul_le_mul
          (List.countP_mono_left (q := agrees (known pos slot credit (F (M0,v)) (place pos slot z M0 (F (M0,v)))))
            fun M _ ok => ?_) (Nat.pow_le_pow_right qp names))
          (whole _ fun s off => by simp [known,off]))
        simp only [enc,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok
        have codes : code M = code M0 := ok.2.trans ok0.2.symm
        have h1 : held M = held M0 := congrArg Prod.fst codes
        have h2 := congrArg (fun c => c.2.1) codes
        have h3 : ∀ i, place pos slot z M (F (M,v)) i = place pos slot z M0 (F (M0,v)) i := fun i => by
          have := congrArg (fun c => (c.2.2[i.val]?).map Fin.val) codes
          have a := short (M,v) i
          have b := short (M0,v) i
          simp only [code,List.getElem?_ofFn,i.is_lt,↓reduceDIte,Option.map_some,Option.some.injEq,Fin.eta] at this
          dsimp only at a b
          omega
        have lenM : (F (M,v)).answers.length ≤ T d := by have := ok.1.2.1.2; rwa [ok.1.1] at this
        have lenM0 : (F (M0,v)).answers.length ≤ T d := by have := ok0.1.2.1.2; rwa [ok0.1.1] at this
        have run : F (M,v) = F (M0,v) := by
          show play (fun g => ask (held M) g (seen pos z g.sent.length)) (tells M) (hashAt pos slot (M,v) z H0) t {} =
            play (fun g => ask (held M0) g (seen pos z g.sent.length)) (tells M0) (hashAt pos slot (M0,v) z H0) t {}
          rw [← h1]
          refine same_run pos slot (fun g => ask (held M) g (seen pos z g.sent.length)) (tells M) (tells M0) M M0 v z H0
            (code M0).2.1 t {} ?_ ?_ ?_
          · rw [← show (code M).2.1 = (code M0).2.1 from h2]
            exact pad_prefix (⟨0,rpos⟩ : Fin r) lenM
          · rw [h1]
            exact pad_prefix (⟨0,rpos⟩ : Fin r) lenM0
          · intro i
            have := h3 i
            simp only [F,endState] at this
            rw [h1] at this ⊢
            exact this
        have := known_agrees pos slot z credit M (F (M,v))
        rw [show place pos slot z M (F (M,v)) = place pos slot z M0 (F (M0,v)) from funext h3,run] at this
        exact this
      have all := count_any (fun a M => (decide (pn (M,v) = d) && enc (M,v)) && code M == a) family _ one advs
      rw [len] at all
      refine Nat.le_trans (List.countP_mono_left fun M _ ok => ?_) (Nat.le_trans all ?_)
      · refine List.any_eq_true.mpr ⟨code M,?_,by simp [ok]⟩
        exact List.mem_flatMap.mpr ⟨_,List.mem_finRange _,List.mem_map_of_mem (List.mem_flatMap.mpr
          ⟨_,mem_lists _ (by simp; omega),List.mem_map_of_mem (mem_lists _ (by simp))⟩)⟩
      · refine (Nat.le_div_iff_mul_le cpos).mpr ?_
        calc N * (r^(T d) * (t+1)^R) * (family.length / q^(d-e)) * c
            = N * (r^(T d) * (t+1)^R) * c * (family.length / q^(d-e)) := by ac_rfl
          _ ≤ q^(d-e) * (family.length / q^(d-e)) := Nat.mul_le_mul_right _ (budget d fd)
          _ ≤ family.length := Nat.mul_div_le ..
    have every : ∀ v : Fin R → Fin D, family.countP (fun M => enc (M,v)) ≤ (R+1) * (family.length / c) := fun v => by
      have all := count_any (fun d M => decide (pn (M,v) = d) && enc (M,v)) family _ (each v) (List.range (R+1))
      rw [List.length_range] at all
      refine Nat.le_trans (List.countP_mono_left fun M _ ok => ?_) all
      exact List.any_eq_true.mpr ⟨pn (M,v),List.mem_range.mpr (Nat.lt_succ_of_le (pairsNamed_le ..)),by simp [ok]⟩
    have cols := count_cols (fun (M : Fin n → Fin q) (v : Fin R → Fin D) => (M,v)) enc family _ (tables R D)
      fun v _ => every v
    rw [length_tables] at cols
    calc _ ≤ D^R * ((R+1) * (family.length / c)) * c := Nat.mul_le_mul_right _ cols
      _ = (R+1) * (family.length / c * c) * D^R := by ac_rfl
      _ ≤ _ := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _))
  have cover : ∀ x, (fit (pn x) && decide ((F x).answers.length ≤ T (pn x)) &&
      high e (digestRight pos slot held tells z H0 ask t x)) = true →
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

end Verity.ForcedReads
