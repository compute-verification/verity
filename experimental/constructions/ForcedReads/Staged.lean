import constructions.ForcedReads.Count

/-! The staged device, with two primitives idealized: the codec's permutation and H.

    The memory M holds one word for each slot: a (block, key) pair's encoding. The device holds one of
    N values, any function of M, and then takes steps, each chosen from what it has and the seeds it
    has seen: a call about the memory, a call to H at a seed and a word, a decode of a slot and a word,
    or the next word it puts out. So the block a read names, and every call, may depend on everything
    the device has seen. A read's seed is drawn when the read is named. H at the seed of a named read is
    a random function: the read's digest at the encoding the read is of; a call at any other seed is
    answered by a function fixed outside the count (`Seeds` counts the executions on which that is not
    one function). A decode returns the slot's data at the slot's word. Every
    theorem is a COUNT over executions: the memories of a family and the reads' digests. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

variable {n q N r D R Z : Nat} {Call : Type}

/-- A word hashed: the read at whose seed it was hashed (none: a seed of no read named so far), the
    seed, and the word. -/
abbrev Hashed (R Z q : Nat) := Option (Fin R) × Fin Z × Fin q

/-- What the device has after some steps: the memory's answers, the words it hashed with their
    digests, the words it put out, and the words it decoded with what it got. -/
structure Had (r R Z q D : Nat) where
  answers : List (Fin r) := []
  hashed : List (Hashed R Z q × Fin D) := []
  sent : List Nat := []
  decoded : List ((Nat × Fin q) × Nat) := []

/-- A step: a call about the memory, H at a seed and a word, the next word put out, or a decode of a
    slot and a word. -/
abbrev Step (Call : Type) (Z q : Nat) := Call ⊕ (Fin Z × Fin q) ⊕ Nat ⊕ (Nat × Fin q)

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

/-- A decode in an execution, of the slot c.1 and the word c.2, by a device that has put out `sent`.
    If the slot's data is out and its key drawn (`wr` gives the data) and the word is the slot's: the
    data. Otherwise ρ, fixed outside every count: the key's inverse permutation away from that point. -/
def decAt (M : Fin n → Fin q) (wr : Nat → List Nat → Option Nat) (ρ : Nat × Fin q → Nat) (sent : List Nat)
    (c : Nat × Fin q) : Nat :=
  match wr c.1 sent with
  | some B => if h : c.1 < n then (if c.2 = M ⟨c.1,h⟩ then B else ρ c) else ρ c
  | none => ρ c

def step (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (dec : List Nat → Nat × Fin q → Nat) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (g : Had r R Z q D) : Had r R Z q D :=
  match ask g with
  | .inl x => {g with answers := g.answers ++ [tells x]}
  | .inr (.inl c) => {g with hashed := g.hashed ++ [H g.sent c]}
  | .inr (.inr (.inl a)) => {g with sent := g.sent ++ [a]}
  | .inr (.inr (.inr c)) => {g with decoded := g.decoded ++ [(c,dec g.sent c)]}

def play (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (dec : List Nat → Nat × Fin q → Nat) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : Nat → Had r R Z q D → Had r R Z q D
  | 0, g => g
  | t+1, g => play ask tells dec H t (step ask tells dec H g)

theorem grows (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (dec : List Nat → Nat × Fin q → Nat) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) :
    ∀ (t : Nat) (g : Had r R Z q D), ∃ a h s d,
      play ask tells dec H t g = ⟨g.answers ++ a,g.hashed ++ h,g.sent ++ s,g.decoded ++ d⟩ ∧ h.length ≤ t ∧
        d.length ≤ t := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],[],[],[],by simp [play],Nat.le_refl _,Nat.le_refl _⟩
  | succ t ih =>
    intro g
    obtain ⟨a,h,s,d,eq,len,lend⟩ := ih (step ask tells dec H g)
    rw [play,eq]
    cases hk : ask g with
    | inl x => exact ⟨tells x :: a,h,s,d,by simp [step,hk],by omega,by omega⟩
    | inr y =>
      rcases y with c | w | c
      · exact ⟨a,H g.sent c :: h,s,d,by simp [step,hk],by simp; omega,by omega⟩
      · exact ⟨a,h,w :: s,d,by simp [step,hk],by omega,by omega⟩
      · exact ⟨a,h,s,(c,dec g.sent c) :: d,by simp [step,hk],by omega,by simp; omega⟩

/-- The device's steps, in order. -/
def calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (dec : List Nat → Nat × Fin q → Nat) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : Nat → Had r R Z q D → List (Step Call Z q)
  | 0, _ => []
  | t+1, g => ask g :: calls ask tells dec H t (step ask tells dec H g)

/-- The memory's answers the device ends with are one for each of its calls about the memory. -/
theorem answers_calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (dec : List Nat → Nat × Fin q → Nat) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) : ∀ (t : Nat) (g : Had r R Z q D),
      (play ask tells dec H t g).answers.length = g.answers.length + (calls ask tells dec H t g).countP Sum.isLeft := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    rw [play,ih,calls,List.countP_cons]
    cases hk : ask g with
    | inl x => simp [step,hk]; omega
    | inr y => rcases y with c | w | c <;> simp [step,hk]

/-- What the device has after its t steps. Each step is chosen from what it holds, what it has, and
    the seeds it has seen. -/
def endState (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (wr : (Fin n → Fin q) → Nat → List Nat → Option Nat)
    (ρ : Nat × Fin q → Nat) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D) : Had r R Z q D :=
  play (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1) (decAt x.1 (wr x.1) ρ) (hashAt pos slot x z H0) t {}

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
    (wr : (Fin n → Fin q) → Nat → List Nat → Option Nat) (ρ : Nat × Fin q → Nat)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D)
    (i : Fin R) : Bool :=
  decide ((endState pos slot held tells wr ρ z H0 ask t x).sent.getD (pos i + 1) 0 % D = (x.2 i).val)

/-- A device that never hashes read i's encoding at read i's seed takes the same steps whatever the
    digest of read i is. -/
theorem unasked (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (M : Fin n → Fin q) (u v : Fin R → Fin D) (wr : Nat → List Nat → Option Nat) (ρ : Nat × Fin q → Nat)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (i : Fin R)
    (off : ∀ j, j ≠ i → u j = v j) : ∀ (t : Nat) (g : Had r R Z q D),
      hashedAt pos slot z M (play ask tells (decAt M wr ρ) (hashAt pos slot (M,u) z H0) t g) i = false →
      play ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t g = play ask tells (decAt M wr ρ) (hashAt pos slot (M,u) z H0) t g := by
  intro t
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih =>
    intro g miss
    rw [play] at miss
    have same : step ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) g = step ask tells (decAt M wr ρ) (hashAt pos slot (M,u) z H0) g := by
      cases hk : ask g with
      | inl x => simp [step,hk]
      | inr y =>
        rcases y with c | w | c
        rotate_left
        · simp [step,hk]
        · simp [step,hk]
        · have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M,u) z H0 g.sent c := by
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
                  obtain ⟨a,h,s,_,eq,_⟩ := grows ask tells (decAt M wr ρ) (hashAt pos slot (M,u) z H0) t
                    (step ask tells (decAt M wr ρ) (hashAt pos slot (M,u) z H0) g)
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
    (wr : (Fin n → Fin q) → Nat → List Nat → Option Nat) (ρ : Nat × Fin q → Nat)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (M : Fin n → Fin q)
    (i : Fin R) (u v : Fin R → Fin D)
    (missU : hashedAt pos slot z M (endState pos slot held tells wr ρ z H0 ask t (M,u)) i = false)
    (rightU : digestRight pos slot held tells wr ρ z H0 ask t (M,u) i = true)
    (rightV : digestRight pos slot held tells wr ρ z H0 ask t (M,v) i = true)
    (off : ∀ j, j ≠ i → u j = v j) : u = v := by
  have same : endState pos slot held tells wr ρ z H0 ask t (M,v) = endState pos slot held tells wr ρ z H0 ask t (M,u) :=
    unasked pos slot _ _ M u v (wr M) ρ z H0 i off t {} missU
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

private theorem idx_same {A : Type} [BEq A] [LawfulBEq A] {l l' : List A} (wg s s' : List A) (x y' : A)
    (ws : l = wg ++ [x] ++ s) (ws' : l' = wg ++ [x] ++ s') (pl : l.idxOf x = l'.idxOf y') : y' = x := by
  subst ws ws'
  have mem : x ∈ wg ++ [x] := by simp
  have lt := List.idxOf_lt_length_of_mem mem
  have idx : ((wg ++ [x]) ++ s).idxOf x = (wg ++ [x]).idxOf x := by
    rw [List.idxOf_append]; simp only [mem,↓reduceIte]
  rw [idx] at pl
  have lt' : ((wg ++ [x]) ++ s').idxOf y' < ((wg ++ [x]) ++ s').length := by
    rw [← pl,List.length_append]; omega
  have got : ((wg ++ [x]) ++ s')[((wg ++ [x]) ++ s').idxOf y']? = some x := by
    rw [← pl,List.getElem?_append_left lt,List.getElem?_eq_getElem lt,List.getElem_idxOf lt]
  rw [List.getElem?_eq_getElem lt',List.getElem_idxOf lt'] at got
  exact Option.some.inj got

private theorem hit_same (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (z : Fin R → Fin Z) (M M' : Fin n → Fin q) (F F' : Had r R Z q D)
    (wg s s' : List (Hashed R Z q)) (i : Fin R) (σ : Fin n) (w : Fin q)
    (sl : F.slot pos slot i = σ) (sl' : F'.slot pos slot i = σ)
    (ws : F.words = wg ++ [(some i,z i,w)] ++ s) (ws' : F'.words = wg ++ [(some i,z i,w)] ++ s')
    (pl : place pos slot z M F i = place pos slot z M' F' i) (hit : w = M σ) : w = M' σ := by
  have tg : target pos slot z M F i = (some i,z i,w) := by simp [target,sl,hit]
  have tg' : target pos slot z M' F' i = (some i,z i,M' σ) := by simp [target,sl']
  unfold place at pl
  rw [tg,tg'] at pl
  simpa using (idx_same wg s s' _ _ ws ws' pl).symm

/-- The slots and words the device decoded, in order. -/
def Had.decodes (F : Had r R Z q D) : List (Nat × Fin q) := F.decoded.map Prod.fst

/-- The place of slot σ's word among the words decoded at σ; their number when it is not among them. -/
def placeD (M : Fin n → Fin q) (F : Had r R Z q D) (σ : Fin n) : Nat := F.decodes.idxOf (σ.val,M σ)

/-- **Two memories with one code take the same steps.** If the device holds the same value on M and
    M', the memory's answers are prefixes of one sequence P, each read's encoding has the same place
    among the words hashed and each slot's word the same place among the words decoded, the device
    ends with the same answers, words, digests and decoded data. -/
theorem same_run (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells tells' : Call → Fin r)
    (M M' : Fin n → Fin q) (v : Fin R → Fin D) (wr : Nat → List Nat → Option Nat) (ρ : Nat × Fin q → Nat)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (P : List (Fin r)) :
    ∀ (t : Nat) (g : Had r R Z q D),
      (∀ (k : Nat) a, (play ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t g).answers[k]? = some a → P[k]? = some a) →
      (∀ (k : Nat) a, (play ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) t g).answers[k]? = some a → P[k]? = some a) →
      (∀ i, place pos slot z M (play ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t g) i =
        place pos slot z M' (play ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) t g) i) →
      (∀ σ, placeD M (play ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t g) σ =
        placeD M' (play ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) t g) σ) →
      play ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t g =
        play ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) t g := by
  intro t
  induction t with
  | zero => exact fun _ _ _ _ _ => rfl
  | succ t ih =>
    intro g pa pa' pl pd
    simp only [play] at pa pa' pl pd
    have same : step ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) g =
        step ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) g := by
      obtain ⟨a,h,s,d,eq,_⟩ := grows ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) t
        (step ask tells (decAt M wr ρ) (hashAt pos slot (M,v) z H0) g)
      obtain ⟨a',h',s',d',eq',_⟩ := grows ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) t
        (step ask tells' (decAt M' wr ρ) (hashAt pos slot (M',v) z H0) g)
      rw [eq] at pa pl pd
      rw [eq'] at pa' pl pd
      cases hk : ask g with
      | inl x =>
        simp only [step,hk] at pa pa'
        have one := pa g.answers.length (tells x) (by simp)
        have two := pa' g.answers.length (tells' x) (by simp)
        have : tells x = tells' x := Option.some.inj (one.symm.trans two)
        simp [step,hk,this]
      | inr y =>
        rcases y with c | w | c
        · have : hashAt pos slot (M,v) z H0 g.sent c = hashAt pos slot (M',v) z H0 g.sent c := by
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
        · simp [step,hk]
        · have : decAt M wr ρ g.sent c = decAt M' wr ρ g.sent c := by
            obtain ⟨c1,c2⟩ := c
            unfold decAt
            cases wr c1 g.sent with
            | none => rfl
            | some B =>
              by_cases lt : c1 < n
              · have both : c2 = M ⟨c1,lt⟩ ↔ c2 = M' ⟨c1,lt⟩ := by
                  simp only [step,hk] at pd
                  constructor
                  · intro hit
                    have := idx_same (g.decoded.map Prod.fst) (d.map Prod.fst) (d'.map Prod.fst) (c1,c2) (c1,M' ⟨c1,lt⟩)
                      (l := (g.decoded ++ [((c1,c2),decAt M wr ρ g.sent (c1,c2))] ++ d).map Prod.fst)
                      (l' := (g.decoded ++ [((c1,c2),decAt M' wr ρ g.sent (c1,c2))] ++ d').map Prod.fst)
                      (by simp) (by simp) (by
                        have := pd ⟨c1,lt⟩
                        simpa [placeD,Had.decodes,hit] using this)
                    simpa using this.symm
                  · intro hit
                    have := idx_same (g.decoded.map Prod.fst) (d'.map Prod.fst) (d.map Prod.fst) (c1,c2) (c1,M ⟨c1,lt⟩)
                      (l := (g.decoded ++ [((c1,c2),decAt M' wr ρ g.sent (c1,c2))] ++ d').map Prod.fst)
                      (l' := (g.decoded ++ [((c1,c2),decAt M wr ρ g.sent (c1,c2))] ++ d).map Prod.fst)
                      (by simp) (by simp) (by
                        have := (pd ⟨c1,lt⟩).symm
                        simpa [placeD,Had.decodes,hit] using this)
                    simpa using this.symm
                simp [lt,both]
              · simp [lt]
          simp [step,hk,this]
    rw [play,play,← same]
    rw [← same] at pa' pl pd
    exact ih _ pa pa' pl pd

end Verity.ForcedReads
