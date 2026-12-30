module

public import constructions.ForcedReads.Count

/-! The staged device, with two primitives idealized: the codec's permutation and H.

    The memory M holds one word for each slot: a (block, key) pair's encoding. The device holds one of
    N values, any function of M, and then takes steps, each chosen from what it has and the seeds it
    has seen: a call about the memory, a decode call, a call to H at a seed and a word, or the next
    word it puts out.
    So the block a read names, and every call, may depend on everything the device has seen. A read's
    seed is drawn when the read is named. H at the seed of a named read is a random function: the
    read's digest at the encoding the read is of; a call at any other seed is answered by a function
    fixed outside the count (`Seeds` counts the executions on which that is not one function). Every
    theorem is a COUNT over executions: the memories of a family and the reads' digests. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

variable {n q N r D R Z : Nat} {Call : Type}

/-- A word hashed: the read at whose seed it was hashed (none: a seed of no read named so far), the
    seed, and the word. -/
abbrev Hashed (R Z q : Nat) := Option (Fin R) × Fin Z × Fin q

/-- What the device has after some steps: the memory's answers, the words it hashed with their
    digests, the words it sent, and its decode calls (a slot and a word) with their answers. -/
structure Had (r R Z q D : Nat) where
  answers : List (Fin r) := []
  hashed : List (Hashed R Z q × Fin D) := []
  sent : List Nat := []
  decoded : List ((Nat × Fin q) × Nat) := []

/-- A step: a call about the memory (answered by the memory, or a decode call, answered by `Dec`), H at
    a seed and a word, or the next word put out. -/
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
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) (g : Had r R Z q D) : Had r R Z q D :=
  match ask g with
  | .inl x => match Dec g.sent x with
    | some d => {g with decoded := g.decoded ++ [d]}
    | none => {g with answers := g.answers ++ [tells x]}
  | .inr (.inl c) => {g with hashed := g.hashed ++ [H g.sent c]}
  | .inr (.inr a) => {g with sent := g.sent ++ [a]}

def play (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) : Nat → Had r R Z q D → Had r R Z q D
  | 0, g => g
  | t+1, g => play ask tells H Dec t (step ask tells H Dec g)

theorem grows (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) : ∀ (t : Nat) (g : Had r R Z q D), ∃ a h s d,
      play ask tells H Dec t g = ⟨g.answers ++ a,g.hashed ++ h,g.sent ++ s,g.decoded ++ d⟩ ∧ h.length ≤ t ∧ d.length ≤ t := by
  intro t
  induction t with
  | zero => exact fun g => ⟨[],[],[],[],by simp [play],Nat.le_refl _,Nat.le_refl _⟩
  | succ t ih =>
    intro g
    obtain ⟨a,h,s,d,eq,len,dl⟩ := ih (step ask tells H Dec g)
    rw [play,eq]
    cases hk : ask g with
    | inl x =>
      cases hd : Dec g.sent x with
      | none => exact ⟨tells x :: a,h,s,d,by simp [step,hk,hd],by omega,by omega⟩
      | some e => exact ⟨a,h,s,e :: d,by simp [step,hk,hd],by omega,by simp; omega⟩
    | inr y =>
      cases y with
      | inl c => exact ⟨a,H g.sent c :: h,s,d,by simp [step,hk],by simp; omega,by omega⟩
      | inr w => exact ⟨a,h,w :: s,d,by simp [step,hk],by omega,by omega⟩

/-- A step only adds to the words out. -/
theorem step_sent (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) (g : Had r R Z q D) : g.sent <+: (step ask tells H Dec g).sent := by
  obtain ⟨_,_,s,_,eq,_⟩ := grows ask tells H Dec 1 g
  exact ⟨s,(congrArg Had.sent eq).symm⟩

/-- Two devices that choose the same step and get the same answer to it take it alike. -/
theorem step_congr {ask ask' : Had r R Z q D → Step Call Z q} {tells tells' : Call → Fin r}
    {H H' : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D} {Dec Dec' : List Nat → Call → Option ((Nat × Fin q) × Nat)}
    {g : Had r R Z q D} (a : ask g = ask' g)
    (call : ∀ x, ask g = .inl x → Dec g.sent x = Dec' g.sent x ∧ (Dec g.sent x = none → tells x = tells' x))
    (hash : ∀ c, ask g = .inr (.inl c) → H g.sent c = H' g.sent c) : step ask tells H Dec g = step ask' tells' H' Dec' g := by
  unfold step
  rw [← a]
  split
  · next x hk =>
    obtain ⟨d,t⟩ := call x hk
    rw [← d]
    split
    · rfl
    · next none => rw [t none]
  · next c hk => rw [hash c hk]
  · rfl

/-- H answers two executions alike when at the read resolved the word is the slot's in both or neither, and
    its digest is one. -/
theorem hashAt_congr {pos : Fin R → Nat} {slot : Fin R → Nat → Fin n} {x y : Oracles n q R D} {z : Fin R → Fin Z}
    {H0 : Fin Z × Fin q → Fin D} {sent : List Nat} {c : Fin Z × Fin q}
    (same : ∀ i, resolve pos z sent c.1 = some i → (c.2 = x.1 (slot i (sent.getD (pos i) 0)) ↔ c.2 = y.1 (slot i (sent.getD (pos i) 0))) ∧
      (c.2 = x.1 (slot i (sent.getD (pos i) 0)) → x.2 i = y.2 i)) :
    hashAt pos slot x z H0 sent c = hashAt pos slot y z H0 sent c := by
  unfold hashAt
  cases hr : resolve pos z sent c.1 with
  | none => rfl
  | some i =>
    obtain ⟨hit,digest⟩ := same i hr
    by_cases h : c.2 = x.1 (slot i (sent.getD (pos i) 0))
    · simp only [eq_true h,eq_true (hit.mp h),digest h]
    · simp only [eq_false h,eq_false (mt hit.mpr h),↓reduceIte]

/-- The device's steps, in order. -/
def calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) : Nat → Had r R Z q D → List (Step Call Z q)
  | 0, _ => []
  | t+1, g => ask g :: calls ask tells H Dec t (step ask tells H Dec g)

/-- A step that the memory answers: a call about it that is no decode call. -/
def answered (kind : Call → Bool) : Step Call Z q → Bool
  | .inl x => !kind x
  | _ => false

/-- The memory's answers the device ends with are one for each of its calls that the memory answers. -/
theorem answers_calls (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) (kind : Call → Bool)
    (kinds : ∀ sent x, (Dec sent x).isSome = kind x) : ∀ (t : Nat) (g : Had r R Z q D),
      (play ask tells H Dec t g).answers.length =
        g.answers.length + (calls ask tells H Dec t g).countP (answered (Z := Z) (q := q) kind) := by
  intro t
  induction t with
  | zero => exact fun _ => rfl
  | succ t ih =>
    intro g
    rw [play,ih,calls,List.countP_cons]
    cases hk : ask g with
    | inl x =>
      have := kinds g.sent x
      cases hd : Dec g.sent x with
      | none => rw [hd] at this; simp [step,hk,hd,answered,← this]; omega
      | some e => rw [hd] at this; simp [step,hk,hd,answered,← this]
    | inr y => cases y <;> simp [step,hk,answered]

/-- What the device has after its t steps. Each step is chosen from what it holds, what it has, and
    the seeds it has seen. -/
def endState (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (dec : (Fin n → Fin q) → List Nat → Call → Option ((Nat × Fin q) × Nat))
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D) : Had r R Z q D :=
  play (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1) (hashAt pos slot x z H0) (dec x.1) t {}

/-- It has hashed and decoded at most one word a step. -/
theorem endState_lengths (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (dec : (Fin n → Fin q) → List Nat → Call → Option ((Nat × Fin q) × Nat))
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D)
    (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D) :
    (endState pos slot held tells dec z H0 ask t x).hashed.length ≤ t ∧ (endState pos slot held tells dec z H0 ask t x).decoded.length ≤ t := by
  obtain ⟨_,_,_,_,eq,len⟩ := grows (fun g => ask (held x.1) g (seen pos z g.sent.length)) (tells x.1) (hashAt pos slot x z H0) (dec x.1) t {}
  unfold endState; rw [eq]; simpa using len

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
    (dec : (Fin n → Fin q) → List Nat → Call → Option ((Nat × Fin q) × Nat))
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (x : Oracles n q R D)
    (i : Fin R) : Bool :=
  decide ((endState pos slot held tells dec z H0 ask t x).sent.getD (pos i + 1) 0 % D = (x.2 i).val)

/-- A device that never hashes read i's encoding at read i's seed takes the same steps whatever the
    digest of read i is. -/
theorem unasked (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat))
    (M : Fin n → Fin q) (u v : Fin R → Fin D) (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (i : Fin R)
    (off : ∀ j, j ≠ i → u j = v j) : ∀ (t : Nat) (g : Had r R Z q D),
      hashedAt pos slot z M (play ask tells (hashAt pos slot (M,u) z H0) Dec t g) i = false →
      play ask tells (hashAt pos slot (M,v) z H0) Dec t g = play ask tells (hashAt pos slot (M,u) z H0) Dec t g := by
  intro t
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih =>
    intro g miss
    rw [play] at miss
    have same : step ask tells (hashAt pos slot (M,v) z H0) Dec g = step ask tells (hashAt pos slot (M,u) z H0) Dec g :=
      step_congr rfl (fun _ _ => ⟨rfl,fun _ => rfl⟩) fun ⟨c1,c2⟩ hk => hashAt_congr fun j hr => ⟨Iff.rfl,fun hit =>
        (off j fun ji => by
          obtain ⟨a,h,s,d,run,_⟩ := grows ask tells (hashAt pos slot (M,u) z H0) Dec t (step ask tells (hashAt pos slot (M,u) z H0) Dec g)
          rw [run] at miss
          subst ji hit
          simp [hashedAt,target,Had.slot,Had.words,step,hk,hashAt,hr,List.getElem?_append_left (resolve_some hr).1,(resolve_some hr).2] at miss).symm⟩
    rw [play,same,play]
    exact ih _ miss

/-- A digest for read i that is right though the device never hashed read i's encoding at read i's
    seed: the other digests fixed, that holds for at most one value of v i. -/
theorem guessed (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (dec : (Fin n → Fin q) → List Nat → Call → Option ((Nat × Fin q) × Nat))
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q) (t : Nat) (M : Fin n → Fin q)
    (i : Fin R) (u v : Fin R → Fin D)
    (missU : hashedAt pos slot z M (endState pos slot held tells dec z H0 ask t (M,u)) i = false)
    (rightU : digestRight pos slot held tells dec z H0 ask t (M,u) i = true)
    (rightV : digestRight pos slot held tells dec z H0 ask t (M,v) i = true)
    (off : ∀ j, j ≠ i → u j = v j) : u = v := by
  have same : endState pos slot held tells dec z H0 ask t (M,v) = endState pos slot held tells dec z H0 ask t (M,u) :=
    unasked pos slot _ _ (dec M) M u v z H0 i off t {} missU
  funext j
  by_cases eq : j = i
  · subst eq
    simp only [digestRight,decide_eq_true_eq] at rightU rightV
    rw [same] at rightV
    exact Fin.ext (rightU.symm.trans rightV)
  · exact off j eq

/-- A decode call in an execution with the memory M, by a device that has put out `sent`. `kind` tells
    a decode call, of a slot and a word, from a call the memory answers. It is answered with the slot's
    data (`data sent σ`; none while the slot cannot be decoded) if the word is the slot's, and by D0,
    fixed outside every count, if not: the inverse of the key's permutation, idealized away from the
    one point the memory holds. -/
def decAt (kind : Call → Option (Fin n × Fin q)) (data : List Nat → Fin n → Option Nat) (D0 : Fin n × Fin q → Nat)
    (M : Fin n → Fin q) (sent : List Nat) (x : Call) : Option ((Nat × Fin q) × Nat) :=
  (kind x).map fun c => ((c.1.val,c.2),match data sent c.1 with
    | some B => if c.2 = M c.1 then B else D0 c
    | none => D0 c)

end Constructions.ForcedReads
