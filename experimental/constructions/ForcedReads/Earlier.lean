import constructions.ForcedReads.Device

/-! H at an earlier pass's seed, charged as a load.

    A device run against an oracle that answers some calls (`extra`) with a function of the call and
    one memory answer takes, step for step, the steps of a device run against the base oracle that
    makes that memory call instead and rebuilds the answer (`simulate`): the same words out, the same
    decode answers, and its calls are the first's with each extra call turned into a call to the
    memory. ONE execution; no assumption. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

section
variable {r R Z q D : Nat} {Call Call' E : Type}
variable (kind : Call → Bool) (extra : Fin Z × Fin q → Option E) (f : Fin Z × Fin q → Fin r → Hashed R Z q × Fin D)
  (a0 : Fin r) (d0 : (x : Call) → kind x = true → (Nat × Fin q) × Nat) (lift : Call → Call') (new : E → Call')

/-- The steps taken so far: each step adds one entry to one of the lists. -/
def Had.total (g : Had r R Z q D) : Nat := g.answers.length + g.hashed.length + g.sent.length + g.decoded.length

/-- One step of the first device rebuilt from the lists of the second's `L`: its memory answers and
    the extra answers in one list (read from the first counter), its other H answers (the second). -/
def rstep (B : Had r R Z q D → Step Call Z q) (L : Had r R Z q D) (s : Had r R Z q D × Nat × Nat) :
    Had r R Z q D × Nat × Nat :=
  match B s.1 with
  | .inl x => if h : kind x then ({s.1 with decoded := s.1.decoded ++ [L.decoded.getD s.1.decoded.length (d0 x h)]},s.2)
      else ({s.1 with answers := s.1.answers ++ [L.answers.getD s.2.1 a0]},s.2.1+1,s.2.2)
  | .inr (.inl c) => match extra c with
    | some _ => ({s.1 with hashed := s.1.hashed ++ [f c (L.answers.getD s.2.1 a0)]},s.2.1+1,s.2.2)
    | none => ({s.1 with hashed := s.1.hashed ++ [L.hashed.getD s.2.2 (f c a0)]},s.2.1,s.2.2+1)
  | .inr (.inr _) => ({s.1 with sent := s.1.sent ++ [L.sent.getD s.1.sent.length 0]},s.2)

def replay (B : Had r R Z q D → Step Call Z q) (L : Had r R Z q D) : Nat → Had r R Z q D × Nat × Nat
  | 0 => ({},0,0)
  | t+1 => rstep kind extra f a0 d0 B L (replay B L t)

/-- A step of the first device as the second takes it: an extra call becomes a call to the memory. -/
def tr : Step Call Z q → Step Call' Z q
  | .inl x => .inl (lift x)
  | .inr (.inl c) => match extra c with
    | some e => .inl (new e)
    | none => .inr (.inl c)
  | .inr (.inr w) => .inr (.inr w)

variable (A : Had r R Z q D → List (Fin Z) → Step Call Z q) (rs : Nat → List (Fin Z) → Nat → List (Fin Z))

/-- The second device: it rebuilds the first's state from its own and takes the first's step. `s` is
    the seeds it has seen; `rs` recovers from them those seen when fewer words were out. -/
def simNext (g' : Had r R Z q D) (s : List (Fin Z)) : Step Call' Z q :=
  tr extra lift new (A (replay kind extra f a0 d0 (fun g => A g (rs g'.sent.length s g.sent.length)) g' g'.total).1 s)

/-- The first device's oracle: H, but each extra call is answered by f from the memory's answer. -/
def withExtra (te : E → Fin r) (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (sent : List Nat)
    (c : Fin Z × Fin q) : Hashed R Z q × Fin D :=
  match extra c with
  | some e => f c (te e)
  | none => H sent c

/-- `L` holds `g`'s lists as prefixes. -/
def Had.Ext (g L : Had r R Z q D) : Prop :=
  g.answers <+: L.answers ∧ g.hashed <+: L.hashed ∧ g.sent <+: L.sent ∧ g.decoded <+: L.decoded

variable (S : Nat → List (Fin Z)) (tells : Call → Fin r) (tells' : Call' → Fin r) (te : E → Fin r)
  (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D)
  (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat)) (Dec' : List Nat → Call' → Option ((Nat × Fin q) × Nat))

/-- The second device's state stands for the first's. -/
def Sim (g' g : Had r R Z q D) : Prop :=
  (∀ L, g'.Ext L → ∀ ℓ, g.sent.length ≤ ℓ →
    replay kind extra f a0 d0 (fun h => A h (rs ℓ (S ℓ) h.sent.length)) L g'.total = (g,g'.answers.length,g'.hashed.length)) ∧
  g'.sent = g.sent ∧ g'.decoded = g.decoded

private theorem prefix_getD {A : Type} {l L : List A} {a d : A} (h : l ++ [a] <+: L) : L.getD l.length d = a := by
  obtain ⟨t,rfl⟩ := h
  simp

private theorem pre_of_snoc {A : Type} {l L : List A} {a : A} (h : l ++ [a] <+: L) : l <+: L :=
  (List.prefix_append l [a]).trans h

theorem step_total {Call : Type} (ask : Had r R Z q D → Step Call Z q) (tells : Call → Fin r)
    (H : List Nat → Fin Z × Fin q → Hashed R Z q × Fin D) (Dec : List Nat → Call → Option ((Nat × Fin q) × Nat))
    (g : Had r R Z q D) : (step ask tells H Dec g).total = g.total + 1 ∧
      (∀ L, (step ask tells H Dec g).Ext L → g.Ext L) ∧ g.sent.length ≤ (step ask tells H Dec g).sent.length := by
  unfold step
  split
  · split
    · refine ⟨by simp [Had.total]; omega,fun L e => ⟨e.1,e.2.1,e.2.2.1,pre_of_snoc e.2.2.2⟩,Nat.le_refl _⟩
    · refine ⟨by simp [Had.total]; omega,fun L e => ⟨pre_of_snoc e.1,e.2.1,e.2.2.1,e.2.2.2⟩,Nat.le_refl _⟩
  · refine ⟨by simp [Had.total]; omega,fun L e => ⟨e.1,pre_of_snoc e.2.1,e.2.2.1,e.2.2.2⟩,Nat.le_refl _⟩
  · refine ⟨by simp [Had.total]; omega,fun L e => ⟨e.1,e.2.1,pre_of_snoc e.2.2.1,e.2.2.2⟩,by simp⟩

variable (rsS : ∀ ℓ ℓ', ℓ' ≤ ℓ → rs ℓ (S ℓ) ℓ' = S ℓ')
  (lifted : ∀ x, tells' (lift x) = tells x) (fresh : ∀ e, tells' (new e) = te e)
  (decLift : ∀ sent x, Dec' sent (lift x) = Dec sent x) (decNew : ∀ sent e, Dec' sent (new e) = none)
  (kinds : ∀ sent x, (Dec sent x).isSome = kind x)

include rsS lifted fresh decLift decNew kinds in
/-- One step keeps the second device's state standing for the first's, and its step is the first's,
    turned. -/
theorem sim_step {g' g : Had r R Z q D} (sim : Sim kind extra f a0 d0 A rs S g' g) :
    simNext kind extra f a0 d0 lift new A rs g' (S g'.sent.length) = tr extra lift new (A g (S g.sent.length)) ∧
    Sim kind extra f a0 d0 A rs S
      (step (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' g')
      (step (fun h => A h (S h.sent.length)) tells (withExtra extra f te H) Dec g) := by
  obtain ⟨rep,sent,dec⟩ := sim
  have here : (replay kind extra f a0 d0 (fun h => A h (rs g'.sent.length (S g'.sent.length) h.sent.length)) g' g'.total).1 = g := by
    rw [rep g' ⟨List.prefix_refl _,List.prefix_refl _,List.prefix_refl _,List.prefix_refl _⟩ _ (Nat.le_of_eq (by rw [sent]))]
  have first : simNext kind extra f a0 d0 lift new A rs g' (S g'.sent.length) = tr extra lift new (A g (S g.sent.length)) := by
    unfold simNext; rw [here,sent]
  refine ⟨first,?_⟩
  obtain ⟨tot,ext,_⟩ := step_total (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' g'
  obtain ⟨_,_,mono⟩ := step_total (fun h => A h (S h.sent.length)) tells (withExtra extra f te H) Dec g
  have run : ∀ L, (step (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' g').Ext L →
      ∀ ℓ, (step (fun h => A h (S h.sent.length)) tells (withExtra extra f te H) Dec g).sent.length ≤ ℓ →
      replay kind extra f a0 d0 (fun h => A h (rs ℓ (S ℓ) h.sent.length)) L
          (step (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' g').total =
        rstep kind extra f a0 d0 (fun h => A h (rs ℓ (S ℓ) h.sent.length)) L (g,g'.answers.length,g'.hashed.length) ∧
      A g (rs ℓ (S ℓ) g.sent.length) = A g (S g.sent.length) := fun L e ℓ le => by
    rw [tot,replay,rep L (ext L e) ℓ (Nat.le_trans mono le),rsS ℓ _ (Nat.le_trans mono le)]
    exact ⟨rfl,rfl⟩
  unfold step at run ⊢
  dsimp only at run ⊢
  rw [first] at run ⊢
  cases ha : A g (S g.sent.length) with
  | inl x =>
    simp only [ha,tr,decLift,sent] at run ⊢
    cases hd : Dec g.sent x with
    | some d =>
      have hk : kind x = true := by rw [← kinds g.sent x,hd]; rfl
      simp only [hd] at run ⊢
      refine ⟨fun L e ℓ le => ?_,rfl,by rw [dec]⟩
      obtain ⟨r1,r2⟩ := run L e ℓ le
      rw [r1]
      simp only [rstep,r2,hk,↓reduceDIte,← dec,prefix_getD e.2.2.2]
    | none =>
      have hk : kind x = false := by rw [← kinds g.sent x,hd]; rfl
      simp only [hd] at run ⊢
      refine ⟨fun L e ℓ le => ?_,rfl,dec⟩
      obtain ⟨r1,r2⟩ := run L e ℓ le
      rw [r1]
      simp only [rstep,r2,hk,Bool.false_eq_true,↓reduceDIte,prefix_getD e.1,lifted,List.length_append,
        List.length_singleton]
  | inr y =>
    cases y with
    | inl c =>
      cases hx : extra c with
      | some e' =>
        simp only [ha,tr,hx,decNew,withExtra] at run ⊢
        refine ⟨fun L e ℓ le => ?_,sent,dec⟩
        obtain ⟨r1,r2⟩ := run L e ℓ le
        rw [r1]
        simp only [rstep,r2,hx,prefix_getD e.1,fresh,List.length_append,List.length_singleton]
      | none =>
        simp only [ha,tr,hx,withExtra] at run ⊢
        refine ⟨fun L e ℓ le => ?_,sent,dec⟩
        obtain ⟨r1,r2⟩ := run L e ℓ le
        rw [r1]
        simp only [rstep,r2,hx,prefix_getD e.2.1,sent,List.length_append,List.length_singleton]
    | inr w =>
      simp only [ha,tr] at run ⊢
      refine ⟨fun L e ℓ le => ?_,by rw [sent],dec⟩
      obtain ⟨r1,r2⟩ := run L e ℓ le
      rw [r1]
      simp only [rstep,r2]
      rw [← sent,prefix_getD e.2.2.1]

include rsS lifted fresh decLift decNew kinds in
/-- **The second device takes the first's steps.** Run against H, it puts out the words the first
    puts out run against `withExtra` (H, but an extra call answered from a memory answer), gets the
    same decode answers, and its calls are the first's with each extra call turned into a call to the
    memory (`tr`). ONE execution; no assumption. -/
theorem simulate : ∀ (t : Nat) (g' g : Had r R Z q D), Sim kind extra f a0 d0 A rs S g' g →
    Sim kind extra f a0 d0 A rs S
      (play (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' t g')
      (play (fun h => A h (S h.sent.length)) tells (withExtra extra f te H) Dec t g) ∧
    calls (fun h => simNext kind extra f a0 d0 lift new A rs h (S h.sent.length)) tells' H Dec' t g' =
      (calls (fun h => A h (S h.sent.length)) tells (withExtra extra f te H) Dec t g).map (tr extra lift new)
  | 0, _, _, sim => ⟨sim,rfl⟩
  | t+1, g', g, sim => by
    obtain ⟨first,next⟩ := sim_step kind extra f a0 d0 lift new A rs S tells tells' te H Dec Dec' rsS lifted fresh
      decLift decNew kinds sim
    obtain ⟨s,c⟩ := simulate t _ _ next
    refine ⟨s,?_⟩
    rw [calls,calls,c,List.map_cons]
    exact congrArg (· :: _) (by simpa using first)

/-- The empty states stand for each other. -/
theorem sim_empty : Sim kind extra f a0 d0 A rs S ({} : Had r R Z q D) {} :=
  ⟨fun _ _ _ _ => rfl,rfl,rfl⟩

end

/-! The device that loads where another calls H at an earlier read's seed. -/

/-- The seeds seen when ℓ' words are out, recovered from those seen when ℓ are. -/
def restrict {R Z : Nat} (pos : Fin R → Nat) (ℓ : Nat) (s : List (Fin Z)) (ℓ' : Nat) : List (Fin Z) :=
  (((List.finRange R).filter fun i => decide (pos i < ℓ)).zip s).filterMap fun p =>
    if pos p.1 < ℓ' then some p.2 else none

private theorem zip_filterMap {R Z : Nat} (pos : Fin R → Nat) (z : Fin R → Fin Z) (ℓ' : Nat) : ∀ l : List (Fin R),
    ((l.zip (l.map z)).filterMap fun p => if pos p.1 < ℓ' then some p.2 else none) =
      (l.filter fun i => decide (pos i < ℓ')).map z
  | [] => rfl
  | i :: l => by
    have := zip_filterMap pos z ℓ' l
    by_cases h : pos i < ℓ' <;> simp [h,this]

theorem restrict_seen {R Z : Nat} (pos : Fin R → Nat) (z : Fin R → Fin Z) (ℓ ℓ' : Nat) (le : ℓ' ≤ ℓ) :
    restrict pos ℓ (seen pos z ℓ) ℓ' = seen pos z ℓ' := by
  unfold restrict seen
  rw [zip_filterMap,List.filter_filter]
  congr 2
  funext i
  by_cases h : pos i < ℓ' <;> simp [h] <;> omega

section
variable {m R Z Q D k Load space b J : Nat}
variable (dev : Device m R Z Q D k Load space b) (sd : Fin J → Option (Fin Z)) (sl : (Fin m → Fin Q) → Fin J → Fin m) (dg : Fin J → Fin D)
  (H0 : Fin Z × Fin Q → Fin D) (pos : Fin R → Nat)

/-- The earlier read a seed is a seed of, the first, if any. -/
def earlierAt (c : Fin Z × Fin Q) : Option (Fin J) := (List.finRange J).find? fun j => sd j == some c.1

def earlierCall (c : Fin Z × Fin Q) : Option (Fin J × Fin Q) := (earlierAt sd c).map fun j => (j,c.2)

/-- The run's H at an earlier read's seed, from the bit "the word is that read's encoding". -/
def earlierAnswer (c : Fin Z × Fin Q) (bit : Fin (2^b)) : Hashed R Z Q × Fin D :=
  ((none,c),match earlierAt sd c with
    | some j => if bit.val = 1 then dg j else H0 c
    | none => H0 c)

private theorem new_lt {J Q Load : Nat} (e : Fin J × Fin Q) : Load + (e.1.val * Q + e.2.val) < Load + J*Q := by
  have h1 : e.1.val * Q + e.2.val < (e.1.val + 1) * Q := by rw [Nat.succ_mul]; have := e.2.isLt; omega
  have h2 : (e.1.val + 1) * Q ≤ J * Q := Nat.mul_le_mul_right Q e.1.isLt
  omega

/-- The load that tells whether word w is the encoding of earlier read j. -/
def newLoad (e : Fin J × Fin Q) : Fin (Load + J*Q) := ⟨Load + (e.1.val * Q + e.2.val),new_lt e⟩

def liftCall : Fin Load ⊕ (Fin m × Fin k) ⊕ (Fin m × Fin Q) → Fin (Load + J*Q) ⊕ (Fin m × Fin k) ⊕ (Fin m × Fin Q)
  | .inl i => .inl ⟨i.val,Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)⟩
  | .inr c => .inr c

def bitOf (t : Bool) : Fin (2^b) := if t then ⟨1 % 2^b,Nat.mod_lt _ (Nat.pow_pos (by decide))⟩ else ⟨0,Nat.pow_pos (by decide)⟩

/-- **The device that loads instead.** It holds what `dev` holds and takes as many steps; it runs
    `dev`'s steps, but where `dev` calls H at the seed of an earlier read j and a word w, it makes the
    load that tells whether w is the word of j's slot, and rebuilds the run's H there: j's digest if
    it is, H0 if not. One more value of `Load` for each (earlier read, word). -/
def Device.charged : Device m R Z Q D k (Load + J*Q) space b where
  held := dev.held
  load M i := if h : i.val < Load then dev.load M ⟨i.val,h⟩ else
    bitOf (decide (((i.val - Load) % Q) = (M (sl M ⟨(i.val - Load) / Q,
      (Nat.div_lt_iff_lt_mul (Nat.pos_of_ne_zero fun h0 => by subst h0; simp at h)).mpr
        (by have := i.isLt; omega)⟩)).val))
  part := dev.part
  next kv g' s := simNext (fun x => (decodeOf x).isSome) (earlierCall sd) (earlierAnswer sd dg H0) ⟨0,Nat.pow_pos (by decide)⟩
    (fun x h => ((((decodeOf x).get h).1.val,((decodeOf x).get h).2),0)) liftCall (fun e => .inl (newLoad e))
    (dev.next kv) (restrict pos) g' s
  steps := dev.steps
  prior := dev.prior
  opens := dev.opens
  away := dev.away

private theorem count_or_disj {A : Type} (p q : A → Bool) (dis : ∀ a, p a = true → q a = false) :
    ∀ l : List A, l.countP (fun a => p a || q a) = l.countP p + l.countP q
  | [] => rfl
  | a :: l => by
    have := count_or_disj p q dis l
    simp only [List.countP_cons,this]
    cases hp : p a
    · cases q a <;> simp <;> omega
    · simp [dis a hp]; omega

/-- The step of `dev` as `charged` takes it. -/
def chargedStep : Asked Load m k Z Q → Asked (Load + J*Q) m k Z Q :=
  tr (earlierCall sd) liftCall (fun e => .inl (newLoad e))

/-- `dev` calls H at an earlier read's seed. -/
def isEarlier : Asked Load m k Z Q → Bool
  | .inr (.inl c) => (earlierCall sd c).isSome
  | _ => false

theorem chargedStep_counts (a : Asked Load m k Z Q) :
    isLoad (chargedStep (k := k) sd a) = (isLoad a || isEarlier sd a) ∧ isForward (chargedStep (k := k) sd a) = isForward a := by
  rcases a with x | c | w
  · rcases x with i | c | c <;> exact ⟨rfl,rfl⟩
  · simp only [chargedStep,tr,isEarlier]
    cases earlierCall sd c <;> exact ⟨rfl,rfl⟩
  · exact ⟨rfl,rfl⟩

end

section
variable {N n R Z Q D k Load space b J : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (sd : Fin J → Option (Fin Z)) (sl : (Fin (N*n) → Fin Q) → Fin J → Fin (N*n)) (dg : Fin J → Fin D)
  (H0 : Fin Z × Fin Q → Fin D) (z : Fin R → Fin Z) (events : List Event) (slots : 0 < N*n)

/-- H of a pass whose device is answered at the seeds `sd` of earlier reads by the run's H: their
    digest `dg` at the word of their slot `sl`, H0 at any other word; elsewhere by H0. -/
def hashEarlier (x : Oracles (N*n) Q R D) : List Nat → Fin Z × Fin Q → Hashed R Z Q × Fin D :=
  withExtra (earlierCall sd) (earlierAnswer sd dg H0)
    (fun e => (dev.charged sd sl dg H0 (posOf events)).tells x.1 (.inl (newLoad e)))
    (hashAt (posOf events) (slotOf events slots) x z H0)

/-- What `dev` has after its steps when answered at earlier reads' seeds by the run's H. -/
def Device.endsEarlier (x : Oracles (N*n) Q R D) : Had (2^b) R Z Q D :=
  play (fun g => dev.next (dev.held x.1) g (seen (posOf events) z g.sent.length)) (dev.tells x.1)
    (hashEarlier dev sd sl dg H0 z events slots x) (dev.decs events x.1) dev.steps {}

def callsEarlier (x : Oracles (N*n) Q R D) : List (Asked Load (N*n) k Z Q) :=
  calls (fun g => dev.next (dev.held x.1) g (seen (posOf events) z g.sent.length)) (dev.tells x.1)
    (hashEarlier dev sd sl dg H0 z events slots x) (dev.decs events x.1) dev.steps {}

/-- **H at an earlier read's seed is a load.** The device `charged`, of `dev`'s `held`, `steps` and
    `opens`, answered by H0 at earlier reads' seeds as the count answers every device, puts out the
    words `dev` puts out when answered there by the run's H, gets the same decode answers, makes the
    same forward calls, and loads as often as `dev` loads and calls H at an earlier read's seed.
    ONE execution; no assumption. -/
theorem charged_run (x : Oracles (N*n) Q R D) :
    let F := (dev.charged sd sl dg H0 (posOf events)).ends z H0 events slots x
    F.sent = (dev.endsEarlier sd sl dg H0 z events slots x).sent ∧
    F.decoded = (dev.endsEarlier sd sl dg H0 z events slots x).decoded ∧
    (deviceCalls (dev.charged sd sl dg H0 (posOf events)) z H0 events slots x).countP isLoad =
      (callsEarlier dev sd sl dg H0 z events slots x).countP isLoad +
        (callsEarlier dev sd sl dg H0 z events slots x).countP (isEarlier sd) ∧
    (deviceCalls (dev.charged sd sl dg H0 (posOf events)) z H0 events slots x).countP isForward =
      (callsEarlier dev sd sl dg H0 z events slots x).countP isForward := by
  have := simulate (fun x => (decodeOf x).isSome) (earlierCall sd) (earlierAnswer sd dg H0) ⟨0,Nat.pow_pos (by decide)⟩
    (fun x h => ((((decodeOf x).get h).1.val,((decodeOf x).get h).2),0)) liftCall (fun e => .inl (newLoad e))
    (dev.next (dev.held x.1)) (restrict (posOf events)) (seen (posOf events) z) (dev.tells x.1)
    ((dev.charged sd sl dg H0 (posOf events)).tells x.1)
    (fun e => (dev.charged sd sl dg H0 (posOf events)).tells x.1 (.inl (newLoad e)))
    (hashAt (posOf events) (slotOf events slots) x z H0) (dev.decs events x.1)
    ((dev.charged sd sl dg H0 (posOf events)).decs events x.1)
    (fun ℓ ℓ' le => restrict_seen _ z ℓ ℓ' le)
    (fun c => by
      rcases c with i | c
      · simp [Device.tells,Device.charged,liftCall]
      · rfl)
    (fun _ => rfl)
    (fun sent c => by
      rcases c with i | c
      · rfl
      · rcases c with c | c
        · rfl
        · simp [Device.decs,decAt,liftCall,Device.decodes,Device.dataWord,Device.charged,decodeOf])
    (fun _ _ => rfl)
    (fun sent c => by simp [Device.decs,decAt])
    dev.steps {} {} (sim_empty ..)
  obtain ⟨⟨_,sent,dec⟩,cl⟩ := this
  refine ⟨sent,dec,?_,?_⟩
  · unfold deviceCalls callsEarlier
    erw [cl]
    rw [List.countP_map]
    refine (List.countP_congr fun a _ => ?_).trans (count_or_disj _ _ (fun a l => ?_) _)
    · have := (chargedStep_counts (k := k) sd a).1
      simp only [chargedStep] at this
      rw [Function.comp_apply,this]
    · rcases a with (_ | _ | _) | _ | _ <;> simp_all [isLoad,isEarlier]
  · unfold deviceCalls callsEarlier
    erw [cl]
    rw [List.countP_map]
    exact List.countP_congr fun a _ => by
      have := (chargedStep_counts (k := k) sd a).2
      simp only [chargedStep] at this
      rw [Function.comp_apply,this]

/-- **At an earlier read's seed, the run's H.** Where `dev` calls H at the seed of earlier read j (the
    first with it) and a word, it is answered with j's digest if the word is that of j's slot, and
    H0 if not: from `charged`'s load, one bit. ONE execution; b > 0. -/
theorem charged_answer (pos : 0 < b) (x : Oracles (N*n) Q R D) (sent : List Nat) (c : Fin Z × Fin Q) {j : Fin J}
    (at_ : earlierAt sd c = some j) :
    hashEarlier dev sd sl dg H0 z events slots x sent c = ((none,c),if c.2 = x.1 (sl x.1 j) then dg j else H0 c) := by
  have q0 : 0 < Q := Nat.lt_of_le_of_lt (Nat.zero_le _) c.2.isLt
  have div : (j.val * Q + c.2.val) / Q = j.val := by
    rw [Nat.add_comm,Nat.add_mul_div_right _ _ q0,Nat.div_eq_of_lt c.2.isLt,Nat.zero_add]
  have md : (j.val * Q + c.2.val) % Q = c.2.val := by
    rw [Nat.add_comm,Nat.add_mul_mod_self_right,Nat.mod_eq_of_lt c.2.isLt]
  have one : 1 % 2^b = 1 := Nat.mod_eq_of_lt (Nat.one_lt_two_pow (Nat.pos_iff_ne_zero.mp pos))
  simp only [hashEarlier,withExtra,earlierCall,at_,Option.map_some,earlierAnswer,Device.tells,Device.charged,newLoad,
    Sum.elim_inl,Nat.add_sub_cancel_left,Nat.not_lt.mpr (Nat.le_add_right Load _),↓reduceDIte,div,md]
  by_cases hw : c.2 = x.1 (sl x.1 j)
  · have : c.2.val = (x.1 (sl x.1 ⟨j.val,by omega⟩)).val := by rw [hw]
    simp [hw,bitOf,one]
  · have : ¬ c.2.val = (x.1 (sl x.1 ⟨j.val,by omega⟩)).val := fun h => hw (Fin.ext h)
    simp [hw,this,bitOf]

end

end Verity.ForcedReads
