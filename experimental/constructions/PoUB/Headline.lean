import constructions.PoUB.Sound
import constructions.PoUB.Count

/-! The headline: a COUNT over the attester's coins, for any ONE strategy. The runs that are accepted
    while more than a share a/b of the session's receipts are wrong are at most a share num/den of
    all, where num/den is what the sampler leaves to a window with more than a/b wrong.

    A receipt is shown when, at some value of its window's closing coin, the strategy's window
    passes and samples it: the strategy then exhibits data on the store's root whose receipt is on
    the root it sent before the coin (`window_holds`). A receipt is wrong when it is shown at no value.
    Whether it is shown does not read the closing coin, by construction, or any later coin, since
    the run before a coin is fixed without it. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Verity.Security Rounds Rounds.Execution

/-- The attester's coins as a sequence: coin j is its j-th entry. -/
def coinsOf (v : List Nat) : Nat → Nat := fun j => v.getD j 0

/-- Window t of a strategy's run. -/
def windowOf (S : Scheme) (D : Session) (σ : Strategy) (v : List Nat) (t : Nat) : Window :=
  window D (words S D σ (coinsOf v)) t

/-- The receipts of window t of a run: those of the roots the strategy sent. -/
def receiptsOf (S : Scheme) (D : Session) (σ : Strategy) (v : List Nat) (t : Nat) : Nat :=
  size D t (windowOf S D σ v t).roots.length

/-- **Receipt u of window t is shown**: at some value c of the window's closing coin (coin 2t + 2),
    the rest of the coins as they are, the strategy's window passes and its sample holds u. -/
def Shown (S : Scheme) (D : Session) (σ : Strategy) (C : List Nat) (v : List Nat) (t u : Nat) : Prop :=
  ∃ c ∈ C, windowOk S D t (windowOf S D σ (v.set (2*t+2) c) t) = true ∧
    u ∈ sampled S D t (windowOf S D σ (v.set (2*t+2) c) t)

/-- The wrong receipts of window t of a run: those shown at no value of the closing coin. -/
noncomputable def wrong (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)) (v : List Nat)
    (t : Nat) : Nat :=
  hits (List.range (receiptsOf S D σ v t)) fun u => ¬Shown S D σ (Cs.getD (2*t+2) []) v t u

/-- **The sampler is fair on the coins C**, the property of the sampler the headline rests on:
    whatever set holds more than a/b of a window's U receipts, U at most the cap, the coins of C
    whose sample misses the set are at most num/den of C. The set holds every number from U on: a
    sample outside the window opens nothing, so a sampler that fails may answer one (`shown_lt`). -/
def Fair (S : Scheme) (D : Session) (C : List Nat) (a b num den : Nat) : Prop :=
  ∀ U ≤ D.cap, ∀ bad : Nat → Prop, (∀ u, U ≤ u → bad u) → a * U < b * hits (List.range U) bad →
    hits C (fun c => ∀ u ∈ S.sample (read S c) U D.samples, ¬bad u) * den ≤ num * C.length

theorem coinsOf_set_ne (v : List Nat) {j k : Nat} (c : Nat) (ne : j ≠ k) :
    coinsOf (v.set k c) j = coinsOf v j := by
  simp [coinsOf,List.getD_eq_getElem?_getD,List.getElem?_set_ne (Ne.symm ne)]

/-- A message before coin k is the same whatever coin k is. -/
theorem words_set (S : Scheme) (D : Session) (σ : Strategy) (v : List Nat) (k c i : Nat) (lt : i + 1 < 2 * k) :
    (words S D σ (coinsOf (v.set k c))).getD i [] = (words S D σ (coinsOf v)).getD i [] :=
  words_fixed S D σ _ _ i fun j le => coinsOf_set_ne v c (by omega)

theorem window_fixed (D : Session) (ms ms' : List (List Nat)) (t : Nat)
    (same : ∀ i, i ≤ 4 * t + 4 → ms.getD i [] = ms'.getD i []) : window D ms t = window D ms' t := by
  simp only [window,challengeIx,rootsIx,closingIx,openingsIx]
  rw [same _ (by omega),same (4 * (t-1) + 1) (by omega),same (4 * t + 1) (by omega),same (4 * t + 3) (by omega),
    same (4 * t + 4) (Nat.le_refl _)]

/-- An earlier window is the same whatever a later window's closing coin is. -/
theorem windowOf_set (S : Scheme) (D : Session) (σ : Strategy) (v : List Nat) (c : Nat) {s t : Nat} (lt : s < t) :
    windowOf S D σ (v.set (2*t+2) c) s = windowOf S D σ v s :=
  window_fixed D _ _ s fun i le => words_set S D σ v _ c i (by omega)

/-- A window's roots are the same whatever its closing coin is. -/
theorem roots_set (S : Scheme) (D : Session) (σ : Strategy) (v : List Nat) (c : Nat) {s t : Nat} (le : s ≤ t) :
    (windowOf S D σ (v.set (2*t+2) c) s).roots = (windowOf S D σ v s).roots :=
  words_set S D σ v _ c (4 * s + 1) (by omega)

theorem shown_set (S : Scheme) (D : Session) (σ : Strategy) (C : List Nat) (v : List Nat) (c : Nat) {s t : Nat}
    (le : s ≤ t) (u : Nat) : Shown S D σ C (v.set (2*t+2) c) s u = Shown S D σ C v s u := by
  have same : ∀ c', windowOf S D σ ((v.set (2*t+2) c).set (2*s+2) c') s = windowOf S D σ (v.set (2*s+2) c') s := by
    intro c'
    rcases Nat.lt_or_eq_of_le le with lt | rfl
    · rw [List.set_comm _ _ (by omega)]
      exact windowOf_set S D σ _ c lt
    · rw [List.set_set]
  unfold Shown
  refine congrArg Exists (funext fun c' => ?_)
  rw [same c']

theorem wrong_set (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)) (v : List Nat) (c : Nat)
    {s t : Nat} (le : s ≤ t) : receiptsOf S D σ (v.set (2*t+2) c) s = receiptsOf S D σ v s ∧
      wrong S D σ Cs (v.set (2*t+2) c) s = wrong S D σ Cs v s := by
  have r : receiptsOf S D σ (v.set (2*t+2) c) s = receiptsOf S D σ v s := by
    unfold receiptsOf; rw [roots_set S D σ v c le]
  refine ⟨r,?_⟩
  unfold wrong
  rw [r]
  refine congrArg (hits _) (funext fun u => ?_)
  rw [shown_set S D σ _ v c le]

theorem place_lt : ∀ (ns : List Nat) (u : Nat) {x : Nat × Nat}, place ns u = some x → u < ns.sum
  | [], _, _, h => by simp [place] at h
  | n :: ns, u, _, h => by
    simp only [place] at h
    rw [List.sum_cons]
    split at h
    · omega
    · obtain ⟨y,eq,-⟩ := Option.map_eq_some_iff.mp h
      have := place_lt ns (u - n) eq
      omega

/-- A receipt that is shown is one of the window's. -/
theorem shown_lt {S : Scheme} {D : Session} {σ : Strategy} {C : List Nat} {v : List Nat} {t u : Nat}
    (h : Shown S D σ C v t u) : u < receiptsOf S D σ v t := by
  obtain ⟨c,-,ok,mem⟩ := h
  obtain ⟨r,-,eq,-⟩ := (window_holds ok).2.2 u mem
  unfold receiptAt at eq
  obtain ⟨x,at_,-⟩ := Option.bind_eq_some_iff.mp eq
  have := place_lt _ _ at_
  rwa [roots_set S D σ v c (Nat.le_refl t)] at this

private theorem sums (a b : Nat) (f g : Nat → Nat) : ∀ l : List Nat, (∀ t ∈ l, b * g t ≤ a * f t) →
    b * (l.map g).sum ≤ a * (l.map f).sum
  | [], _ => by simp
  | t :: l, each => by
    have x := each t List.mem_cons_self
    have y := sums a b f g l fun s m => each s (List.mem_cons_of_mem _ m)
    simp only [List.map_cons,List.sum_cons,Nat.mul_add]
    exact Nat.add_le_add x y

/-- **The headline.** COUNT over the attester's coins, every sequence with coin j from `Cs[j]`, for
    any ONE strategy and any sizes of windows up to the cap. If the sampler is fair on each window's
    closing coins (more than a/b of a window wrong is missed by at most num/den of the coins), then
    the runs that are accepted while more than a/b of all the session's receipts are wrong are at
    most num/den of the runs. The error is paid once for the session, at the first window with more
    than a/b of its receipts wrong. Hypothesis: `Fair`, of the sampler; nothing else. -/
theorem headline (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)) (a b num den : Nat)
    (long : Cs.length = 2 * D.windows + 1)
    (fair : ∀ t < D.windows, Fair S D (Cs.getD (2*t+2) []) a b num den) :
    hits (vectors Cs) (fun v => verdict S D σ (coinsOf v) = some [true] ∧
      a * ((List.range D.windows).map (receiptsOf S D σ v)).sum <
        b * ((List.range D.windows).map (wrong S D σ Cs v)).sum) * den ≤ num * (vectors Cs).length := by
  let bad : Nat → List Nat → Prop := fun t v => a * receiptsOf S D σ v t < b * wrong S D σ Cs v t
  refine Nat.le_trans (Nat.mul_le_mul_right den (hits.mono _
    (b := fun v => verdict S D σ (coinsOf v) = some [true] ∧ ∃ t < D.windows, bad t v) ?_))
    (first_bad (vectors Cs) _ bad num den D.windows fun t lt => ?_)
  · rintro v ⟨ok,many⟩
    refine ⟨ok,Classical.byContradiction fun no => ?_⟩
    have := sums a b (receiptsOf S D σ v) (wrong S D σ Cs v) (List.range D.windows) fun t mem =>
      Nat.le_of_not_lt fun h => no ⟨t,List.mem_range.mp mem,h⟩
    omega
  · have same : ∀ v c s, s ≤ t → bad s (v.set (2*t+2) c) = bad s v := fun v c s le => by
      show (_ < _) = (_ < _)
      rw [(wrong_set S D σ Cs v c le).1,(wrong_set S D σ Cs v c le).2]
    refine slice num den Cs (2*t+2) (fun v => verdict S D σ (coinsOf v) = some [true])
      (fun v => bad t v ∧ ∀ s < t, ¬bad s v) (by omega) (fun v c => ?_) fun v mem ⟨bt,_⟩ => ?_
    · rw [same v c t (Nat.le_refl t)]
      constructor
      · exact fun ⟨x,y⟩ => ⟨x,fun s lt => same v c s (Nat.le_of_lt lt) ▸ y s lt⟩
      · exact fun ⟨x,y⟩ => ⟨x,fun s lt => same v c s (Nat.le_of_lt lt) ▸ y s lt⟩
    · by_cases some : ∃ c ∈ Cs.getD (2*t+2) [], verdict S D σ (coinsOf (v.set (2*t+2) c)) = some [true]
      · obtain ⟨c₀,-,ok₀⟩ := some
        have cap : receiptsOf S D σ v t ≤ D.cap := by
          have := (window_holds (accepts_window (accepted S D σ _ ok₀).2 lt)).2.1
          rwa [show (window D (words S D σ (coinsOf (v.set (2*t+2) c₀))) t).roots = (windowOf S D σ v t).roots from
            roots_set S D σ v c₀ (Nat.le_refl t)] at this
        refine Nat.le_trans (Nat.mul_le_mul_right den (hits_mem _ _ _ fun c mc ok => ?_))
          (fair t lt _ cap (fun u => ¬Shown S D σ (Cs.getD (2*t+2) []) v t u)
            (fun _ le h => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le (shown_lt h) le)) bt)
        intro u mu
        refine not_not_intro ⟨c,mc,accepts_window (accepted S D σ _ ok).2 lt,?_⟩
        have coin : coinsOf (v.set (2*t+2) c) (2*t+2) = c := by
          have : 2 * t + 2 < v.length := by rw [length_of_mem_vectors Cs v mem]; omega
          simp [coinsOf,List.getD_eq_getElem?_getD,this]
        unfold sampled windowOf
        rw [closing_coin S D σ _ ok lt,coin]
        rw [show (window D (words S D σ (coinsOf (v.set (2*t+2) c))) t).roots = (windowOf S D σ v t).roots from
          roots_set S D σ v c (Nat.le_refl t)]
        exact mu
      · rw [hits_none _ _ fun c m ok => some ⟨c,m,ok⟩]
        simp

end Constructions.PoUB
