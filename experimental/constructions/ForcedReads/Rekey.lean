import constructions.ForcedReads.Joined

/-! Two passes across a re-key: every block read, the blocks of a set re-keyed, and those read again.

    The memory of the execution is the n encodings of pass one and the m new encodings of the re-keyed
    blocks. One device runs through both passes: `seen` is what it holds when pass one starts, and it
    keeps everything it learns after. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS Ideal

/-- The events: a pass over n blocks, then m blocks re-keyed (the j-th is block `R j`) and read. -/
def rekeyEvents (n m : Nat) (R : Nat → Nat) : List Event :=
  passEvents n ++ ((List.range m).map (fun j => Event.rekey (R j)) ++ (List.range m).map fun _ => Event.read)

/-- The block of a read: read i < n is of block i, read n + j of the j-th re-keyed block. -/
def blockOf (n : Nat) (R : Nat → Nat) (r : Nat) : Nat := if r < n then r else R (r - n)

/-- The verifier's coins: keys, pass one's seeds, the new keys, pass two's seeds, the sample coin. -/
def rekeyCoins (n m coin i : Nat) : Nat :=
  if i < n then i else if i < 2*n then i - n else if i < 2*n + m then i - n
  else if i < 2*n + 2*m then i - n - m else coin

theorem lookup_rekeyed {A : Type} (g : Nat → Nat) (f : Nat → A) (rest : List (Nat × A)) : ∀ (m i : Nat), i < m →
    (∀ a b, a < m → b < m → g a = g b → a = b) →
    (((List.range m).reverse.map fun j => (g j,f j)) ++ rest).lookup (g i) = some (f i)
  | m+1, i, lt, inj => by
    rw [List.range_succ,List.reverse_append]
    show ((g m,f m) :: (((List.range m).reverse.map fun j => (g j,f j)) ++ rest)).lookup (g i) = _
    rw [List.lookup_cons]
    by_cases e : i = m
    · subst e; simp
    · rw [show (g i == g m) = false by simpa using fun h => e (inj i m lt (by omega) h)]
      exact lookup_rekeyed g f rest m i (by omega) fun a b la lb => inj a b (by omega) (by omega)

theorem view_rekeys (R κ : Nat → Nat) (es : List Event) (rest : List (List Nat)) : ∀ (l : List Nat) (v0 : View),
    view (l.map (fun j => Event.rekey (R j)) ++ es) (l.flatMap (fun j => [[κ j]]) ++ rest) v0 =
      view es rest {v0 with keys := l.reverse.map (fun j => (R j,κ j)) ++ v0.keys}
  | [], v0 => rfl
  | j :: l, v0 => by
    simp only [List.map_cons,List.flatMap_cons,List.cons_append,List.nil_append,view]
    rw [view_rekeys R κ es rest l]
    simp

/-- The check on the two passes' messages is the check of the openings against their n + m reads. -/
theorem accepts_rekey (S : Scheme) (c d R : Nat → Nat) (n m coin : Nat) (ws : List Nat)
    (inside : ∀ j, j < m → R j < n) (inj : ∀ a b, a < m → b < m → R a = R b → a = b) :
    accepts S (rekeyEvents n m R) ((List.range n).flatMap (fun j => [[c j],[j]]) ++
      (List.range n).flatMap (fun i => [[i],[i],[d i]]) ++ (List.range m).flatMap (fun j => [[n + j]]) ++
      (List.range m).flatMap (fun j => [[R j],[n + j],[d (n + j)]]) ++ [[coin],ws]) =
      opened S ((List.range (n + m)).map fun r => ⟨blockOf n R r,c (blockOf n R r),r,r,d r⟩)
        (S.sample coin (n + m)) ws := by
  have one := view_reads (fun i => i) c (fun i => i) (fun i => i) d
    ((List.range m).map (fun j => Event.rekey (R j)) ++ (List.range m).map fun _ => Event.read)
    ((List.range m).flatMap (fun j => [[n + j]]) ++
      ((List.range m).flatMap (fun j => [[R j],[n + j],[d (n + j)]]) ++ [[coin],ws])) (List.range n)
    {data := (List.range n).reverse.map fun j => (j,c j), keys := (List.range n).reverse.map fun j => (j,j)}
    fun i mem => ⟨lookup_range c n i (List.mem_range.mp mem),lookup_range (fun j => j) n i (List.mem_range.mp mem)⟩
  have two := view_reads R (fun j => c (R j)) (fun j => n + j) (fun j => n + j) (fun j => d (n + j)) []
    [[coin],ws] (List.range m)
    {data := (List.range n).reverse.map fun j => (j,c j),
     keys := (List.range m).reverse.map (fun j => (R j,n + j)) ++ (List.range n).reverse.map fun j => (j,j),
     reads := (List.range n).map fun i => ⟨i,c i,i,i,d i⟩}
    fun j mem => ⟨lookup_range c n (R j) (inside j (List.mem_range.mp mem)),
      lookup_rekeyed R (fun j => n + j) _ m j (List.mem_range.mp mem) inj⟩
  have reads : ((List.range n).map fun i => (⟨i,c i,i,i,d i⟩ : Read)) ++
      (List.range m).map (fun j => ⟨R j,c (R j),n + j,n + j,d (n + j)⟩) =
      (List.range (n + m)).map fun r => ⟨blockOf n R r,c (blockOf n R r),r,r,d r⟩ := by
    rw [List.range_add,List.map_append,List.map_map]
    congr 1
    · exact List.map_congr_left fun i mem => by simp [blockOf,List.mem_range.mp mem]
    · exact List.map_congr_left fun j _ => by simp [blockOf,show ¬ n + j < n by omega]
  simp only [List.append_nil,List.nil_append] at one two
  unfold accepts rekeyEvents passEvents
  simp only [List.append_assoc]
  rw [view_writes,List.append_nil,List.append_nil,one,view_rekeys,two,reads]
  simp [view]

section
variable {n m Q D k Load space b : Nat}
variable (seen : (Fin (n+m) → Fin Q) → Fin (2^space)) (load : (Fin (n+m) → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin (n+m) × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin (n+m) × Fin Q) D → Asked Load (n+m) k Q)
  (out : Fin (2^space) → Had (2^b) (Fin (n+m) × Fin Q) D → Fin (n+m) → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass (n+m) Q D → Nat → List Nat) (samples : Nat)
  (R : Nat → Nat) (C O : Nat)

/-- The device's next message across the two passes: as in one pass; then, after the new keys, for the
    j-th re-keyed block its index and, after the seed, the device's digest; then any words. -/
def rekeyAnswer (w : Pass (n+m) Q D) (ms : List (List Nat)) : List Nat :=
  if ms.length < 2*n then [commit (data (ms.length/2)) (salt (ms.length/2))]
  else if ms.length < 5*n then
    if (ms.length - 2*n) % 3 = 0 then [(ms.length - 2*n)/3] else [sent seen load part H0 ask out t w ((ms.length - 2*n)/3)]
  else if ms.length < 5*n + 4*m then
    if (ms.length - 5*n - m) % 3 = 0 then [R ((ms.length - 5*n - m)/3)]
    else [sent seen load part H0 ask out t w (n + (ms.length - 5*n - m)/3)]
  else (reveal w ((ms.getLast?.bind List.head?).getD 0)).map (· % 2^O)

/-- The messages of the induced strategy's run. -/
def rekeyScript (w : Pass (n+m) Q D) (coin : Nat) : List (List Nat) :=
  (List.range n).flatMap (fun j => [[commit (data j) (salt j)],[j]]) ++
    (List.range n).flatMap (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) ++
    (List.range m).flatMap (fun j => [[n + j]]) ++
    (List.range m).flatMap (fun j => [[R j],[n + j],[sent seen load part H0 ask out t w (n + j)]]) ++
    [[coin],(reveal w coin).map (· % 2^O)]

private theorem wturns_rekey (W : Widths) : wturns W (rekeyEvents n m R) =
    ((List.range n).flatMap fun _ => [(true,W.commitment),(false,W.key)]) ++
    ((List.range n).flatMap fun _ => [(true,W.index),(false,W.seed),(true,W.digest)]) ++
    ((List.range m).flatMap fun _ => [(false,W.key)]) ++
    ((List.range m).flatMap fun _ => [(true,W.index),(false,W.seed),(true,W.digest)]) ++
    [(false,W.coin),(true,W.opening)] := by
  simp [wturns,rekeyEvents,passEvents,List.flatMap_append,List.flatMap_map,Event.turns,Event.widths]

theorem follows_rekey (w : Pass (n+m) Q D) (coin N : Nat) (coins : coin < N) (inside : ∀ j, j < m → R j < n) :
    Follows (rekeyAnswer seen load part H0 ask out t data salt (cut C commit) reveal R O w) (rekeyCoins n m coin) [] 0
      (wturns (wire (n+m) D C O N) (rekeyEvents n m R))
      (rekeyScript seen load part H0 ask out t data salt (cut C commit) reveal R O w coin) := by
  have lenW := length_rounds (fun j => [[cut C commit (data j) (salt j)],[j]]) 2 (fun _ => rfl)
  have lenR := length_rounds (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) 3 (fun _ => rfl)
  have lenK := length_rounds (fun j => [[n + j]]) 1 (fun _ => rfl)
  have lenS := length_rounds (fun j => [[R j],[n + j],[sent seen load part H0 ask out t w (n + j)]]) 3 (fun _ => rfl)
  have wC : ∀ B s, Wire (bits (2^C)) [cut C commit B s] := fun B s => fits_cut C [commit B s]
  have wD := fits_sent seen load part H0 ask out t w
  have wI : ∀ i, i < n + m → Wire (bits (n+m)) [i] := fun i lt => fits_bits lt
  rw [wturns_rekey,rekeyScript]
  refine ((((Follows.loop _ _ _ _ n fun i lt => ?_).append (Follows.loop _ _ _ _ n fun i lt => ?_)).append
    (Follows.loop _ _ _ _ m fun j lt => ?_)).append (Follows.loop _ _ _ _ m fun j lt => ?_)).append ?_
  · have e : 2 * i / 2 = i := by omega
    simp [Follows,rekeyAnswer,lenW,rekeyCoins,lt,Nat.mul_comm i 2,e,show 2*i < 2*n by omega,
      coinsIn_cons,coinsIn_nil,wire,wC,wI i (by omega)]
  · simp [Follows,rekeyAnswer,lenW,lenR,rekeyCoins,count_rounds,coinsIn_cons,coinsIn_nil,wire,wD,
      wI i (by omega)]
    simp [show ¬ n*2 + i*3 < 2*n by omega,show n*2 + i*3 < 5*n by omega,
      show (n*2 + i*3 - 2*n) % 3 = 0 by omega,show (n*2 + i*3 - 2*n)/3 = i by omega,
      show ¬ n + i < n by omega,show n + i < 2*n by omega,show ¬ n*2 + (i*3 + 2) < 2*n by omega,
      show n*2 + (i*3 + 2) < 5*n by omega,show ¬ (n*2 + (i*3 + 2) - 2*n) % 3 = 0 by omega,
      show (n*2 + (i*3 + 2) - 2*n)/3 = i by omega]
  · simp [Follows,rekeyCoins,count_rounds,coinsIn_cons,coinsIn_nil,coinsIn_append,wire,wI (n + j) (by omega)]
    simp [show ¬ n + n + j < n by omega,show ¬ n + n + j < 2*n by omega,show n + n + j < 2*n + m by omega,
      show n + n + j - n = n + j by omega]
  · simp [Follows,rekeyAnswer,lenW,lenR,lenK,lenS,rekeyCoins,count_rounds,coinsIn_cons,coinsIn_nil,coinsIn_append,
      wire,wD,wI (n + j) (by omega),wI (R j) (by have := inside j lt; omega)]
    simp [show ¬ n*2 + (n*3 + (m + j*3)) < 2*n by omega,show ¬ n*2 + (n*3 + (m + j*3)) < 5*n by omega,
      show n*2 + (n*3 + (m + j*3)) < 5*n + 4*m by omega,
      show (n*2 + (n*3 + (m + j*3)) - 5*n - m) % 3 = 0 by omega,
      show (n*2 + (n*3 + (m + j*3)) - 5*n - m)/3 = j by omega,
      show ¬ n + (n + m) + j < n by omega,show ¬ n + (n + m) + j < 2*n by omega,
      show ¬ n + (n + m) + j < 2*n + m by omega,show n + (n + m) + j < 2*n + 2*m by omega,
      show n + (n + m) + j - n - m = n + j by omega,
      show ¬ n*2 + (n*3 + (m + (j*3 + 2))) < 2*n by omega,show ¬ n*2 + (n*3 + (m + (j*3 + 2))) < 5*n by omega,
      show n*2 + (n*3 + (m + (j*3 + 2))) < 5*n + 4*m by omega,
      show ¬ (n*2 + (n*3 + (m + (j*3 + 2))) - 5*n - m) % 3 = 0 by omega,
      show (n*2 + (n*3 + (m + (j*3 + 2))) - 5*n - m)/3 = j by omega]
  · simp [Follows,rekeyAnswer,lenW,lenR,lenK,lenS,rekeyCoins,count_rounds,coinsIn_cons,coinsIn_nil,coinsIn_append,
      wire,fits_bits coins,fits_cut]
    simp [show ¬ n + (n + (m + m)) < n by omega,show ¬ n + (n + (m + m)) < 2*n by omega,
      show ¬ n + (n + (m + m)) < 2*n + m by omega,show ¬ n + (n + (m + m)) < 2*n + 2*m by omega,
      show ¬ n*2 + (n*3 + (m + (m*3 + 1))) < 2*n by omega,show ¬ n*2 + (n*3 + (m + (m*3 + 1))) < 5*n by omega,
      show ¬ n*2 + (n*3 + (m + (m*3 + 1))) < 5*n + 4*m by omega]

/-- **The headline's `accept` across a re-key**: the run of Core's graph for the two passes' events
    against the strategy the device induces is accepted, and the words opened hold no collision. The
    widths are `wire`'s for n + m reads. -/
def rekeyPasses (x : Pass (n+m) Q D × Nat) : Bool :=
  decide (verdict (schemeOf H0 data (cut C commit) samples (blockOf n R) (wire (n+m) D C O ((n+m)^samples)) x.1)
      (rekeyEvents n m R)
      (scripted (widths (wire (n+m) D C O ((n+m)^samples)) (rekeyEvents n m R))
        (rekeyAnswer seen load part H0 ask out t data salt (cut C commit) reveal R O x.1))
      (rekeyCoins n m x.2) = some [true]) &&
    !collides data salt (cut C commit) (blockOf n R) (n+m) ((reveal x.1 x.2).map (· % 2^O))

/-- **The join across a re-key.** ONE execution with its coin below (n+m)^samples; the break returned
    is the collision. `inside` and `inj` are of the declared events: the re-keyed blocks are distinct
    blocks of the n. -/
theorem rekey_join (inside : ∀ j, j < m → R j < n)
    (inj : ∀ a b, a < m → b < m → R a = R b → a = b) (x : Pass (n+m) Q D × Nat) (below : x.2 < (n+m)^samples)
    (ok : rekeyPasses seen load part H0 ask out t data salt commit reveal samples R C O x = true) (i : Fin (n+m))
    (mem : i.val ∈ uniform samples x.2 (n+m)) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true := by
  simp only [rekeyPasses,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have acc := scripted_accepted _ _ _ _ _ (follows_rekey seen load part H0 ask out t data salt commit reveal R C O
    x.1 x.2 ((n+m)^samples) below inside) run
  rw [rekeyScript,accepts_rekey _ (fun j => cut C commit (data j) (salt j)) _ R n m _ _ inside inj] at acc
  exact join_opened seen load part H0 ask out t data salt (cut C commit) samples (blockOf n R) _ x.1 x.2 _ acc free i mem

/-- **Two passes across a re-key force the old and the new encodings' traffic.** A COUNT over
    executions x = ((E, v), coin): E a memory of the family of n + m encodings (the n blocks' under their
    first keys, then the m re-keyed blocks' under their new keys), v the digests at the n + m reads'
    fresh seeds, the sample coin below (n+m)^samples, drawn after both passes over all n + m
    reads. Each is one run of Core's graph for `rekeyEvents` against the strategy the device induces.
    The device is one device through both passes: it holds `seen E` when pass one starts (the count
    even lets that depend on the new encodings), makes t calls in all, in any order, and keeps
    everything it has learned; F bounds its forward calls in both passes together. The executions
    accepted with no collision opened, although the bits loaded in both passes are fewer than
    B − space − b·F − (a·(n+m) + c'·e + s), are at most a share
    (1 − (e+1)/(n+m))^samples + (n+m)/D + 2^-s. B is the bits of the old and the new encodings
    together (`whole`): B₁ + B_R, not 2·B₁, because a block that is not re-keyed forces nothing in the
    second pass (the device may keep its encoding), which is why its second read is not among the
    events. Hypotheses as in `headline_joined`; `whole` for the n + m encodings is `keyed_whole` at
    n + m keys (`rekey_whole`): given the data, the new encodings are as free as the old. -/
theorem headline_rekey (stores : List (Fin (n+m) → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat} (F e : Nat)
    (inside : ∀ j, j < m → R j < n) (inj : ∀ a b, a < m → b < m → R a = R b → a = b)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : (n+m)*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables (n+m) D).map (Prod.mk E)).flatMap fun w =>
        (List.range ((n+m)^samples)).map (Prod.mk w)).countP (fun x =>
          rekeyPasses seen load part H0 ask out t data salt commit reveal samples R C O x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*(n+m) + c'*e + s))) * (D * 2^s) ≤
      (((n+m)-(e+1))^samples * (D * 2^s) + (D + (n+m) * 2^s) * (n+m)^samples) * (stores.length * D^(n+m)) :=
  headline seen load part H0 ask out t stores unique samples F e _
    (rekey_join seen load part H0 ask out t data salt commit reveal samples R C O inside inj)
    work word steps whole some pos

end

/-- **After a re-key the family is whole again.** For a codec that is injective in the key at each
    word (one uniform point of each key's permutation) and data that does not vary with the keys, the
    memories of the n first encodings and the m new encodings of the re-keyed blocks, over all
    sequences of n + m keys, are q^n · q^m distinct ones. -/
theorem rekey_whole {n m q : Nat} (encode : Fin q → Fin q → Fin q)
    (keyed : ∀ B σ τ, encode σ B = encode τ B → σ = τ) (data : Fin n → Fin q) (R : Fin m → Fin n) :
    ((tables (n+m) q).map fun κ i => encode (κ i)
        (if h : i.val < n then data ⟨i.val,h⟩ else data (R ⟨i.val - n,by omega⟩))).Nodup ∧
      ((tables (n+m) q).map fun κ i => encode (κ i)
        (if h : i.val < n then data ⟨i.val,h⟩ else data (R ⟨i.val - n,by omega⟩))).length = q^n * q^m := by
  have := keyed_whole encode keyed
    (fun i : Fin (n+m) => if h : i.val < n then data ⟨i.val,h⟩ else data (R ⟨i.val - n,by omega⟩))
  rwa [Nat.pow_add] at this

end Verity.ForcedReads
