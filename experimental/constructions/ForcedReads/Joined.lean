import constructions.ForcedReads.Headline
import constructions.ForcedReads.Scripted

/-! The join: a device of `Pass`, run against one execution's oracles, is a `Strategy` on Core's graph,
    and the headline's `accept` is that strategy's verdict.

    The wire's widths are the least that hold the values (`wire`): an index, a key or a seed below n,
    a digest below D, a sample coin below n^samples; a commitment is C bits and a word opened O bits,
    for any C and O. So every value is in range, whatever the sizes. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS Ideal

/-! The device as a prover of the graph. -/

/-- The events of a pass over n blocks: each block written (committed and keyed), then read once. -/
def passEvents (n : Nat) : List Event := (List.range n).map .write ++ (List.range n).map fun _ => .read

/-- The permutation that exchanges two words. -/
def swap (a b x : Nat) : Nat := if x = a then b else if x = b then a else x

theorem swap_swap (a b x : Nat) : swap a b (swap a b x) = x := by
  unfold swap; repeat' split
  all_goals simp_all

/-- The bits that hold a number below N: the least w ≥ 1 with N ≤ 2^w. -/
def bits (N : Nat) : Nat := (N-1).log2 + 1

theorem le_bits (N : Nat) : N ≤ 2^(bits N) := by
  have := Nat.lt_log2_self (n := N-1)
  unfold bits; omega

/-- A k-bit value travels in k bits. -/
theorem bits_two_pow {k : Nat} (pos : 0 < k) : bits (2^k) = k := by
  have one : 1 ≤ 2^(k-1) := Nat.pow_pos (by decide)
  have two : 2^k = 2 * 2^(k-1) := by rw [← Nat.pow_succ']; congr 1; omega
  have : (2^k - 1).log2 = k - 1 := (Nat.log2_eq_iff (by omega)).mpr ⟨by omega,by
    rw [show k - 1 + 1 = k by omega]; omega⟩
  unfold bits; omega

theorem fits_bits {N x : Nat} (lt : x < N) : Wire (bits N) [x] :=
  ⟨Nat.succ_pos _,fun y mem => by
    rw [List.mem_singleton.mp mem]; exact Nat.lt_of_lt_of_le lt (le_bits N)⟩

/-- A commitment of C bits: any function, cut to C bits. -/
def cut (C : Nat) (commit : Nat → Nat → Nat) (B salt : Nat) : Nat := commit B salt % 2^C

theorem fits_cut (C : Nat) (ws : List Nat) : Wire (bits (2^C)) (ws.map (· % 2^C)) :=
  ⟨Nat.succ_pos _,fun y mem => by
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (le_bits _)⟩

/-- **The widths of a pass**: the least that hold an index, a key and a seed below n, a digest below D
    and a sample coin below N, with commitments of C bits and words opened of O bits. -/
def wire (n D C O N : Nat) : Widths :=
  { index := bits n, commitment := bits (2^C), key := bits n, seed := bits n, digest := bits D, coin := bits N,
    opening := bits (2^O) }

section
variable {n Q D k Load space b : Nat}
variable (seen : (Fin n → Fin Q) → Fin (2^space)) (load : (Fin n → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin n × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Asked Load n k Q)
  (out : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Fin n → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass n Q D → Nat → List Nat) (samples : Nat)
  (blk : Nat → Nat) (C O : Nat)

/-- **The scheme of an execution**: what the verifier checks with. H is the execution's (`hashAt`: at
    read i's seed and its block's encoding E i the digest v i, elsewhere H0); the codec at read i's key
    is a permutation that carries the committed data of its block, `blk i`, to E i (the one point of
    the key's permutation that the check touches; a transposition holds the rest). The key and the
    seed of read i are the word i: what is random about them is E i and v i. -/
def schemeOf (W : Widths) (w : Pass n Q D) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < n then swap (data (blk σ)) (w.1 ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < n then swap (data (blk σ)) (w.1 ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s x := if h : s < n ∧ x < Q then (hashAt w.1 w.2 H0 (⟨s,h.1⟩,⟨x,h.2⟩)).val else 0
  commit := commit
  sample := uniform samples
  widths := W

/-- The digest the device sends for read i: its output after its t calls against the execution's
    memory and H. -/
def sent (w : Pass n Q D) (i : Nat) : Nat :=
  if h : i < n then
    (out (seen w.1) (final seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask t w) ⟨i,h⟩).val
  else 0

/-- The device's next message after the messages so far: the commitment to each block's data, then for
    read i its index i and, after the seed, the device's digest; after the sample coin, any words
    (`reveal`, any function of the execution's oracles and the coin), O bits each. -/
def answer (w : Pass n Q D) (ms : List (List Nat)) : List Nat :=
  if ms.length < 2*n then [commit (data (ms.length/2)) (salt (ms.length/2))]
  else if ms.length < 5*n then
    if (ms.length - 2*n) % 3 = 0 then [(ms.length - 2*n)/3] else [sent seen load part H0 ask out t w ((ms.length - 2*n)/3)]
  else (reveal w ((ms.getLast?.bind List.head?).getD 0)).map (· % 2^O)

/-- **The strategy a device induces** on an execution's oracles (its memory and H), with commitments of
    C bits and the widths of a pass. It reads the sample coin from the messages delivered. -/
def induced (w : Pass n Q D) : Strategy :=
  scripted (widths (wire n D C O (n^samples)) (passEvents n))
    (answer seen load part H0 ask out t data salt (cut C commit) reveal O w)

/-- The verifier's coins in an execution: the keys, the seeds, then the sample coin. -/
def coinsOf (n coin i : Nat) : Nat := if i < n then i else if i < 2*n then i - n else coin

/-- The messages of the induced strategy's run. -/
def script (w : Pass n Q D) (coin : Nat) : List (List Nat) :=
  (List.range n).flatMap (fun j => [[commit (data j) (salt j)],[j]]) ++
    (List.range n).flatMap (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) ++
    [[coin],(reveal w coin).map (· % 2^O)]

theorem length_rounds {A : Type} (f : Nat → List A) (c : Nat) (each : ∀ i, (f i).length = c) :
    ∀ j : Nat, ((List.range j).flatMap f).length = j * c
  | 0 => by simp
  | j+1 => by simp [List.range_succ,List.flatMap_append,Nat.succ_mul,length_rounds f c each j,each]

private theorem wturns_pass (W : Widths) (n : Nat) : wturns W (passEvents n) =
    ((List.range n).flatMap fun _ => [(true,W.commitment),(false,W.key)]) ++
    ((List.range n).flatMap fun _ => [(true,W.index),(false,W.seed),(true,W.digest)]) ++
    [(false,W.coin),(true,W.opening)] := by
  simp [wturns,passEvents,List.flatMap_append,List.flatMap_map,Event.turns,Event.widths]

theorem fits_sent (w : Pass n Q D) (i : Nat) : Wire (bits D) [sent seen load part H0 ask out t w i] := by
  unfold sent; split
  · exact fits_bits (Fin.is_lt _)
  · refine ⟨Nat.succ_pos _,fun y mem => ?_⟩
    rw [List.mem_singleton.mp mem]; exact Nat.pow_pos (by decide)

theorem follows_script (w : Pass n Q D) (coin N : Nat) (coins : coin < N) :
    Follows (answer seen load part H0 ask out t data salt (cut C commit) reveal O w) (coinsOf n coin) [] 0
      (wturns (wire n D C O N) (passEvents n))
      (script seen load part H0 ask out t data salt (cut C commit) reveal O w coin) := by
  have lenW := length_rounds (fun j => [[cut C commit (data j) (salt j)],[j]]) 2 (fun _ => rfl)
  have lenR := length_rounds (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) 3 (fun _ => rfl)
  have wC : ∀ B s, Wire (bits (2^C)) [cut C commit B s] := fun B s => fits_cut C [commit B s]
  have wD := fits_sent seen load part H0 ask out t w
  rw [wturns_pass,script]
  refine ((Follows.loop _ _ _ _ n fun i lt => ?_).append (Follows.loop _ _ _ _ n fun i lt => ?_)).append ?_
  · have e : 2 * i / 2 = i := by omega
    simp [Follows,answer,lenW,coinsOf,lt,Nat.mul_comm i 2,e,show 2*i < 2*n by omega,coinsIn_cons,coinsIn_nil,wire,wC,fits_bits lt]
  · simp [Follows,answer,lenW,lenR,coinsOf,count_rounds,coinsIn_cons,coinsIn_nil,wire,wD,fits_bits lt]
    simp [show ¬ n*2 + i*3 < 2*n by omega,show n*2 + i*3 < 5*n by omega,
      show (n*2 + i*3 - 2*n) % 3 = 0 by omega,show (n*2 + i*3 - 2*n)/3 = i by omega,
      show ¬ n + i < n by omega,show n + i < 2*n by omega,show ¬ n*2 + (i*3 + 2) < 2*n by omega,
      show n*2 + (i*3 + 2) < 5*n by omega,show ¬ (n*2 + (i*3 + 2) - 2*n) % 3 = 0 by omega,
      show (n*2 + (i*3 + 2) - 2*n)/3 = i by omega]
  · simp [Follows,answer,lenW,lenR,coinsOf,count_rounds,coinsIn_cons,coinsIn_nil,coinsIn_append,wire,fits_bits coins,fits_cut]
    simp [show ¬ n + n < 2*n by omega,show ¬ n*2 + (n*3 + 1) < 2*n by omega,
      show ¬ n*2 + (n*3 + 1) < 5*n by omega,show ¬ n + n < n by omega]

/-! The verifier's check on the script. -/

theorem lookup_range {A : Type} (f : Nat → A) : ∀ (n i : Nat), i < n →
    ((List.range n).reverse.map fun j => (j,f j)).lookup i = some (f i)
  | n+1, i, lt => by
    rw [List.range_succ,List.reverse_append]
    show ((n,f n) :: (List.range n).reverse.map fun j => (j,f j)).lookup i = _
    rw [List.lookup_cons]
    by_cases e : i = n
    · subst e; simp
    · rw [show (i == n) = false by simp [e]]
      exact lookup_range f n i (by omega)

theorem view_writes (c : Nat → Nat) (es : List Event) (rest : List (List Nat)) :
    ∀ (l : List Nat) (v0 : View),
    view (l.map .write ++ es) (l.flatMap (fun j => [[c j],[j]]) ++ rest) v0 =
      view es rest {v0 with data := l.reverse.map (fun j => (j,c j)) ++ v0.data,
                            keys := l.reverse.map (fun j => (j,j)) ++ v0.keys}
  | [], v0 => rfl
  | j :: l, v0 => by
    simp only [List.map_cons,List.flatMap_cons,List.cons_append,List.nil_append,view]
    rw [view_writes c es rest l]
    simp

theorem view_reads (blk c key sd d : Nat → Nat) (es : List Event) (rest : List (List Nat)) :
    ∀ (l : List Nat) (v0 : View),
    (∀ i ∈ l, v0.data.lookup (blk i) = some (c i) ∧ v0.keys.lookup (blk i) = some (key i)) →
    view (l.map (fun _ => Event.read) ++ es) (l.flatMap (fun i => [[blk i],[sd i],[d i]]) ++ rest) v0 =
      view es rest {v0 with reads := v0.reads ++ l.map fun i => ⟨blk i,c i,key i,sd i,d i⟩}
  | [], v0, _ => by simp
  | i :: l, v0, known => by
    simp only [List.map_cons,List.flatMap_cons,List.cons_append,List.nil_append,view,
      (known i (by simp)).1,(known i (by simp)).2,Option.bind_eq_bind,Option.bind_some]
    refine (view_reads blk c key sd d es rest l {v0 with reads := v0.reads ++ [⟨blk i,c i,key i,sd i,d i⟩]}
      fun j mem => known j (by simp [mem])).trans ?_
    simp

/-- The check on a pass's messages is the check of the openings against its n reads. -/
theorem accepts_pass (S : Scheme) (c d : Nat → Nat) (n coin : Nat) (ws : List Nat) :
    accepts S (passEvents n) ((List.range n).flatMap (fun j => [[c j],[j]]) ++
      (List.range n).flatMap (fun i => [[i],[i],[d i]]) ++ [[coin],ws]) =
      opened S ((List.range n).map fun i => ⟨i,c i,i,i,d i⟩) (S.sample coin n) ws := by
  have reads := view_reads (fun i => i) c (fun i => i) (fun i => i) d [] [[coin],ws] (List.range n)
    {data := (List.range n).reverse.map fun j => (j,c j), keys := (List.range n).reverse.map fun j => (j,j)}
    fun i mem => ⟨lookup_range c n i (List.mem_range.mp mem),lookup_range (fun j => j) n i (List.mem_range.mp mem)⟩
  simp only [List.append_nil] at reads
  unfold accepts passEvents
  rw [List.append_assoc,view_writes,List.append_nil,List.append_nil,reads]
  simp [view]

theorem opened_checks (S : Scheme) (reads : List Read) : ∀ (ts ws : List Nat),
    opened S reads ts ws = true →
    ∀ t ∈ ts, ∃ r B salt E, reads[t]? = some r ∧ r.checks S B salt E = true ∧ B ∈ ws ∧ salt ∈ ws := by
  intro ts
  induction ts with
  | nil => intro _ _ t mem; cases mem
  | cons t ts ih =>
    intro ws ok
    match ws, ok with
    | B :: salt :: E :: ws, ok =>
      simp only [opened,Bool.and_eq_true,Option.any_eq_true] at ok
      obtain ⟨⟨r,at_,checks⟩,rest⟩ := ok
      intro u mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact ⟨r,B,salt,E,at_,checks,by simp,by simp⟩
      · obtain ⟨r',B',s',E',h⟩ := ih ws rest u mem
        exact ⟨r',B',s',E',h.1,h.2.1,by simp [h.2.2.1],by simp [h.2.2.2]⟩

/-! The join. -/

/-- The words opened hold a collision of the commitment with a read's block's committed data: a data
    word other than the block's and a salt that commit to the block's commitment. -/
def collides (n : Nat) (ws : List Nat) : Bool :=
  (List.range n).any fun i => ws.any fun B => ws.any fun s =>
    B != data (blk i) && commit B s == commit (data (blk i)) (salt (blk i))

/-- **The headline's `accept`**: Core's graph for the pass's events, run against the strategy the
    device induces on the execution's oracles, under the execution's coins, with the execution's
    scheme, gives the verdict accept; and the words opened hold no collision of the commitment. An
    execution is x = ((E, v), coin): the memory, the digests of the blocks' encodings at the reads'
    seeds, and the sample coin, a number below n^samples. -/
def passes (x : Pass n Q D × Nat) : Bool :=
  decide (verdict (schemeOf H0 data (cut C commit) samples (fun i => i) (wire n D C O (n^samples)) x.1)
      (passEvents n) (induced seen load part H0 ask out t data salt commit reveal samples C O x.1)
      (coinsOf n x.2) = some [true]) &&
    !collides data salt (cut C commit) (fun i => i) n ((reveal x.1 x.2).map (· % 2^O))

/-- **The join, on the check.** If the openings pass the check against reads that carry the device's
    digests, read i of block `blk i` under key i and seed i, and hold no collision, every sampled read's
    digest is H of its encoding. ONE execution. -/
theorem join_opened (W : Widths) (w : Pass n Q D) (coin : Nat) (ws : List Nat)
    (acc : opened (schemeOf H0 data commit samples blk W w) ((List.range n).map fun i =>
      ⟨blk i,commit (data (blk i)) (salt (blk i)),i,i,sent seen load part H0 ask out t w i⟩)
      (uniform samples coin n) ws = true)
    (free : collides data salt commit blk n ws = false) (i : Fin n) (mem : i.val ∈ uniform samples coin n) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t w i = true := by
  obtain ⟨r,B,s,E,at_,checks,memB,memS⟩ := opened_checks _ _ _ _ acc i.val mem
  simp only [List.getElem?_map,List.getElem?_range i.is_lt,Option.map_some,Option.some.injEq] at at_
  subst at_
  obtain ⟨⟨c,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = data (blk i.val)
  · subst e
    simp only [schemeOf,sent,i.is_lt,↓reduceDIte,swap,↓reduceIte,Fin.eta,Fin.is_lt,and_self,hashAt] at h
    simp only [right,beq_iff_eq]
    exact Fin.ext h
  · have : collides data salt commit blk n ws = true := by
      simp only [collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,c.symm⟩
    rw [this] at free
    cases free

/-- **The join.** If the run of the induced strategy is accepted and the openings hold no collision,
    every sampled read carries the device's digest and that digest is H of the block's encoding. ONE
    execution with its coin below n^samples. No assumption: the wire carries every value at `wire`'s
    widths; the break returned is the collision. -/
theorem join (x : Pass n Q D × Nat) (below : x.2 < n^samples)
    (ok : passes seen load part H0 ask out t data salt commit reveal samples C O x = true) (i : Fin n)
    (mem : i.val ∈ uniform samples x.2 n) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true := by
  simp only [passes,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have acc := scripted_accepted _ _ _ _ _
    (follows_script seen load part H0 ask out t data salt commit reveal C O x.1 x.2 (n^samples) below) run
  rw [script,accepts_pass] at acc
  exact join_opened seen load part H0 ask out t data salt (cut C commit) samples (fun i => i) _ x.1 x.2 _ acc free i mem

/-- **The headline, joined.** A COUNT over executions x = ((E, v), coin): a memory E of the family, the
    digests v of the n blocks' encodings at the pass's fresh seeds, and a sample coin below n^samples.
    Each is one run of Core's graph for the pass's events against the strategy the device induces
    (`induced`), with the verifier's coins `coinsOf n coin`, at the widths `wire`: any n, any D, any
    C-bit commitment and O-bit opened words. The executions whose run is accepted with no collision
    opened, although the bits loaded are fewer than B − space − b·F − (a·n + c'·e + s), are at most a
    share (1 − (e+1)/n)^samples + n/D + 2^-s of all. Hypotheses as in `headline`, less `join`. -/
theorem headline_joined (stores : List (Fin n → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat} (F e : Nat)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : n*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables n D).map (Prod.mk E)).flatMap fun w =>
        (List.range (n^samples)).map (Prod.mk w)).countP (fun x =>
          passes seen load part H0 ask out t data salt commit reveal samples C O x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*n + c'*e + s))) * (D * 2^s) ≤
      ((n-(e+1))^samples * (D * 2^s) + (D + n * 2^s) * n^samples) * (stores.length * D^n) :=
  headline seen load part H0 ask out t stores unique samples F e _
    (join seen load part H0 ask out t data salt commit reveal samples C O)
    work word steps whole some pos

end

/-- **The parameter point, on the graph.** The headline at the 5-minute valley's sizes, as a value of
    `headline_joined`: m ≤ 3·2^20 credited blocks of K bits, 256-bit digests (`bits_two_pow`: they
    travel in 256 bits), a sample coin below m^(4096·128), a device of fewer than 2^40 calls, e = 767,
    s = 128. A COUNT over executions, each one run of Core's graph against the induced strategy
    (`passes`): the runs accepted with no collision opened, although the device loads fewer than
    m·K − space − b·F − (40·m + (K + 23)·767 + 128) bits, are at most a share 2^-126. Nothing is
    evaluated at these sizes. Hypotheses as in `headline_joined`. -/
theorem valley_joined {m k Load space b K : Nat} (le : m ≤ 3 * 2^20)
    (seen : (Fin m → Fin (2^K)) → Fin (2^space))
    (load : (Fin m → Fin (2^K)) → Fin Load → Fin (2^b)) (part : Fin (2^K) → Fin k → Fin (2^b))
    (H0 : Fin m × Fin (2^K) → Fin (2^256))
    (ask : Fin (2^space) → Had (2^b) (Fin m × Fin (2^K)) (2^256) → Asked Load m k (2^K))
    (out : Fin (2^space) → Had (2^b) (Fin m × Fin (2^K)) (2^256) → Fin m → Fin (2^256)) (t : Nat)
    (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass m (2^K) (2^256) → Nat → List Nat) (C O : Nat)
    (stores : List (Fin m → Fin (2^K))) (unique : stores.Nodup) (F : Nat)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (steps : t+1 ≤ 2^40) (whole : 2^(m*K) ≤ stores.length) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables m (2^256)).map (Prod.mk E)).flatMap fun w =>
        (List.range (m^(4096*128))).map (Prod.mk w)).countP (fun x =>
          passes seen load part H0 ask out t data salt commit reveal (4096*128) C O x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            m*K - space - b*F - (40*m + (22+K+1)*767 + 128))) * 2^126 ≤
      m^(4096*128) * (stores.length * (2^256)^m) :=
  valley_errors le seen load part H0 ask out t stores unique F _
    (join seen load part H0 ask out t data salt commit reveal (4096*128) C O) work steps whole pos

end Verity.ForcedReads
