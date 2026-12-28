import constructions.ForcedReads.Headline
import constructions.ForcedReads.Scripted

/-! The join: a device of `Pass`, run against one execution's oracles, is a `Strategy` on Core's graph,
    and the headline's `accept` is that strategy's verdict.

    Words on the wire are 64 bits, so everything here is for indices, digests, commitments and a
    sample coin below 2^64. -/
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

section
variable {n Q D k Load space b : Nat}
variable (seen : (Fin n → Fin Q) → Fin (2^space)) (load : (Fin n → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin n × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Asked Load n k Q)
  (out : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Fin n → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass n Q D → Nat → List Nat) (samples : Nat)
  (blk : Nat → Nat)

/-- **The scheme of an execution**: what the verifier checks with. H is the execution's (`hashAt`: at
    read i's seed and its block's encoding E i the digest v i, elsewhere H0); the codec at read i's key
    is a permutation that carries the committed data of its block, `blk i`, to E i (the one point of
    the key's permutation that the check touches; a transposition holds the rest). The key and the
    seed of read i are the word i: what is random about them is E i and v i. -/
def schemeOf (w : Pass n Q D) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < n then swap (data (blk σ)) (w.1 ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < n then swap (data (blk σ)) (w.1 ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s x := if h : s < n ∧ x < Q then (hashAt w.1 w.2 H0 (⟨s,h.1⟩,⟨x,h.2⟩)).val else 0
  commit := commit
  sample := uniform samples

/-- The digest the device sends for read i: its output after its t calls against the execution's
    memory and H. -/
def sent (w : Pass n Q D) (i : Nat) : Nat :=
  if h : i < n then
    (out (seen w.1) (final seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask t w) ⟨i,h⟩).val
  else 0

/-- The device's next message after the messages so far: the commitment to each block's data, then for
    read i its index i and, after the seed, the device's digest; after the sample coin, any words
    (`reveal`, any function of the execution's oracles and the coin), as the wire carries them. -/
def answer (w : Pass n Q D) (ms : List (List Nat)) : List Nat :=
  if ms.length < 2*n then [commit (data (ms.length/2)) (salt (ms.length/2))]
  else if ms.length < 5*n then
    if (ms.length - 2*n) % 3 = 0 then [(ms.length - 2*n)/3] else [sent seen load part H0 ask out t w ((ms.length - 2*n)/3)]
  else (reveal w ((ms.getLast?.bind List.head?).getD 0)).map (· % 2^64)

/-- **The strategy a device induces** on an execution's oracles (its memory and H). It reads the
    sample coin from the messages delivered. -/
def induced (w : Pass n Q D) : Strategy := scripted (answer seen load part H0 ask out t data salt commit reveal w)

/-- The verifier's coins in an execution: the keys, the seeds, then the sample coin. -/
def coinsOf (n coin i : Nat) : Nat := if i < n then i else if i < 2*n then i - n else coin

/-- The messages of the induced strategy's run. -/
def script (w : Pass n Q D) (coin : Nat) : List (List Nat) :=
  (List.range n).flatMap (fun j => [[commit (data j) (salt j)],[j]]) ++
    (List.range n).flatMap (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) ++
    [[coin],(reveal w coin).map (· % 2^64)]

theorem length_rounds {A : Type} (f : Nat → List A) (c : Nat) (each : ∀ i, (f i).length = c) :
    ∀ j : Nat, ((List.range j).flatMap f).length = j * c
  | 0 => by simp
  | j+1 => by simp [List.range_succ,List.flatMap_append,Nat.succ_mul,length_rounds f c each j,each]

private theorem turns_pass (n : Nat) : turns (passEvents n) = ((List.range n).flatMap fun _ => [true,false]) ++
    ((List.range n).flatMap fun _ => [true,false,true]) ++ [false,true] := by
  simp [turns,passEvents,List.flatMap_append,List.flatMap_map,Event.turns]

theorem follows_script (w : Pass n Q D) (coin : Nat) (indices : n ≤ 2^64) (digests : D ≤ 2^64)
    (commitments : ∀ j, j < n → commit (data j) (salt j) < 2^64) (coins : coin < 2^64) :
    Follows (answer seen load part H0 ask out t data salt commit reveal w) (coinsOf n coin) [] 0
      (turns (passEvents n)) (script seen load part H0 ask out t data salt commit reveal w coin) := by
  have lenW := length_rounds (fun j => [[commit (data j) (salt j)],[j]]) 2 (fun _ => rfl)
  have lenR := length_rounds (fun i => [[i],[i],[sent seen load part H0 ask out t w i]]) 3 (fun _ => rfl)
  have sentLt : ∀ i, sent seen load part H0 ask out t w i < 2^64 := fun i => by
    unfold sent; split
    · exact Nat.lt_of_lt_of_le (Fin.is_lt _) digests
    · exact Nat.pow_pos (by decide)
  rw [turns_pass,script]
  refine ((Follows.loop _ _ _ _ n fun i lt => ?_).append (Follows.loop _ _ _ _ n fun i lt => ?_)).append ?_
  · have e : 2 * i / 2 = i := by omega
    simp [Follows,answer,lenW,coinsOf,lt,Nat.mul_comm i 2,e,commitments i lt,show 2*i < 2*n by omega]
    omega
  · simp [Follows,answer,lenW,lenR,coinsOf,count_rounds]
    simp [show ¬ n*2 + i*3 < 2*n by omega,show n*2 + i*3 < 5*n by omega,
      show (n*2 + i*3 - 2*n) % 3 = 0 by omega,show (n*2 + i*3 - 2*n)/3 = i by omega,
      show ¬ n + i < n by omega,show n + i < 2*n by omega,show ¬ n*2 + (i*3 + 2) < 2*n by omega,
      show n*2 + (i*3 + 2) < 5*n by omega,show ¬ (n*2 + (i*3 + 2) - 2*n) % 3 = 0 by omega,
      show (n*2 + (i*3 + 2) - 2*n)/3 = i by omega]
    exact ⟨Nat.lt_of_lt_of_le lt (by simpa using indices),by simpa using sentLt i⟩
  · simp [Follows,answer,lenW,lenR,coinsOf,count_rounds]
    simp [show ¬ n + n < 2*n by omega,show ¬ n*2 + (n*3 + 1) < 2*n by omega,
      show ¬ n*2 + (n*3 + 1) < 5*n by omega]
    refine ⟨fun h => by omega,?_,fun a _ => Nat.mod_lt _ (by decide)⟩
    simpa [show ¬ n + n < n by omega] using coins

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
    seeds, and the sample coin, which the wire carries when it is below 2^64. -/
def passes (x : Pass n Q D × Nat) : Bool :=
  decide (x.2 < 2^64) &&
    decide (verdict (schemeOf H0 data commit samples (fun i => i) x.1) (passEvents n)
      (induced seen load part H0 ask out t data salt commit reveal x.1) (coinsOf n x.2) = some [true]) &&
    !collides data salt commit (fun i => i) n ((reveal x.1 x.2).map (· % 2^64))

/-- **The join, on the check.** If the openings pass the check against reads that carry the device's
    digests, read i of block `blk i` under key i and seed i, and hold no collision, every sampled read's
    digest is H of its encoding. ONE execution. -/
theorem join_opened (w : Pass n Q D) (coin : Nat) (ws : List Nat)
    (acc : opened (schemeOf H0 data commit samples blk w) ((List.range n).map fun i =>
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
    execution. No assumption beyond the wire's range (indices, digests and commitments below 2^64);
    the break returned is the collision. -/
theorem join (indices : n ≤ 2^64) (digests : D ≤ 2^64)
    (commitments : ∀ j, j < n → commit (data j) (salt j) < 2^64) (x : Pass n Q D × Nat)
    (ok : passes seen load part H0 ask out t data salt commit reveal samples x = true) (i : Fin n)
    (mem : i.val ∈ uniform samples x.2 n) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true := by
  simp only [passes,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨⟨coin,run⟩,free⟩ := ok
  have acc := scripted_accepted _ _ _ _ _
    (follows_script seen load part H0 ask out t data salt commit reveal x.1 x.2 indices digests commitments coin) run
  rw [script,accepts_pass] at acc
  exact join_opened seen load part H0 ask out t data salt commit samples (fun i => i) x.1 x.2 _ acc free i mem

/-- **The headline, joined.** A COUNT over executions x = ((E, v), coin): a memory E of the family, the
    digests v of the n blocks' encodings at the pass's fresh seeds, and a sample coin below
    n^samples ≤ 2^64. Each is one run of Core's graph for the pass's events against the strategy the
    device induces (`induced`), with the verifier's coins `coinsOf n coin`. The executions whose run
    is accepted with no collision opened, although the bits loaded are fewer than
    B − space − b·F − (a·n + c'·e + s), are at most a share (1 − (e+1)/n)^samples + n/D + 2^-s of all.
    Hypotheses as in `headline`, less `join`; and the wire's range. -/
theorem headline_joined (stores : List (Fin n → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat} (F e : Nat)
    (indices : n ≤ 2^64) (digests : D ≤ 2^64) (commitments : ∀ j, j < n → commit (data j) (salt j) < 2^64)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : n*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables n D).map (Prod.mk E)).flatMap fun w =>
        (List.range (n^samples)).map (Prod.mk w)).countP (fun x =>
          passes seen load part H0 ask out t data salt commit reveal samples x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*n + c'*e + s))) * (D * 2^s) ≤
      ((n-(e+1))^samples * (D * 2^s) + (D + n * 2^s) * n^samples) * (stores.length * D^n) :=
  headline seen load part H0 ask out t stores unique samples F e _
    (join seen load part H0 ask out t data salt commit reveal samples indices digests commitments)
    work word steps whole some pos

end
end Verity.ForcedReads
