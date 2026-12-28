import constructions.ForcedReads.Rekey

/-! Reads in any order, with repetition: N blocks are written, then R reads, and the prover names the
    block of each read. An accepted run credits the distinct blocks named.

    The order here is any function `blk` from reads to blocks that does not vary with the execution
    (the device picks it before it sees the memory or a seed). A second read of a block under the same
    key forces nothing new, since the device may keep the encoding: the memory of an execution is
    indexed by the reads, and two reads of one block are of one encoding (`Agrees`). So the family has
    q^d members for d distinct blocks named (`order_whole`), and B is their encodings' bits; the sample
    is uniform over the R reads. A block re-keyed between its reads is `headline_rekey`'s case. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS Ideal

/-- The events: N blocks written (committed and keyed), then R reads. -/
def orderEvents (N R : Nat) : List Event := (List.range N).map .write ++ (List.range R).map fun _ => .read

/-- The word that is block j's key: its first read's number, and R + j for a block never read. What
    is random about a key is its block's encoding. -/
def firstRead (blk : Nat → Nat) (R j : Nat) : Nat := ((List.range R).find? fun r => blk r == j).getD (R + j)

theorem firstRead_read (blk : Nat → Nat) {R r : Nat} (lt : r < R) :
    firstRead blk R (blk r) < R ∧ blk (firstRead blk R (blk r)) = blk r := by
  unfold firstRead
  cases h : (List.range R).find? (fun r' => blk r' == blk r) with
  | none => simpa using List.find?_eq_none.mp h r (List.mem_range.mpr lt)
  | some r0 =>
    have m := List.mem_range.mp (List.mem_of_find?_eq_some h)
    have p := List.find?_some h
    simp only [beq_iff_eq] at p
    exact ⟨by simpa using m,by simpa using p⟩

theorem firstRead_lt (blk : Nat → Nat) (R : Nat) {N j : Nat} (lt : j < N) : firstRead blk R j < R + N := by
  unfold firstRead
  cases h : (List.range R).find? (fun r' => blk r' == j) with
  | none => simpa using lt
  | some r0 => have := List.mem_range.mp (List.mem_of_find?_eq_some h); simp; omega

/-- The verifier's coins: the blocks' keys, the reads' seeds, the sample coin. -/
def orderCoins (blk : Nat → Nat) (N R coin i : Nat) : Nat :=
  if i < N then firstRead blk R i else if i < N + R then i - N else coin

/-- The widths: an index below N, a key below R + N, a seed below R, a digest below D, a coin below
    `coins`, commitments of C bits and words opened of O bits. -/
def orderWire (N R D C O coins : Nat) : Widths :=
  { index := bits N, commitment := bits (2^C), key := bits (R+N), seed := bits R, digest := bits D,
    coin := bits coins, opening := bits (2^O) }

/-- Two reads of one block are of one encoding. -/
def Agrees {R Q : Nat} (blk : Nat → Nat) (E : Fin R → Fin Q) : Prop :=
  ∀ r r' : Fin R, blk r.val = blk r'.val → E r = E r'

instance {R Q : Nat} (blk : Nat → Nat) (E : Fin R → Fin Q) : Decidable (Agrees blk E) := by
  unfold Agrees; infer_instance

theorem view_keyed (c κ : Nat → Nat) (es : List Event) (rest : List (List Nat)) :
    ∀ (l : List Nat) (v0 : View),
    view (l.map .write ++ es) (l.flatMap (fun j => [[c j],[κ j]]) ++ rest) v0 =
      view es rest {v0 with data := l.reverse.map (fun j => (j,c j)) ++ v0.data,
                            keys := l.reverse.map (fun j => (j,κ j)) ++ v0.keys}
  | [], v0 => rfl
  | j :: l, v0 => by
    simp only [List.map_cons,List.flatMap_cons,List.cons_append,List.nil_append,view]
    rw [view_keyed c κ es rest l]
    simp

/-- The check on the messages is the check of the openings against the R reads, read r of block
    `blk r` under that block's key. -/
theorem accepts_order (S : Scheme) (c d κ blk : Nat → Nat) (N R coin : Nat) (ws : List Nat)
    (inside : ∀ r, r < R → blk r < N) :
    accepts S (orderEvents N R) ((List.range N).flatMap (fun j => [[c j],[κ j]]) ++
      (List.range R).flatMap (fun r => [[blk r],[r],[d r]]) ++ [[coin],ws]) =
      opened S ((List.range R).map fun r => ⟨blk r,c (blk r),κ (blk r),r,d r⟩) (S.sample coin R) ws := by
  have reads := view_reads blk (fun r => c (blk r)) (fun r => κ (blk r)) (fun r => r) d [] [[coin],ws] (List.range R)
    {data := (List.range N).reverse.map fun j => (j,c j), keys := (List.range N).reverse.map fun j => (j,κ j)}
    fun r mem => ⟨lookup_range c N (blk r) (inside r (List.mem_range.mp mem)),
      lookup_range κ N (blk r) (inside r (List.mem_range.mp mem))⟩
  simp only [List.append_nil] at reads
  unfold accepts orderEvents
  rw [List.append_assoc,view_keyed,List.append_nil,List.append_nil,reads]
  simp [view]

section
variable {R Q D k Load space b : Nat}
variable (seen : (Fin R → Fin Q) → Fin (2^space)) (load : (Fin R → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin R × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Asked Load R k Q)
  (out : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Fin R → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Pass R Q D → Nat → List Nat) (samples : Nat)
  (blk : Nat → Nat) (N C O : Nat)

/-- The device's next message: the commitment to each of the N blocks' data; then for read r the block
    it names, `blk r`, and after the seed its digest; after the sample coin, any words. -/
def orderAnswer (w : Pass R Q D) (ms : List (List Nat)) : List Nat :=
  if ms.length < 2*N then [commit (data (ms.length/2)) (salt (ms.length/2))]
  else if ms.length < 2*N + 3*R then
    if (ms.length - 2*N) % 3 = 0 then [blk ((ms.length - 2*N)/3)]
    else [sent seen load part H0 ask out t w ((ms.length - 2*N)/3)]
  else (reveal w ((ms.getLast?.bind List.head?).getD 0)).map (· % 2^O)

/-- The messages of the induced strategy's run. -/
def orderScript (w : Pass R Q D) (coin : Nat) : List (List Nat) :=
  (List.range N).flatMap (fun j => [[commit (data j) (salt j)],[firstRead blk R j]]) ++
    (List.range R).flatMap (fun r => [[blk r],[r],[sent seen load part H0 ask out t w r]]) ++
    [[coin],(reveal w coin).map (· % 2^O)]

private theorem wturns_order (W : Widths) : wturns W (orderEvents N R) =
    ((List.range N).flatMap fun _ => [(true,W.commitment),(false,W.key)]) ++
    ((List.range R).flatMap fun _ => [(true,W.index),(false,W.seed),(true,W.digest)]) ++
    [(false,W.coin),(true,W.opening)] := by
  simp [wturns,orderEvents,List.flatMap_append,List.flatMap_map,Event.turns,Event.widths]

theorem follows_order (w : Pass R Q D) (coin coins : Nat) (below : coin < coins) (inside : ∀ r, r < R → blk r < N) :
    Follows (orderAnswer seen load part H0 ask out t data salt (cut C commit) reveal blk N O w)
      (orderCoins blk N R coin) [] 0 (wturns (orderWire N R D C O coins) (orderEvents N R))
      (orderScript seen load part H0 ask out t data salt (cut C commit) reveal blk N O w coin) := by
  have lenW := length_rounds (fun j => [[cut C commit (data j) (salt j)],[firstRead blk R j]]) 2 (fun _ => rfl)
  have lenR := length_rounds (fun r => [[blk r],[r],[sent seen load part H0 ask out t w r]]) 3 (fun _ => rfl)
  have wC : ∀ B s, Wire (bits (2^C)) [cut C commit B s] := fun B s => fits_cut C [commit B s]
  have wD := fits_sent seen load part H0 ask out t w
  rw [wturns_order,orderScript]
  refine ((Follows.loop _ _ _ _ N fun i lt => ?_).append (Follows.loop _ _ _ _ R fun i lt => ?_)).append ?_
  · have e : 2 * i / 2 = i := by omega
    simp [Follows,orderAnswer,lenW,orderCoins,lt,Nat.mul_comm i 2,e,show 2*i < 2*N by omega,
      coinsIn_cons,coinsIn_nil,orderWire,wC,fits_bits (firstRead_lt blk R lt)]
  · simp [Follows,orderAnswer,lenW,lenR,orderCoins,count_rounds,coinsIn_cons,coinsIn_nil,orderWire,wD,
      fits_bits lt,fits_bits (inside i lt)]
    simp [show ¬ N*2 + i*3 < 2*N by omega,show N*2 + i*3 < 2*N + 3*R by omega,
      show (N*2 + i*3 - 2*N) % 3 = 0 by omega,show (N*2 + i*3 - 2*N)/3 = i by omega,
      show ¬ N + i < N by omega,show ¬ N*2 + (i*3 + 2) < 2*N by omega,
      show N*2 + (i*3 + 2) < 2*N + 3*R by omega,show ¬ (N*2 + (i*3 + 2) - 2*N) % 3 = 0 by omega,
      show (N*2 + (i*3 + 2) - 2*N)/3 = i by omega]
    intro h; omega
  · simp [Follows,orderAnswer,lenW,lenR,orderCoins,count_rounds,coinsIn_cons,coinsIn_nil,coinsIn_append,orderWire,
      fits_bits below,fits_cut]
    simp [show ¬ N*2 + (R*3 + 1) < 2*N by omega,show ¬ N*2 + (R*3 + 1) < 2*N + 3*R by omega]
    intro h; omega

/-- **The `accept` of reads in the order `blk`**: Core's graph for N writes and R reads, run against
    the strategy the device induces (it names block `blk r` at read r), gives the verdict accept, and
    the words opened hold no collision of the commitment. -/
def orderPasses (x : Pass R Q D × Nat) : Bool :=
  decide (verdict (schemeOf H0 data (cut C commit) samples blk (orderWire N R D C O (R^samples)) x.1)
      (orderEvents N R)
      (scripted (widths (orderWire N R D C O (R^samples)) (orderEvents N R))
        (orderAnswer seen load part H0 ask out t data salt (cut C commit) reveal blk N O x.1))
      (orderCoins blk N R x.2) = some [true]) &&
    !collides data salt (cut C commit) blk R ((reveal x.1 x.2).map (· % 2^O))

/-- **The join, on the check, for reads under their blocks' keys.** ONE execution whose memory agrees
    on the reads of one block. -/
theorem join_order_opened (W : Widths) (w : Pass R Q D) (agrees : Agrees blk w.1) (coin : Nat) (ws : List Nat)
    (acc : opened (schemeOf H0 data commit samples blk W w) ((List.range R).map fun r =>
      ⟨blk r,commit (data (blk r)) (salt (blk r)),firstRead blk R (blk r),r,sent seen load part H0 ask out t w r⟩)
      (uniform samples coin R) ws = true)
    (free : collides data salt commit blk R ws = false) (i : Fin R) (mem : i.val ∈ uniform samples coin R) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t w i = true := by
  obtain ⟨r,B,s,E,at_,checks,memB,memS⟩ := opened_checks _ _ _ _ acc i.val mem
  simp only [List.getElem?_map,List.getElem?_range i.is_lt,Option.map_some,Option.some.injEq] at at_
  subst at_
  obtain ⟨⟨c,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = data (blk i.val)
  · subst e
    obtain ⟨lt,same⟩ := firstRead_read blk i.is_lt
    have one : w.1 ⟨firstRead blk R (blk i.val),lt⟩ = w.1 i := agrees _ _ same
    simp only [schemeOf,sent,i.is_lt,lt,↓reduceDIte,same,swap,↓reduceIte,one,Fin.eta,Fin.is_lt,and_self,
      hashAt] at h
    simp only [right,beq_iff_eq]
    exact Fin.ext h
  · have : collides data salt commit blk R ws = true := by
      simp only [collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,c.symm⟩
    rw [this] at free
    cases free

/-- **The join for reads in any order.** If the run is accepted and the openings hold no collision,
    every sampled read carries the device's digest and it is H of the encoding of the block the read
    names. ONE execution, its coin below R^samples, its memory agreeing on the reads of one block.
    `inside`: the order names blocks that were written. The break returned is the collision. -/
theorem join_order (inside : ∀ r, r < R → blk r < N) (x : Pass R Q D × Nat) (below : x.2 < R^samples)
    (agrees : Agrees blk x.1.1)
    (ok : orderPasses seen load part H0 ask out t data salt commit reveal samples blk N C O x = true) (i : Fin R)
    (mem : i.val ∈ uniform samples x.2 R) :
    right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true := by
  simp only [orderPasses,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have acc := scripted_accepted _ _ _ _ _ (follows_order seen load part H0 ask out t data salt commit reveal blk N C O
    x.1 x.2 (R^samples) below inside) run
  rw [orderScript,accepts_order _ (fun j => cut C commit (data j) (salt j)) _ _ blk N R _ _ inside] at acc
  exact join_order_opened seen load part H0 ask out t data salt (cut C commit) samples blk _ x.1 agrees x.2 _ acc
    free i mem

/-- **Reads in any order credit the distinct blocks named.** A COUNT over executions x = ((E, v), coin):
    E the encodings the R reads are of, a memory of a family in which two reads of one block are of
    one encoding (`agree`); v the digests at the R reads' fresh seeds; the sample coin below R^samples,
    uniform over the R reads. Each is one run of Core's graph for N writes and R reads against the
    strategy the device induces, which names block `blk r` at read r: any order, with repetition, of
    written blocks (`inside`), the same on every execution. The executions accepted with no collision
    opened, although the bits loaded are fewer than B − space − b·F − (a·R + c'·e + s), are at most a
    share (1 − (e+1)/R)^samples + R/D + 2^-s. B is the bits of the family (`whole`): for d distinct
    blocks named it is d blocks' encodings (`order_whole`), so a repeated read adds nothing to B, and
    it adds a to the slack and 1/D to the error. Hypotheses as in `headline_joined`. -/
theorem headline_order (stores : List (Fin R → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat} (F e : Nat)
    (inside : ∀ r, r < R → blk r < N) (agree : ∀ E ∈ stores, Agrees blk E)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : R*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables R D).map (Prod.mk E)).flatMap fun w =>
        (List.range (R^samples)).map (Prod.mk w)).countP (fun x =>
          orderPasses seen load part H0 ask out t data salt commit reveal samples blk N C O x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*R + c'*e + s))) * (D * 2^s) ≤
      ((R-(e+1))^samples * (D * 2^s) + (D + R * 2^s) * R^samples) * (stores.length * D^R) := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (List.countP_mono_left fun x mem ok => ?_))
    (headline seen load part H0 ask out t stores unique samples F e
      (fun x => decide (Agrees blk x.1.1) &&
        orderPasses seen load part H0 ask out t data salt commit reveal samples blk N C O x)
      (fun x below ok => by
        simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
        exact join_order seen load part H0 ask out t data salt commit reveal samples blk N C O inside x below
          ok.1 ok.2)
      work word steps whole some pos)
  simp only [List.mem_flatMap,List.mem_map] at mem
  obtain ⟨w,⟨E,inE,v,-,rfl⟩,coin,-,rfl⟩ := mem
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok ⊢
  exact ⟨⟨agree E inE,ok.1⟩,ok.2⟩

end

/-- **The family of an order is whole in the distinct blocks named.** `place` puts the block of each
    read at one of d places, reads of one block at one place, every place taken: d is the number of
    distinct blocks named. For a codec that is injective in the key at each word (one uniform point of
    each key's permutation) and data that does not vary with the keys, the memories the reads are of,
    over all sequences of d keys, are q^d distinct ones, each agreeing on the reads of one block. -/
theorem order_whole {R d q : Nat} (encode : Fin q → Fin q → Fin q)
    (keyed : ∀ B σ τ, encode σ B = encode τ B → σ = τ) (data : Nat → Fin q) (blk : Nat → Nat)
    (place : Fin R → Fin d) (same : ∀ r r' : Fin R, blk r.val = blk r'.val → place r = place r')
    (onto : ∀ a, ∃ r, place r = a) :
    ((tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val))).Nodup ∧
      ((tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val))).length = q^d ∧
      ∀ E ∈ (tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val)), Agrees blk E := by
  refine ⟨(nodup_tables d q).map _ fun κ κ' ne eq => ne (funext fun a => ?_),
    by rw [List.length_map,length_tables],fun E mem r r' eq => ?_⟩
  · obtain ⟨κ,-,rfl⟩ := List.mem_map.mp mem
    show encode (κ (place r)) (data (blk r.val)) = encode (κ (place r')) (data (blk r'.val))
    rw [same r r' eq,eq]
  · obtain ⟨r,rfl⟩ := onto a
    exact keyed _ _ _ (congrFun eq r)

end Verity.ForcedReads
