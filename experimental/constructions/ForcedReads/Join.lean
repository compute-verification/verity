import constructions.ForcedReads.Seeds

/-! The join over passes: the devices of a run of passes as ONE strategy on Core's graph over the
    passes (`passGraph`), and what its accepted run fixes in every pass.

    First the script of a scripted prover over the passes: its messages follow from the declared
    events, pass after pass, and the verifier's check on them is, in each pass, its check of the pass's
    openings against the pass's reads. Then the devices: pass p's device puts out the pass's words, and
    the execution's scheme is what the verifier checks with. ONE execution throughout. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Rounds Rounds.Execution Verity.PoUS

/-! The keys in use and the write each key is a key of, over events in sequence. -/

/-- Each block's key in use after the events, newest first, from those in use before them: what
    `track` keeps of the writes and re-keys. -/
def drawn : List Event → List (Nat × Nat) → List (Nat × Nat)
  | [], ks => ks
  | .write j :: es, ks => drawn es ((j,ks.length) :: ks)
  | .rekey j :: es, ks => drawn es ((j,ks.length) :: ks)
  | .read :: es, ks => drawn es ks

theorem track_fst (blk : Nat → Nat) : ∀ (es : List Event) (st : Keys), (es.foldl (track blk) st).1 = drawn es st.1
  | [], _ => rfl
  | .write _ :: es, st => by rw [List.foldl_cons,track_fst blk es]; rfl
  | .rekey _ :: es, st => by rw [List.foldl_cons,track_fst blk es]; rfl
  | .read :: es, st => by rw [List.foldl_cons,track_fst blk es]; rfl

theorem drawn_append : ∀ (a b : List Event) (ks : List (Nat × Nat)), drawn (a ++ b) ks = drawn b (drawn a ks)
  | [], _, _ => rfl
  | .write _ :: a, b, _ => drawn_append a b _
  | .rekey _ :: a, b, _ => drawn_append a b _
  | .read :: a, b, ks => drawn_append a b ks

theorem length_drawn : ∀ (es : List Event) (ks : List (Nat × Nat)), (drawn es ks).length = ks.length + keyCount es
  | [], _ => rfl
  | .write _ :: es, ks => by rw [drawn,length_drawn es]; simp [keyCount]; omega
  | .rekey _ :: es, ks => by rw [drawn,length_drawn es]; simp [keyCount]; omega
  | .read :: es, ks => by rw [drawn,length_drawn es]; simp [keyCount]

/-- The writes and re-keys alone leave the keys in use that the events leave, and no read. -/
theorem track_writes (blk : Nat → Nat) : ∀ (X : List Event) (st : Keys),
    (X.filter (· != .read)).foldl (track blk) st = (drawn X st.1,st.2)
  | [], _ => rfl
  | .write _ :: X, st => by
    rw [List.filter_cons_of_pos (by simp),List.foldl_cons,track_writes blk X]; rfl
  | .rekey _ :: X, st => by
    rw [List.filter_cons_of_pos (by simp),List.foldl_cons,track_writes blk X]; rfl
  | .read :: X, st => by rw [List.filter_cons_of_neg (by simp),track_writes blk X]; rfl

theorem origins_append : ∀ (a b : List Event) (ks : List (Nat × Nat)) (o : List Nat), o.length = ks.length →
    origins (a ++ b) ks o = origins b (drawn a ks) (origins a ks o)
  | [], _, _, _, _ => rfl
  | .write j :: a, b, ks, o, len => by
    simpa only [List.cons_append,origins,drawn,len] using origins_append a b ((j,o.length) :: ks) (o ++ [o.length]) (by simp [len])
  | .rekey j :: a, b, ks, o, len => by
    simpa only [List.cons_append,origins,drawn,len] using
      origins_append a b ((j,o.length) :: ks) (o ++ [o.getD ((ks.lookup j).getD 0) 0]) (by simp [len])
  | .read :: a, b, ks, o, len => origins_append a b ks o len

/-! The script of a prover over the passes. -/

/-- A prover's words in a pass: the block each read names, its digest and its seed, the pass's sample
    coin and the words opened after a coin. -/
structure Words where
  d : Nat → Nat := fun _ => 0
  blk : Nat → Nat := fun _ => 0
  sd : Nat → Nat := fun _ => 0
  coin : Nat := 0
  reveal : Nat → List Nat := fun _ => []

section
variable (c : Nat → Nat) (κ : Nat → Nat → Nat)

/-- The messages of the passes, in order: each pass's events', its sample coin, its openings. `ks`: the
    keys in use when they start. The write that draws key number u commits with `c u`. -/
def passScript : List (List Event × Words) → List (Nat × Nat) → List (List Nat)
  | [], _ => []
  | (es,w) :: ps, ks => script c κ w.d w.blk w.sd es (ks,[]) ++ [[w.coin],w.reveal w.coin] ++ passScript ps (drawn es ks)

/-- The verifier's coins among them. -/
def passCoins : List (List Event × Words) → List (Nat × Nat) → List Nat
  | [], _ => []
  | (es,w) :: ps, ks => coinWords κ w.blk w.sd es (ks,[]) ++ [w.coin] ++ passCoins ps (drawn es ks)

/-- The prover's next message from the messages so far, k keys drawn before these passes. -/
def passAnswer : List (List Event × Words) → Nat → List (List Nat) → List Nat
  | [], _, _ => []
  | (es,w) :: ps, k, ms => if ms.length < (turns es).length then nextMessage c w.d w.blk w.reveal es k 0 ms
      else passAnswer ps (k + keyCount es) (ms.drop (turns es).length)

theorem length_script (d blk sd : Nat → Nat) : ∀ (es : List Event) (st : Keys),
    (script c κ d blk sd es st).length + 2 = (turns es).length
  | [], _ => rfl
  | .write j :: es, st => by
    have := length_script d blk sd es (track blk st (.write j)); simp [script,turns,Event.turns] at this ⊢; omega
  | .rekey j :: es, st => by
    have := length_script d blk sd es (track blk st (.rekey j)); simp [script,turns,Event.turns] at this ⊢; omega
  | .read :: es, st => by
    have := length_script d blk sd es (track blk st .read); simp [script,turns,Event.turns] at this ⊢; omega

/-- The passes' script follows in the run of a prover that sends `passAnswer`, under the coins
    `passCoins`, when the wire carries every word. -/
theorem follows_passes {W : Widths} {R : Nat} (f : List (List Nat) → List Nat) (ω : Nat → Nat)
    (wc : ∀ j, Wire W.commitment [c j]) (wk : ∀ j k, Wire W.key [κ j k]) :
    ∀ (ps : List (List Event × Words)) (ks : List (Nat × Nat)) (pre : List (List Nat)) (k : Nat),
      (∀ x, f (pre ++ x) = passAnswer c ps ks.length x) →
      (∀ i w, (passCoins κ ps ks)[i]? = some w → ω (k+i) = w) →
      (∀ p ∈ ps, p.1.count .read ≤ R ∧ (∀ r, r < R → Wire W.index [p.2.blk r]) ∧ (∀ r, r < R → Wire W.seed [p.2.sd r]) ∧
        (∀ r, Wire W.digest [p.2.d r]) ∧ Wire W.coin [p.2.coin] ∧ Wire W.opening (p.2.reveal p.2.coin)) →
      Follows f ω pre k (ps.flatMap fun p => wturns W p.1) (passScript c κ ps ks)
  | [], _, _, _, _, _, _ => trivial
  | (es,w) :: ps, ks, pre, k, next, coins, fit => by
    obtain ⟨le,wi,ws,wd,wn,wo⟩ := fit (es,w) List.mem_cons_self
    have len : (script c κ w.d w.blk w.sd es (ks,[]) ++ [[w.coin],w.reveal w.coin]).length = (turns es).length := by
      have := length_script c κ w.d w.blk w.sd es (ks,[]); simp; omega
    exact follows_events c κ w.d w.blk w.sd f ω w.reveal w.coin wc wk wi ws wd wn wo _ _ es (ks,[]) pre k
      (fun x lt => by rw [next,passAnswer]; simp [lt])
      (fun i v h => coins i v (by
        have lt : i < (coinWords κ w.blk w.sd es (ks,[]) ++ [w.coin]).length := by
          rcases Nat.lt_or_ge i (coinWords κ w.blk w.sd es (ks,[]) ++ [w.coin]).length with lt | ge
          · exact lt
          · rw [List.getElem?_eq_none ge] at h; cases h
        rw [passCoins,List.getElem?_append_left lt]; exact h))
      (by simpa using le)
      (follows_passes f ω wc wk ps (drawn es ks) _ _
        (fun x => by
          have no : ¬ (script c κ w.d w.blk w.sd es (ks,[]) ++ [[w.coin],w.reveal w.coin] ++ x).length < (turns es).length := by
            rw [List.length_append,len]; omega
          rw [List.append_assoc,next,passAnswer]
          simp only [no,↓reduceIte]
          rw [List.drop_left' len,length_drawn])
        (fun i v h => by
          have := coins ((coinWords κ w.blk w.sd es (ks,[])).length + 1 + i) v (by
            rw [passCoins,List.getElem?_append_right (by simp)]
            simpa [Nat.add_sub_cancel_left] using h)
          rwa [← Nat.add_assoc] at this)
        fun p m => fit p (List.mem_cons_of_mem _ m))

/-- **The check of the passes' script is, in each pass, the check of its openings against its reads.**
    If the verifier's check of the passes passes on the script, then for each pass the openings sent
    after its coin pass against the reads the script holds: read r of the pass under the commitment of
    the write its key is a key of (`og`, by the events of all the passes) and the key it is under.
    ONE execution. -/
theorem view_passes (S : Scheme) (og : Nat → Nat) : ∀ (ps : List (List Event × Words)) (ks : List (Nat × Nat))
    (o : List Nat) (v0 : View), og = (fun u => (origins (ps.flatMap (·.1)) ks o).getD u 0) → Tracks c κ og (ks,[]) o v0 →
    acceptsPasses S (ps.map (·.1)) (passScript c κ ps ks) v0 = true →
    ∀ (p : Nat) (es : List Event) (w : Words), ps[p]? = some (es,w) →
      opened S (scriptReads c κ w.d w.blk w.sd og (es.foldl (track w.blk) (drawn ((ps.take p).flatMap (·.1)) ks,[])).2)
        (S.sample w.coin (es.foldl (track w.blk) (drawn ((ps.take p).flatMap (·.1)) ks,[])).2.length)
        (w.reveal w.coin) = true
  | [], _, _, _, _, _, _ => fun p _ _ at_ => by simp at at_
  | (es,w) :: ps, ks, o, v0, hog, tr, ok => by
    simp only [List.map_cons,passScript] at ok
    unfold acceptsPasses at ok
    split at ok
    · next v' coin ws ms' parsed =>
      rw [List.append_assoc] at parsed
      obtain ⟨rest,reads,tr'⟩ := view_script c κ w.d w.blk w.sd _ (ps.flatMap (·.1)) og es (ks,[]) o
        {v0 with reads := []} v' _ (by simpa using hog) tr (by simp [scriptReads]) parsed
      simp only [List.cons_append,List.nil_append,List.cons.injEq] at rest
      obtain ⟨hc,hw,hm⟩ := rest
      obtain rfl : coin = w.coin := by simpa [eq_comm] using hc
      subst hw hm
      simp only [Bool.and_eq_true] at ok
      intro p es' w' at_
      cases p with
      | zero =>
        simp only [List.getElem?_cons_zero,Option.some.injEq,Prod.mk.injEq] at at_
        obtain ⟨rfl,rfl⟩ := at_
        have := ok.1
        rw [reads,scriptReads,List.length_mapIdx] at this
        simpa [drawn,scriptReads] using this
      | succ p =>
        have next := view_passes S og ps (drawn es ks) (origins es ks o) v'
          (by rw [hog,List.flatMap_cons,origins_append _ _ _ _ tr.1])
          ⟨by rw [← track_fst w.blk es (ks,[])]; exact tr'.1,
            by have := tr'.2.1; rwa [track_fst] at this,by have := tr'.2.2; rwa [track_fst] at this⟩
          ok.2 p es' w' (by simpa using at_)
        simpa [List.take_succ_cons,List.flatMap_cons,drawn_append] using next
    · cases ok

end

theorem passTurns_wturns (W : Widths) (passes : List (List Event)) :
    (passes.flatMap (wturns W)).map Prod.fst = passTurns passes := by
  simp [passTurns,List.map_flatMap,wturns_fst]

theorem passWidths_wturns (W : Widths) (passes : List (List Event)) :
    (passes.flatMap (wturns W)).map Prod.snd = passWidths W passes := by
  simp [passWidths,List.map_flatMap,wturns_snd]

/-- **An accepted run of a scripted prover over the passes passes the check on its script.** ONE
    execution of Core's graph over the passes. -/
theorem scripted_accepted (S : Scheme) (passes : List (List Event)) (answer : List (List Nat) → List Nat)
    (ω : Nat → Nat) (L : List (List Nat)) (follows : Follows answer ω [] 0 (passes.flatMap (wturns S.widths)) L)
    (ok : passVerdict S passes (scripted (passWidths S.widths passes) answer) ω = some [true]) :
    acceptsPasses S passes L {} = true := by
  obtain ⟨ms,said,pass⟩ := chain_accepted (scripted (passWidths S.widths passes) answer) ω _
    (fun ms => acceptsPasses S passes (decs (passWidths S.widths passes) ms) {}) ok
  have run := follows_said (passWidths S.widths passes)
    (fun n => (⟨"prover",.ask (.plan "prover"),fun plan xs => (honestPasses S plan (closed passes)
      (decs (passWidths S.widths passes) xs.tail) {}).map (encAt (passWidths S.widths passes) xs.tail)⟩ : Action Ask n))
    (fun _ => rfl) answer ω (passes.flatMap (wturns S.widths)) L [] [] rfl
    (by simp [passWidths_wturns]) rfl (fun i m h => by simp at h) follows
  have fits : Fits (passWidths S.widths passes) L := by
    simpa using follows.fits (wd := passWidths S.widths passes) (by simp [passWidths_wturns]) (fun i m h => by simp at h)
  rw [passTurns_wturns] at run
  have said' : ((encs (passWidths S.widths passes) L).map some).mapM id = some ms := by
    rw [← List.nil_append L,← run]; exact said
  rw [mapM_some] at said'
  rw [← Option.some.inj said',decs_encs fits] at pass
  exact pass

/-! The devices of a run of passes. -/

/-- Pass p's events as the count takes them: the writes and re-keys of the passes before it, restated
    at their head, then its own. Its key numbers are the run's. -/
def upTo (passes : List (List Event)) (p : Nat) : List Event :=
  (passes.take p).flatten.filter (· != .read) ++ passes.getD p []

/-- The pass in which key number u is drawn. -/
def passOf (passes : List (List Event)) (u : Nat) : Nat :=
  (List.range passes.length).findIdx fun p => u < keyCount (passes.take (p+1)).flatten

/-- A pass of an execution: its device, its reads' seeds and digests, its sample coin, and the words
    opened after the coin (any function of the execution and the coin). -/
structure Stage (N n R Z Q D k Load space b : Nat) where
  dev : Device (N*n) R Z Q D k Load space b
  z : Fin R → Fin Z
  v : Fin R → Fin D
  coin : Nat
  reveal : Oracles (N*n) Q R D → Nat → List Nat

section
variable {N n R Z Q D k Load space b : Nat}
variable (M : Fin (N*n) → Fin Q) (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat) (samples coins : Nat)
  (passes : List (List Event)) (sts : List (Stage N n R Z Q D k Load space b)) (C O : Nat) (slots : 0 < N*n)

/-- The words pass p's device puts out on the memory M, as the prover's words in the pass: the block
    each read names, its digest, and the openings, O bits a word. -/
def Stage.words (st : Stage N n R Z Q D k Load space b) (events : List Event) : Words where
  d := sent st.dev st.z H0 events slots (M,st.v)
  blk := named st.dev st.z H0 events slots (M,st.v)
  sd := seedOf st.z
  coin := st.coin
  reveal := fun coin => (st.reveal (M,st.v) coin).map (· % 2^O)

/-- The passes with their devices' words. -/
def passWords : List (List Event × Words) :=
  passes.mapIdx fun p es => (es,((sts[p]?).map fun st => st.words M H0 O slots (upTo passes p)).getD {})

/-- The data and the salt of the write that drew key number u: those of the device of the pass that
    made the write. -/
def dataRun (u : Nat) : Nat :=
  ((sts[passOf passes u]?).map fun st => dataAt st.dev st.z H0 (upTo passes (passOf passes u)) slots (M,st.v) u).getD 0
def saltRun (u : Nat) : Nat :=
  ((sts[passOf passes u]?).map fun st => saltAt st.dev st.z H0 (upTo passes (passOf passes u)) slots (M,st.v) u).getD 0

/-- H as the verifier checks with it in an execution of the passes: at a seed of a read, `hashOf` of
    the first pass that has a read with the seed; at any other seed, H0. -/
def hashRun (c : Fin Z × Fin Q) : Fin D :=
  match sts[sts.findIdx fun st => (List.finRange R).any fun i => st.z i == c.1]? with
  | some st => hashOf st.dev st.z H0
      (upTo passes (sts.findIdx fun st => (List.finRange R).any fun i => st.z i == c.1)) slots (M,st.v) c
  | none => H0 c

/-- **The scheme of an execution**: what the verifier checks with. H is `hashRun`. The codec at the
    key of a slot is a permutation that carries the data committed at the write the slot's key is a
    key of to the memory's word there (the one point of the key's permutation that the check touches;
    a transposition holds the rest). -/
def schemeRun (W : Widths) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < N*n then
        swap (dataRun M H0 passes sts slots (origin passes.flatten (σ % n))) (M ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < N*n then
        swap (dataRun M H0 passes sts slots (origin passes.flatten (σ % n))) (M ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s w := if h : s < Z ∧ w < Q then (hashRun M H0 passes sts slots (⟨s,h.1⟩,⟨w,h.2⟩)).val else 0
  commit := cut C commit
  sample := uniform samples
  widths := W

/-- **The strategy the devices induce** on an execution, ONE strategy for the run of the passes: at a
    write it commits, in C bits, to the data and salt of the device of the write's pass; at a read of
    pass p it names the block and answers with the digest that pass p's device put out; after pass
    p's sample coin it sends that pass's openings. -/
def inducedRun : Strategy :=
  scripted (passWidths (wire N (N*n) Z D C O coins) passes)
    (passAnswer (fun u => cut C commit (dataRun M H0 passes sts slots u) (saltRun M H0 passes sts slots u))
      (passWords M H0 passes sts O slots) 0)

/-- The verifier's coins in an execution: each key (its slot's word) and each read's seed, and after
    each pass its sample coin. -/
def coinsRun (i : Nat) : Nat := (passCoins (slotWord N n) (passWords M H0 passes sts O slots) []).getD i 0

/-- **The run is accepted**: Core's graph over the passes, run against the strategy the devices induce,
    under the execution's coins and with the execution's scheme, gives the verdict accept. -/
def runAccepted : Bool :=
  decide (passVerdict (schemeRun M H0 commit samples passes sts C slots (wire N (N*n) Z D C O coins)) passes
    (inducedRun M H0 commit coins passes sts C O slots) (coinsRun M H0 passes sts O slots) = some [true])

/-- The words opened in pass p hold a collision of the commitment with the data and salt committed
    for one of the pass's reads. -/
def opensCollision (p : Nat) (st : Stage N n R Z Q D k Load space b) : Bool :=
  collides
    (fun i => dataRun M H0 passes sts slots (origin passes.flatten (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i)))
    (fun i => saltRun M H0 passes sts slots (origin passes.flatten (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i)))
    (cut C commit) R ((st.reveal (M,st.v) st.coin).map (· % 2^O))

theorem flatten_at (p : Nat) :
    passes.flatten = (passes.take p).flatten ++ (passes.getD p [] ++ (passes.drop (p+1)).flatten) := by
  conv => lhs; rw [← List.take_append_drop p passes]
  rw [List.flatten_append]
  congr 1
  cases h : passes[p]? with
  | none =>
    have := List.getElem?_eq_none_iff.mp h
    simp [List.getD_eq_getElem?_getD,h,List.drop_eq_nil_of_le this,List.drop_eq_nil_of_le (Nat.le_succ_of_le this)]
  | some es =>
    obtain ⟨lt,eq⟩ := List.getElem?_eq_some_iff.mp h
    rw [List.drop_eq_getElem_cons lt,eq]
    simp [List.getD_eq_getElem?_getD,h]

theorem keyCount_upTo (p : Nat) : keyCount (upTo passes p) ≤ keyCount passes.flatten := by
  rw [flatten_at passes p]
  simp only [upTo,keyCount,List.countP_append,List.countP_filter]
  have : (passes.take p).flatten.countP (fun x => x != Event.read && x != Event.read) =
      (passes.take p).flatten.countP (· != Event.read) := by congr 1; funext x; simp
  omega

/-- **The join over passes.** If the run of the strategy the devices induce on Core's graph over the
    passes is accepted, then in every pass that opens no collision of the commitment, every read the
    pass's coin samples carries the pass's device's digest, and that digest is H of the encoding of the
    slot the read names. ONE execution, each coin below `coins`, the pass's seeds distinct and those of
    no read of an earlier pass. No assumption: each pass has R reads, the run at most n writes and
    re-keys; the wire carries every value at `wire`'s widths; the break returned is the collision. -/
theorem join_passes (lens : sts.length = passes.length) (reads : ∀ es ∈ passes, es.count .read = R)
    (room : keyCount passes.flatten ≤ n) (below : ∀ st ∈ sts, st.coin < coins)
    (ok : runAccepted M H0 commit samples coins passes sts C O slots = true)
    {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st)
    (distinct : Function.Injective st.z) (fresh : ∀ q st', q < p → sts[q]? = some st' → ∀ i j, st'.z j ≠ st.z i)
    (free : opensCollision M H0 commit passes sts C O slots p st = false)
    (i : Fin R) (mem : i.val ∈ uniform samples st.coin R) :
    st.dev.right st.z H0 (upTo passes p) slots (M,st.v) i = true := by
  have pN : 0 < N := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pn : 0 < n := Nat.pos_of_ne_zero fun h => by simp [h] at slots
  have pD : 0 < D := (st.v i).pos
  have maps : (passWords M H0 passes sts O slots).map (·.1) = passes := by
    apply List.ext_getElem?
    intro q
    simp only [passWords,List.getElem?_map,List.getElem?_mapIdx]
    cases passes[q]? <;> rfl
  have wires : ∀ q ∈ passWords M H0 passes sts O slots, q.1.count .read ≤ R ∧
      (∀ r, r < R → Wire (wire N (N*n) Z D C O coins).index [q.2.blk r]) ∧
      (∀ r, r < R → Wire (wire N (N*n) Z D C O coins).seed [q.2.sd r]) ∧
      (∀ r, Wire (wire N (N*n) Z D C O coins).digest [q.2.d r]) ∧ Wire (wire N (N*n) Z D C O coins).coin [q.2.coin] ∧
      Wire (wire N (N*n) Z D C O coins).opening (q.2.reveal q.2.coin) := fun q m => by
    obtain ⟨p',lt,rfl⟩ := List.mem_mapIdx.mp m
    have at' : sts[p']? = some sts[p'] := List.getElem?_eq_getElem (lens ▸ lt)
    simp only [at',Option.map_some,Option.getD_some]
    exact ⟨Nat.le_of_eq (reads _ (List.getElem_mem lt)),fun r _ => fits_width (Nat.mod_lt _ pN),
      fun r lt => fits_width (by simp [Stage.words,seedOf,lt]),fun r => fits_width (Nat.mod_lt _ pD),
      fits_width (below _ (List.getElem_mem _)),fits_cut O _⟩
  have follows := follows_passes (W := wire N (N*n) Z D C O coins) (R := R)
    (fun u => cut C commit (dataRun M H0 passes sts slots u) (saltRun M H0 passes sts slots u)) (slotWord N n) _
    (coinsRun M H0 passes sts O slots) (fun u => fits_cut C [commit _ _]) (fun j k => fits_width (slotWord_lt slots j k))
    (passWords M H0 passes sts O slots) [] [] 0 (fun _ => rfl)
    (fun i w h => by simp [coinsRun,List.getD_eq_getElem?_getD,h]) wires
  rw [(List.flatMap_map (f := fun q : List Event × Words => q.1) (g := wturns (wire N (N*n) Z D C O coins))
    (l := passWords M H0 passes sts O slots)).symm,maps] at follows
  have acc := scripted_accepted _ _ _ _ _ follows (of_decide_eq_true ok)
  have lt : p < passes.length := lens ▸ (List.getElem?_eq_some_iff.mp at_).1
  have opens := view_passes _ (slotWord N n) _ (origin passes.flatten) (passWords M H0 passes sts O slots) [] [] {}
    (by funext u; rw [List.flatMap_def,maps]; rfl) ⟨rfl,by simp,by simp⟩ (by rw [maps]; exact acc) p passes[p]
    (st.words M H0 O slots (upTo passes p)) (by simp [passWords,List.getElem?_mapIdx,List.getElem?_eq_getElem lt,at_])
  have state : ∀ blk : Nat → Nat, passes[p].foldl (track blk)
      (drawn (((passWords M H0 passes sts O slots).take p).flatMap (·.1)) [],[]) =
      (upTo passes p).foldl (track blk) ([],[]) := fun blk => by
    rw [List.flatMap_def,List.map_take,maps]
    show _ = ((passes.take p).flatten.filter (· != .read) ++ passes.getD p []).foldl (track blk) ([],[])
    rw [List.foldl_append,track_writes]
    simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem lt]
  have len : ((upTo passes p).foldl (track (named st.dev st.z H0 (upTo passes p) slots (M,st.v))) ([],[])).2.length = R := by
    rw [← state,length_tracked]; simpa using reads _ (List.getElem_mem lt)
  simp only [Stage.words] at opens
  rw [state,len] at opens
  obtain ⟨r,B,s,E,rd,checks,memB,memS⟩ := opened_checks _ _ _ _ opens i.val mem
  have under : ((upTo passes p).foldl (track (named st.dev st.z H0 (upTo passes p) slots (M,st.v))) ([],[])).2[i.val]? =
      some (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val) := by
    unfold keyUnder
    rw [List.getElem?_eq_getElem (by rw [len]; exact i.is_lt)]; rfl
  simp only [scriptReads,List.getElem?_mapIdx,under,Option.map_some,Option.some.injEq] at rd
  subst rd
  obtain ⟨⟨cm,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = dataRun M H0 passes sts slots (origin passes.flatten
      (keyRead st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val))
  · subst e
    have key : keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val =
        keyUnder (upTo passes p) (fun _ => named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val) i.val :=
      keyUnder_congr _ _ _ _ rfl
    have slot : (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).slot (posOf (upTo passes p))
        (slotOf (upTo passes p) slots) i =
        ⟨slotWord N n (named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val)
          (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val),slotWord_lt slots _ _⟩ := by
      apply Fin.ext
      simp only [Had.slot,slotOf,posOf,key,named,slotWord,Nat.mod_mod]
    have keyMod : slotWord N n (named st.dev st.z H0 (upTo passes p) slots (M,st.v) i.val)
        (keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val) % n =
        keyUnder (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val := by
      have := keyUnder_lt (upTo passes p) (named st.dev st.z H0 (upTo passes p) slots (M,st.v)) i.val pn
        (Nat.le_trans (keyCount_upTo passes p) room)
      unfold slotWord
      rw [Nat.mul_add_mod_self_right,Nat.mod_mod,Nat.mod_eq_of_lt this]
    have first : (List.finRange R).find? (fun i' => st.z i' == st.z i) = some i := by
      cases f : (List.finRange R).find? (fun i' => st.z i' == st.z i) with
      | none => exact absurd (by simp) (List.find?_eq_none.mp f i (List.mem_finRange i))
      | some i' =>
        have := List.find?_some f
        rw [distinct (beq_iff_eq.mp this)]
    have pass : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == st.z i) = p := by
      obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
      refine (List.findIdx_eq ltp).mpr ⟨?_,fun q ltq => ?_⟩
      · rw [eq]; exact List.any_eq_true.mpr ⟨i,List.mem_finRange i,by simp⟩
      · refine Bool.eq_false_iff.mpr fun yes => ?_
        obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
        exact fresh q _ ltq (List.getElem?_eq_getElem _) i j (beq_iff_eq.mp hj)
    simp only [schemeRun,hashRun,seedOf,slotWord_lt slots,↓reduceDIte,keyMod,keyRead,swap,↓reduceIte,i.is_lt,
      Fin.is_lt,and_self,Fin.eta,pass,at_,hashOf,first,slot] at h
    simp only [Device.right,digestRight,decide_eq_true_eq]
    exact h
  · have : opensCollision M H0 commit passes sts C O slots p st = true := by
      simp only [opensCollision,collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,cm.symm⟩
    rw [this] at free
    cases free

/-- At a seed of pass p that no earlier pass has, the run's H is pass p's. ONE execution. -/
theorem hashRun_first {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) (c : Fin Z × Fin Q)
    {i : Fin R} (own : st.z i = c.1) (before : ∀ q st', q < p → sts[q]? = some st' → ∀ j, st'.z j ≠ c.1) :
    hashRun M H0 passes sts slots c = hashOf st.dev st.z H0 (upTo passes p) slots (M,st.v) c := by
  obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
  have pass : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == c.1) = p := by
    refine (List.findIdx_eq ltp).mpr ⟨?_,fun q ltq => ?_⟩
    · rw [eq]; exact List.any_eq_true.mpr ⟨i,List.mem_finRange i,by simp [own]⟩
    · refine Bool.eq_false_iff.mpr fun yes => ?_
      obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
      exact before q _ ltq (List.getElem?_eq_getElem _) j (beq_iff_eq.mp hj)
  unfold hashRun
  simp only [pass,at_]

/-- At a seed no other pass has, the run's H is pass p's. ONE execution; no assumption. -/
theorem hashRun_only {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st) (c : Fin Z × Fin Q)
    (other : ∀ q st', q ≠ p → sts[q]? = some st' → ∀ j, st'.z j ≠ c.1) :
    hashRun M H0 passes sts slots c = hashOf st.dev st.z H0 (upTo passes p) slots (M,st.v) c := by
  obtain ⟨ltp,eq⟩ := List.getElem?_eq_some_iff.mp at_
  by_cases own : ∃ i, st.z i = c.1
  · obtain ⟨i,hi⟩ := own
    exact hashRun_first M H0 passes sts slots at_ c hi fun q st' lt hq => other q st' (Nat.ne_of_lt lt) hq
  · have no : (sts.findIdx fun st' => (List.finRange R).any fun i' => st'.z i' == c.1) = sts.length :=
      List.findIdx_eq_length.mpr fun st' m' => Bool.eq_false_iff.mpr fun yes => by
        obtain ⟨j,_,hj⟩ := List.any_eq_true.mp yes
        obtain ⟨q,ltq,rfl⟩ := List.getElem_of_mem m'
        by_cases qp : q = p
        · subst qp; exact own ⟨j,by rw [← eq]; exact beq_iff_eq.mp hj⟩
        · exact other q _ qp (List.getElem?_eq_getElem ltq) j (beq_iff_eq.mp hj)
    have miss : (List.finRange R).find? (fun i => st.z i == c.1) = Option.none :=
      List.find?_eq_none.mpr fun i _ hi => own ⟨i,beq_iff_eq.mp hi⟩
    unfold hashRun
    simp [no,hashOf,miss]

/-- **H answered as one function over the passes.** On an execution on which pass p's seeds are
    distinct, its device made no early call and no later pass's read has a seed it called H at (the
    seed events `runShort` counts), every answer the device got from H is the value of `hashRun`, the
    function the verifier checks the run with, but at the seed of an earlier pass's read. ONE
    execution; no assumption. At an earlier read's seed the device is answered by H0; `charged`
    answers it there by the run's H (`answers_are_hashRun_charged`). -/
theorem answers_are_hashRun {p : Nat} {st : Stage N n R Z Q D k Load space b} (at_ : sts[p]? = some st)
    (distinct : Function.Injective st.z)
    (none : early st.z (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)) = false)
    (later : ∀ q st', p < q → sts[q]? = some st' → ∀ j,
      ∀ e ∈ (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).hashed, st'.z j ≠ e.1.2.1) :
    ∀ e ∈ (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).hashed,
      (∀ q st', q < p → sts[q]? = some st' → ∀ j, st'.z j ≠ e.1.2.1) → e.2 = hashRun M H0 passes sts slots e.1.2 := by
  intro e m earlier
  rw [answers_are_hashOf st.dev st.z H0 (upTo passes p) slots distinct (M,st.v) none e m,
    hashRun_only M H0 passes sts slots at_ e.1.2 fun q st' ne hq j =>
      (Nat.lt_or_gt_of_ne ne).elim (fun lt => earlier q st' lt hq j) (fun gt => later q st' gt hq j e m)]

end

/-- One pass alone: its run is accepted and it opens no collision of the commitment. The execution
    is x = ((M, v), coin). -/
def acceptedNoCollision {N n R Z Q D k Load space b : Nat} (dev : Device (N*n) R Z Q D k Load space b)
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
    (reveal : Oracles (N*n) Q R D → Nat → List Nat) (samples coins : Nat) (events : List Event) (C O : Nat)
    (slots : 0 < N*n) (x : Oracles (N*n) Q R D × Nat) : Bool :=
  runAccepted x.1.1 H0 commit samples coins [events] [⟨dev,z,x.1.2,x.2,reveal⟩] C O slots &&
    !opensCollision x.1.1 H0 commit [events] [⟨dev,z,x.1.2,x.2,reveal⟩] C O slots 0 ⟨dev,z,x.1.2,x.2,reveal⟩

end Constructions.ForcedReads
