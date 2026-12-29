import constructions.ForcedReads.Seeds

/-! The script of a scripted prover over the passes: its messages follow from the declared events,
    pass after pass, and the verifier's check on them is, in each pass, its check of the pass's
    openings against the pass's reads. ONE execution throughout. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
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

/-- What a pass's messages say: the block each read names, its digest and its seed, the pass's sample
    coin and the words opened after a coin. -/
structure PassMessages where
  d : Nat → Nat := fun _ => 0
  blk : Nat → Nat := fun _ => 0
  sd : Nat → Nat := fun _ => 0
  coin : Nat := 0
  reveal : Nat → List Nat := fun _ => []

section
variable (c : Nat → Nat) (κ : Nat → Nat → Nat)

/-- The messages of the passes, in order: each pass's events', its sample coin, its openings. `ks`: the
    keys in use when they start. The write that draws key number u commits with `c u`. -/
def passScript : List (List Event × PassMessages) → List (Nat × Nat) → List (List Nat)
  | [], _ => []
  | (es,w) :: ps, ks => script c κ w.d w.blk w.sd es (ks,[]) ++ [[w.coin],w.reveal w.coin] ++ passScript ps (drawn es ks)

/-- The verifier's coins among them. -/
def passCoins : List (List Event × PassMessages) → List (Nat × Nat) → List Nat
  | [], _ => []
  | (es,w) :: ps, ks => coinWords κ w.blk w.sd es (ks,[]) ++ [w.coin] ++ passCoins ps (drawn es ks)

/-- The prover's next message from the messages so far, k keys drawn before these passes. -/
def passAnswer : List (List Event × PassMessages) → Nat → List (List Nat) → List Nat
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
    (wc : ∀ j, InWidth W.commitment [c j]) (wk : ∀ j k, InWidth W.key [κ j k]) :
    ∀ (ps : List (List Event × PassMessages)) (ks : List (Nat × Nat)) (pre : List (List Nat)) (k : Nat),
      (∀ x, f (pre ++ x) = passAnswer c ps ks.length x) →
      (∀ i w, (passCoins κ ps ks)[i]? = some w → ω (k+i) = w) →
      (∀ p ∈ ps, p.1.count .read ≤ R ∧ (∀ r, r < R → InWidth W.index [p.2.blk r]) ∧ (∀ r, r < R → InWidth W.seed [p.2.sd r]) ∧
        (∀ r, InWidth W.digest [p.2.d r]) ∧ InWidth W.coin [p.2.coin] ∧ InWidth W.opening (p.2.reveal p.2.coin)) →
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
theorem view_passes (S : Scheme) (og : Nat → Nat) : ∀ (ps : List (List Event × PassMessages)) (ks : List (Nat × Nat))
    (o : List Nat) (v0 : View), og = (fun u => (origins (ps.flatMap (·.1)) ks o).getD u 0) → Tracks c κ og (ks,[]) o v0 →
    acceptsPasses S (ps.map (·.1)) (passScript c κ ps ks) v0 = true →
    ∀ (p : Nat) (es : List Event) (w : PassMessages), ps[p]? = some (es,w) →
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
  obtain ⟨ms,said,pass⟩ := chain_accepted (by decide) _ _ ok
  change acceptsPasses S passes (decs (widthAt (passWidths S.widths passes)) ms) {} = true at pass
  have run := follows_said (passWidths S.widths passes)
    (fun n => (⟨"prover",.ask (.plan "prover"),fun plan xs => (honestPassesReply S plan (closed passes)
      (decs (widthAt (passWidths S.widths passes)) xs.tail) {}).map (encAt (passWidths S.widths passes) xs.tail)⟩ : Action Ask n))
    (fun _ => rfl) answer ω (passes.flatMap (wturns S.widths)) L [] [] rfl
    (by simp [passWidths_wturns]) rfl (fun i m h => by simp at h) follows
  have fits : Fits (passWidths S.widths passes) L := by
    simpa using follows.fits (wd := passWidths S.widths passes) (by simp [passWidths_wturns]) (fun i m h => by simp at h)
  rw [passTurns_wturns] at run
  have same := congrArg (·.mapM id) (run.symm.trans said)
  simp only [mapM_map_some,Option.some.injEq,List.nil_append] at same
  rw [← same,decs_encs fits] at pass
  exact pass

end Constructions.ForcedReads
