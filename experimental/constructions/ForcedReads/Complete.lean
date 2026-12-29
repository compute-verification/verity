import constructions.ForcedReads.Script

/-! Completeness: the honest device, which loads what it is asked and answers each read from memory, is
    accepted, at every size. ONE execution; no assumption beyond sizes and the codec being a codec. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution

/-- **The sizes.** Every word the honest prover sends, and every coin, is one the wire carries at its
    width, and a sample coin opens reads of its pass. -/
structure Sizes (S : Scheme) (plan : Witness) (ω : Nat → Nat) : Prop where
  widths : 0 < S.widths.index ∧ 0 < S.widths.commitment ∧ 0 < S.widths.key ∧ 0 < S.widths.seed ∧
    0 < S.widths.digest ∧ 0 < S.widths.coin ∧ 0 < S.widths.opening
  commit : ∀ B salt, S.commit B salt < 2^S.widths.commitment
  hash : ∀ s E, S.hash s E < 2^S.widths.digest
  encode : ∀ σ B, S.codec.encode σ B < 2^S.widths.opening
  data : ∀ i, plan.data i < 2^S.widths.opening ∧ plan.salt i < 2^S.widths.opening
  index : ∀ i, plan.index i < 2^S.widths.index
  coins : ∀ i, ω i < 2^S.widths.key ∧ ω i < 2^S.widths.seed ∧ ω i < 2^S.widths.coin
  sample : ∀ c n, ∀ t ∈ S.sample c n, t < n

/-- The honest plan names only blocks it has written: each re-key's block and each read's (by the
    read's number in its pass). `ws`: the blocks written so far. -/
def Names (plan : Witness) : List (Option Event) → List Nat → Nat → Bool
  | [], _, _ => true
  | some (.write j) :: es, ws, r => Names plan es (j :: ws) r
  | some (.rekey j) :: es, ws, r => ws.contains j && Names plan es ws r
  | some .read :: es, ws, r => ws.contains (plan.index r) && Names plan es ws (r+1)
  | none :: es, ws, _ => Names plan es ws 0

section
variable (S : Scheme) (plan : Witness) (ω : Nat → Nat)

/-- One event of the honest run, under coin k: its messages and what the honest prover holds after. -/
def honestStep : Option Event → Held → Nat → List (List Nat) × Held
  | some (.write j), h, k => ([[S.commit (plan.data h.writes) (plan.salt h.writes)],[ω k]],
      {h with blocks := (j,plan.data h.writes,plan.salt h.writes,ω k) :: h.blocks, writes := h.writes + 1})
  | some (.rekey j), h, k => ([[ω k]],match h.blocks.lookup j with
      | some (B,salt,_) => {h with blocks := (j,B,salt,ω k) :: h.blocks}
      | none => h)
  | some .read, h, k => match h.blocks.lookup (plan.index h.reads.length) with
      | some (B,salt,σ) => ([[plan.index h.reads.length],[ω k],[S.hash (ω k) (S.codec.encode σ B)]],
          {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]})
      | none => ([],h)
  | none, h, k => ([[ω k],(h.openings (S.sample (ω k) h.reads.length)).getD []],{h with reads := []})

/-- The honest run's messages, coin k first. -/
def honestScript : List (Option Event) → Held → Nat → List (List Nat)
  | [], _, _ => []
  | e :: es, h, k => (honestStep S plan ω e h k).1 ++ honestScript es (honestStep S plan ω e h k).2 (k+1)

/-- What the honest prover holds after the events. -/
def honestHeld : List (Option Event) → Held → Nat → Held
  | [], h, _ => h
  | e :: es, h, k => honestHeld es (honestStep S plan ω e h k).2 (k+1)

theorem honestScript_append : ∀ (a b : List (Option Event)) (h : Held) (k : Nat),
    honestScript S plan ω (a ++ b) h k = honestScript S plan ω a h k ++ honestScript S plan ω b (honestHeld S plan ω a h k) (k + a.length)
  | [], _, _, _ => rfl
  | e :: a, b, h, k => by
    simp only [List.cons_append,honestScript,honestHeld,honestScript_append a b,List.append_assoc,List.length_cons]
    rw [Nat.add_assoc,Nat.add_comm 1]

end

/-- The turns of the events with their widths, a pass's close as its sample coin and openings. -/
def closedTurns (W : Widths) : Option Event → List (Bool × Nat)
  | some e => e.turns.zip (e.widths W)
  | none => [(false,W.coin),(true,W.opening)]

theorem closed_turns (W : Widths) (passes : List (List Event)) :
    (closed passes).flatMap (closedTurns W) = passes.flatMap (wturns W) := by
  induction passes with
  | nil => rfl
  | cons es ps ih =>
    simp only [closed,List.flatMap_cons] at ih ⊢
    rw [List.flatMap_append,ih,wturns,List.flatMap_append,List.flatMap_map]
    rfl

/-- The openings of reads that exist. -/
theorem honest_opens (h : Held) : ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) →
    h.openings ts = some (ts.flatMap fun t => let e := h.reads.getD t (0,0,0); [e.1,e.2.1,e.2.2])
  | [], _ => rfl
  | t :: ts, lt => by
    have ih := honest_opens h ts fun u m => lt u (List.mem_cons_of_mem _ m)
    simp only [Held.openings,Option.map_eq_some_iff] at ih
    obtain ⟨os,eo,eq⟩ := ih
    simp [Held.openings,List.mapM_cons,eo,eq,List.getElem?_eq_getElem (lt t List.mem_cons_self)]

/-- A block written stays written when another entry is put before its own. -/
theorem written_cons {β : Type} {l : List (Nat × β)} {ws : List Nat} (blk : ∀ j ∈ ws, ∃ e, l.lookup j = some e) (j : Nat) (b : β) :
    ∀ j' ∈ j :: ws, ∃ e, List.lookup j' ((j,b) :: l) = some e := fun j' m => by
  rw [List.lookup_cons]
  split
  · exact ⟨b,rfl⟩
  · next ne => exact blk j' ((List.mem_cons.mp m).resolve_left (by simpa using ne))

/-- **The honest prover's messages follow in its run.** ONE execution. -/
theorem honest_follows (S : Scheme) (plan : Witness) (ω : Nat → Nat) (sz : Sizes S plan ω) (all : List (Option Event)) :
    ∀ (es : List (Option Event)) (pre : List (List Nat)) (h : Held) (k : Nat) (ws : List Nat),
      (∀ x, honestReply S plan all (pre ++ x) {} = honestReply S plan es x h) →
      Names plan es ws h.reads.length = true → (∀ j ∈ ws, ∃ e, h.blocks.lookup j = some e) →
      (∀ e ∈ h.blocks, e.2.1 < 2^S.widths.opening ∧ e.2.2.1 < 2^S.widths.opening) →
      (∀ e ∈ h.reads, e.1 < 2^S.widths.opening ∧ e.2.1 < 2^S.widths.opening ∧ e.2.2 < 2^S.widths.opening) →
      Follows (fun ms => honestReply S plan all ms {}) ω pre k (es.flatMap (closedTurns S.widths)) (honestScript S plan ω es h k)
  | [], _, _, _, _, _, _, _, _, _ => trivial
  | some (.write j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,wc,wk,_⟩ := sz.widths
    refine ⟨by simpa [honestReply] using inv [],⟨wc,by simpa using sz.commit _ _⟩,rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    exact honest_follows S plan ω sz all es _ _ (k+1) (j :: ws)
      (fun x => by simp only [List.append_assoc,List.singleton_append,inv]; rfl)
      nm (written_cons blk j _) (List.forall_mem_cons.mpr ⟨sz.data _,bs⟩) rs
  | some (.rekey j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨B,salt,σ0⟩,l⟩ := blk j nm.1
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨rfl,⟨sz.widths.2.2.1,by simpa using (sz.coins k).1⟩,?_⟩
    exact honest_follows S plan ω sz all es _ _ (k+1) ws
      (fun x => by simp only [List.append_assoc,List.cons_append,List.nil_append,inv,honestReply,l]; rfl)
      nm.2 (fun j' m => written_cons blk j _ j' (List.mem_cons_of_mem _ m))
      (List.forall_mem_cons.mpr ⟨bs (j,B,salt,σ0) (lookup_mem l),bs⟩) rs
  | some .read :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨B,salt,σ⟩,l⟩ := blk _ nm.1
    obtain ⟨wi,_,_,ws',wd,_,_⟩ := sz.widths
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨by simpa [honestReply] using inv [],⟨wi,by simpa using sz.index _⟩,rfl,⟨ws',by simpa using (sz.coins k).2.1⟩,
      by simp only [List.append_assoc,List.cons_append,List.nil_append,inv,honestReply,l]; rfl,⟨wd,by simpa using sz.hash _ _⟩,?_⟩
    exact honest_follows S plan ω sz all es _ _ (k+1) ws
      (fun x => by simp only [List.append_assoc,List.cons_append,List.nil_append,inv,honestReply,l]; rfl)
      (by simpa using nm.2) blk bs (List.forall_mem_append.mpr ⟨rs,by
        have := bs _ (lookup_mem l); simpa using ⟨this.1,this.2,sz.encode _ _⟩⟩)
  | none :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,_,_,_,_,wn,wo⟩ := sz.widths
    have within := sz.sample (ω k) h.reads.length
    have e := honest_opens h _ within
    simp only [List.flatMap_cons,honestScript,honestStep,e,Option.getD_some]
    refine ⟨rfl,⟨wn,by simpa using (sz.coins k).2.2⟩,by simp only [inv]; exact e,⟨wo,fun x m => ?_⟩,?_⟩
    · obtain ⟨t,mt,m⟩ := List.mem_flatMap.mp m
      have r := rs _ (List.getElem_mem (within t mt))
      simp only [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (within t mt),Option.getD_some,List.mem_cons,
        List.mem_nil_iff,or_false] at m
      rcases m with rfl | rfl | rfl
      · exact r.1
      · exact r.2.1
      · exact r.2.2
    · exact honest_follows S plan ω sz all es _ _ (k+1) ws
        (fun x => by simp only [List.append_assoc,List.singleton_append,inv]; rfl) (by simpa [Names] using nm) blk bs (by simp)

/-! What the verifier reads off the honest run. -/

section
variable (S : Scheme)

/-- The view holds the commitment and key of each block the honest prover holds. -/
def Agrees (h : Held) (v : View) : Prop :=
  ∀ j B salt σ, h.blocks.lookup j = some (B,salt,σ) → v.data.lookup j = some (S.commit B salt) ∧ v.keys.lookup j = some σ

/-- The view's reads are the honest prover's: each opened data and salt the read's commitment holds,
    the encoding the data's under the read's key, and the digest H of the read's seed and it. -/
def ReadsAgree (h : Held) (v : View) : Prop :=
  v.reads.length = h.reads.length ∧ ∀ (i : Nat) (r : Read) (e : Nat × Nat × Nat), v.reads[i]? = some r → h.reads[i]? = some e →
    e.2.2 = S.codec.encode r.key e.1 ∧ r.commitment = S.commit e.1 e.2.1 ∧ r.digest = S.hash r.seed e.2.2

theorem honest_opened (h : Held) (v : View) (ra : ReadsAgree S h v) : ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) →
    opened S v.reads ts (ts.flatMap fun t => let e := h.reads.getD t (0,0,0); [e.1,e.2.1,e.2.2]) = true
  | [], _ => rfl
  | t :: ts, lt => by
    have ti := lt t List.mem_cons_self
    have vi : t < v.reads.length := ra.1 ▸ ti
    obtain ⟨en,ec,ed⟩ := ra.2 t v.reads[t] h.reads[t] (List.getElem?_eq_getElem vi) (List.getElem?_eq_getElem ti)
    have check := (Read.checks_iff S _ _ _ _).mpr ⟨⟨ec,by rw [← en]; exact ed⟩,en⟩
    have := honest_opened h v ra ts fun u m => lt u (List.mem_cons_of_mem _ m)
    unfold opened at this ⊢
    simpa [eachOpened,List.getElem?_eq_getElem vi,List.getElem?_eq_getElem ti,check] using this

/-- A block's entry put first, on both sides, keeps the view holding what the honest prover holds. -/
theorem Agrees.cons {h h' : Held} {v v' : View} (ag : Agrees S h v) {j B salt σ : Nat}
    (blocks : h'.blocks = (j,B,salt,σ) :: h.blocks) (keys : v'.keys = (j,σ) :: v.keys)
    (own : v'.data.lookup j = some (S.commit B salt)) (rest : ∀ j', j' ≠ j → v'.data.lookup j' = v.data.lookup j') :
    Agrees S h' v' := fun j' B' salt' σ' l => by
  rw [blocks,List.lookup_cons] at l
  rw [keys,List.lookup_cons]
  split at l
  · next e => cases l; rw [beq_iff_eq.mp e]; exact ⟨own,by simp⟩
  · next ne => rw [rest j' (by simpa using ne)]; simpa [ne] using ag j' B' salt' σ' l

/-- **The verifier reads the honest pass.** Its view of the honest messages of a pass's events holds the
    honest prover's blocks and reads. ONE execution. -/
theorem honest_view (plan : Witness) (ω : Nat → Nat) : ∀ (es : List Event) (tail : List (Option Event)) (h : Held) (k : Nat)
    (v : View) (ws : List Nat) (x : List (List Nat)), Agrees S h v → ReadsAgree S h v →
    (∀ j ∈ ws, ∃ e, h.blocks.lookup j = some e) → Names plan (es.map some ++ tail) ws h.reads.length = true →
    ∃ v' ws', view es (honestScript S plan ω (es.map some) h k ++ x) v = some (v',x) ∧
      Agrees S (honestHeld S plan ω (es.map some) h k) v' ∧ ReadsAgree S (honestHeld S plan ω (es.map some) h k) v' ∧
      (∀ j ∈ ws', ∃ e, (honestHeld S plan ω (es.map some) h k).blocks.lookup j = some e) ∧
      Names plan tail ws' (honestHeld S plan ω (es.map some) h k).reads.length = true
  | [], _, _, _, v, ws, _, ag, ra, blk, nm => ⟨v,ws,rfl,ag,ra,blk,nm⟩
  | .write j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm =>
    honest_view plan ω es tail _ (k+1) _ (j :: ws) x (ag.cons S rfl rfl (by simp) fun j' ne => by simp [List.lookup_cons,beq_eq_false_iff_ne.mpr ne]) ra
      (written_cons blk j _) nm
  | .rekey j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨B0,salt0,σ0⟩,l0⟩ := blk j nm.1
    simp only [List.map_cons,honestScript,honestHeld,honestStep,l0,List.cons_append,List.nil_append]
    exact honest_view plan ω es tail _ (k+1) _ ws x (ag.cons S rfl rfl (ag j _ _ σ0 l0).1 fun _ _ => rfl) ra
      (fun j' m => written_cons blk j _ j' (List.mem_cons_of_mem _ m)) nm.2
  | .read :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨B,salt,σ⟩,l⟩ := blk _ nm.1
    obtain ⟨dc,dk⟩ := ag _ B salt σ l
    simp only [List.map_cons,honestScript,honestHeld,honestStep,l,List.cons_append,List.nil_append]
    have step : view (.read :: es) ([plan.index h.reads.length] :: [ω k] :: [S.hash (ω k) (S.codec.encode σ B)] ::
        (honestScript S plan ω (es.map some) {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]} (k+1) ++ x)) v =
        view es (honestScript S plan ω (es.map some) {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]} (k+1) ++ x)
          {v with reads := v.reads ++ [⟨plan.index h.reads.length,S.commit B salt,σ,ω k,S.hash (ω k) (S.codec.encode σ B)⟩]} := by
      simp only [view,dc,dk]; rfl
    rw [step]
    refine honest_view plan ω es tail _ (k+1) _ ws x ag ⟨by simp [ra.1],fun i r e vr hr => ?_⟩ blk (by simpa using nm.2)
    by_cases lt : i < v.reads.length
    · rw [List.getElem?_append_left lt] at vr
      rw [List.getElem?_append_left (ra.1 ▸ lt)] at hr
      exact ra.2 i r e vr hr
    · have eq : i = v.reads.length := by
        have := (List.getElem?_eq_some_iff.mp vr).1; simp at this; omega
      subst eq
      simp only [List.getElem?_append_right (Nat.le_refl _),Nat.sub_self,List.getElem?_cons_zero,Option.some.injEq] at vr
      rw [ra.1,List.getElem?_append_right (Nat.le_refl _),Nat.sub_self] at hr
      simp only [List.getElem?_cons_zero,Option.some.injEq] at hr
      subst vr hr
      exact ⟨rfl,rfl,rfl⟩

end

/-- **The verifier's check passes on the honest messages.** ONE execution. -/
theorem honest_accepts (S : Scheme) (plan : Witness) (ω : Nat → Nat) (sample : ∀ c n, ∀ t ∈ S.sample c n, t < n) :
    ∀ (passes : List (List Event)) (h : Held) (k : Nat) (v : View) (ws : List Nat), h.reads = [] → Agrees S h v →
      (∀ j ∈ ws, ∃ e, h.blocks.lookup j = some e) → Names plan (closed passes) ws 0 = true →
      acceptsPasses S passes (honestScript S plan ω (closed passes) h k) v = true
  | [], _, _, _, _, _, _, _, _ => rfl
  | es :: ps, h, k, v, ws, none_, ag, blk, nm => by
    have cl : closed (es :: ps) = es.map some ++ (none :: closed ps) := by simp [closed]
    rw [cl] at nm ⊢
    rw [honestScript_append]
    obtain ⟨v',ws',e,ag',ra',blk',nm'⟩ := honest_view S plan ω es (none :: closed ps) h k {v with reads := []} ws
      (honestScript S plan ω (none :: closed ps) (honestHeld S plan ω (es.map some) h k) (k + (es.map some).length)) ag
      ⟨by simp [none_],fun i r e vr => by simp at vr⟩ blk (by rw [none_]; exact nm)
    generalize honestHeld S plan ω (es.map some) h k = h' at e ag' ra' blk' nm' ⊢
    have within := sample (ω (k + (es.map some).length)) h'.reads.length
    have eo := honest_opens h' _ within
    have op := honest_opened S h' v' ra' _ within
    unfold acceptsPasses
    simp only [honestScript,honestStep,eo,Option.getD_some,List.cons_append,List.nil_append] at e ⊢
    rw [e]
    simp only [Bool.and_eq_true]
    refine ⟨by rw [ra'.1]; exact op,?_⟩
    exact honest_accepts S plan ω sample ps _ _ v' ws' rfl ag' blk' (by simpa [Names] using nm')

/-- **Completeness: the honest prover is accepted**, at every size. The honest device loads each block
    it is asked to write, keeps its data, salt and key, and answers each read with H of the read's
    seed and the block's encoding under its key in use; after each pass's sample coin it opens the
    sampled reads. For any passes, any plan that names only blocks it has written, and any coins,
    its run of Core's graph over the passes is accepted. ONE execution. Hypotheses: sizes (`Sizes`:
    the wire carries every word and coin, and a sample names reads of its pass); the codec is a
    codec (a field of `Codec`: decoding inverts encoding); the plan names written blocks (`Names`,
    what the honest prover is given). -/
theorem complete (S : Scheme) (passes : List (List Event)) (plan : Witness) (ω : Nat → Nat)
    (sizes : Sizes S plan ω) (names : Names plan (closed passes) [] 0 = true) :
    passVerdict S passes (honestPasses S passes plan) ω = some [true] := by
  have f := honest_follows S plan ω sizes (closed passes) (closed passes) [] {} 0 [] (fun _ => rfl) names
    (fun j m => by simp at m) (by simp) (by simp)
  rw [closed_turns] at f
  refine (follows_verdict S passes _ ω _ f).trans (congrArg (fun b => some [b]) ?_)
  exact honest_accepts S plan ω sizes.sample passes {} 0 {} [] rfl (fun j B salt σ l => by simp [List.lookup] at l)
    (fun j m => by simp at m) names

end Constructions.ForcedReads
