import constructions.ForcedReads.Script

/-! Completeness: the honest device, which loads what it is asked and answers each read from memory, is
    accepted, at every size. ONE execution; no assumption beyond sizes and the codec being a codec. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Rounds Rounds.Execution

/-- **The sizes.** Every word the honest prover sends, and every coin, is one the wire carries at its
    width, and a sample coin opens reads of its pass. -/
structure Sizes (S : Scheme) (plan : Plan) (ω : Nat → Nat) : Prop where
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
def Names (plan : Plan) : List (Option Event) → List Nat → Nat → Bool
  | [], _, _ => true
  | some (.write j) :: es, ws, r => Names plan es (j :: ws) r
  | some (.rekey j) :: es, ws, r => ws.contains j && Names plan es ws r
  | some .read :: es, ws, r => ws.contains (plan.index r) && Names plan es ws (r+1)
  | none :: es, ws, _ => Names plan es ws 0

section
variable (S : Scheme) (plan : Plan) (ω : Nat → Nat)

/-- The openings the honest prover sends after sample coin c. -/
def honestOpens (c : Nat) (h : Held) : Option (List Nat) :=
  ((S.sample c h.reads.length).mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map List.flatten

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
  | none, h, k => ([[ω k],(honestOpens S (ω k) h).getD []],{h with reads := []})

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

/-! The honest prover's answers, event by event. -/

section
variable (S : Scheme) (plan : Plan) (es : List (Option Event)) (h : Held)

theorem hp_write (j σ : Nat) (c : List Nat) (x : List (List Nat)) : honestPassesReply S plan (some (.write j) :: es) (c :: [σ] :: x) h =
    honestPassesReply S plan es x {h with blocks := (j,plan.data h.writes,plan.salt h.writes,σ) :: h.blocks, writes := h.writes + 1} := by
  cases c <;> rfl

theorem hp_rekey (j σ B salt σ0 : Nat) (x : List (List Nat)) (l : h.blocks.lookup j = some (B,salt,σ0)) :
    honestPassesReply S plan (some (.rekey j) :: es) ([σ] :: x) h = honestPassesReply S plan es x {h with blocks := (j,B,salt,σ) :: h.blocks} := by
  simp only [honestPassesReply,l]; rfl

theorem hp_digest (j s B salt σ : Nat) (l : h.blocks.lookup j = some (B,salt,σ)) :
    honestPassesReply S plan (some .read :: es) [[j],[s]] h = some [S.hash s (S.codec.encode σ B)] := by
  simp only [honestPassesReply,l]; rfl

theorem hp_read (j s d B salt σ : Nat) (x : List (List Nat)) (l : h.blocks.lookup j = some (B,salt,σ)) :
    honestPassesReply S plan (some .read :: es) ([j] :: [s] :: [d] :: x) h =
      honestPassesReply S plan es x {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]} := by
  simp only [honestPassesReply,l]; rfl

theorem hp_close (c : Nat) (o : List Nat) (x : List (List Nat)) :
    honestPassesReply S plan (none :: es) ([c] :: o :: x) h = honestPassesReply S plan es x {h with reads := []} := by
  cases o <;> rfl

end

theorem lookup_mem' {β : Type} : ∀ {l : List (Nat × β)} {j : Nat} {b : β}, l.lookup j = some b → (j,b) ∈ l
  | [], _, _, h => by simp [List.lookup] at h
  | (k,c) :: l, j, b, h => by
    simp only [List.lookup] at h
    split at h
    · next e => simp only [Option.some.injEq] at h; subst h; simp at e; subst e; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (lookup_mem' h)

theorem honest_opens {O : Nat} (h : Held) (small : ∀ e ∈ h.reads, e.1 < 2^O ∧ e.2.1 < 2^O ∧ e.2.2 < 2^O) :
    ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) → ∃ o, ((ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map
      List.flatten) = some o ∧ ∀ x ∈ o, x < 2^O
  | [], _ => ⟨[],rfl,by simp⟩
  | t :: ts, lt => by
    obtain ⟨o,e,sm⟩ := honest_opens h small ts fun u m => lt u (List.mem_cons_of_mem _ m)
    have ti := lt t List.mem_cons_self
    obtain ⟨os,eo,rfl⟩ : ∃ os, (ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]) = some os ∧ os.flatten = o := by
      cases q : (ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]) with
      | none => rw [q] at e; cases e
      | some os => rw [q] at e; exact ⟨os,rfl,by simpa using e⟩
    have r := small h.reads[t] (List.getElem_mem ti)
    refine ⟨[h.reads[t].1,h.reads[t].2.1,h.reads[t].2.2] ++ os.flatten,?_,?_⟩
    · simp [List.mapM_cons,eo,List.getElem?_eq_getElem ti]
    · intro x m
      simp only [List.mem_append,List.mem_cons,List.mem_nil_iff,or_false] at m
      rcases m with (rfl|rfl|rfl) | m
      · exact r.1
      · exact r.2.1
      · exact r.2.2
      · exact sm x m

/-- **The honest prover's messages follow in its run.** ONE execution. -/
theorem honest_follows (S : Scheme) (plan : Plan) (ω : Nat → Nat) (sz : Sizes S plan ω) (all : List (Option Event)) :
    ∀ (es : List (Option Event)) (pre : List (List Nat)) (h : Held) (k : Nat) (ws : List Nat),
      (∀ x, honestPassesReply S plan all (pre ++ x) {} = honestPassesReply S plan es x h) →
      Names plan es ws h.reads.length = true →
      (∀ j ∈ ws, ∃ B salt σ, h.blocks.lookup j = some (B,salt,σ)) →
      (∀ e ∈ h.blocks, e.2.1 < 2^S.widths.opening ∧ e.2.2.1 < 2^S.widths.opening) →
      (∀ e ∈ h.reads, e.1 < 2^S.widths.opening ∧ e.2.1 < 2^S.widths.opening ∧ e.2.2 < 2^S.widths.opening) →
      FollowsBy (fun ms => honestPassesReply S plan all ms {}) ω pre k (es.flatMap (closedTurns S.widths)) (honestScript S plan ω es h k)
  | [], _, _, _, _, _, _, _, _, _ => trivial
  | some (.write j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,wc,wk,_⟩ := sz.widths
    simp only [List.flatMap_cons,honestScript,honestStep]
    refine ⟨by have := inv []; rw [List.append_nil] at this; exact this.trans rfl,⟨wc,by simpa using sz.commit _ _⟩,rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    refine honest_follows S plan ω sz all es _ _ (k+1) (j :: ws) (fun x => by
        rw [List.append_assoc,List.append_assoc,List.singleton_append,List.singleton_append,inv,hp_write])
      (by simpa [Names] using nm) (fun j' m => ?_) (fun e m => ?_) rs
    · by_cases e : j' = j
      · rw [e]; exact ⟨plan.data h.writes,plan.salt h.writes,ω k,by simp [List.lookup]⟩
      · obtain ⟨B,salt,σ,l⟩ := blk j' (by simpa [e] using m)
        have ne : (j' == j) = false := by simp [e]
        exact ⟨B,salt,σ,by simp only [List.lookup,ne,l]⟩
    · simp only [List.mem_cons] at m
      rcases m with rfl | m
      · exact sz.data _
      · exact bs e m
  | some (.rekey j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨B,salt,σ0,l⟩ := blk j nm.1
    have wk := sz.widths.2.2.1
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    refine honest_follows S plan ω sz all es _ _ (k+1) ws (fun x => by
        rw [List.append_assoc,List.singleton_append,inv,hp_rekey S plan es h j _ B salt σ0 x l]) nm.2 (fun j' m => ?_)
      (fun e m => ?_) rs
    · by_cases e : j' = j
      · rw [e]; exact ⟨B,salt,ω k,by simp [List.lookup]⟩
      · obtain ⟨B,salt,σ,l⟩ := blk j' m
        have ne : (j' == j) = false := by simp [e]
        exact ⟨B,salt,σ,by simp only [List.lookup,ne,l]⟩
    · simp only [List.mem_cons] at m
      rcases m with rfl | m
      · exact bs (j,B,salt,σ0) (lookup_mem' l)
      · exact bs e m
  | some .read :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨B,salt,σ,l⟩ := blk _ nm.1
    obtain ⟨wi,_,_,ws',wd,_,_⟩ := sz.widths
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨by have := inv []; rw [List.append_nil] at this; exact this.trans rfl,⟨wi,by simpa using sz.index _⟩,rfl,⟨ws',by simpa using (sz.coins k).2.1⟩,?_,
      ⟨wd,by simpa using sz.hash _ _⟩,?_⟩
    · show honestPassesReply S plan all _ {} = _
      rw [List.append_assoc,List.singleton_append,inv,hp_digest S plan es h _ _ B salt σ l]
    · refine honest_follows S plan ω sz all es _ _ (k+1) ws (fun x => by
        rw [List.append_assoc,List.append_assoc,List.append_assoc,List.singleton_append,List.singleton_append,
          List.singleton_append,inv,hp_read S plan es h _ _ _ B salt σ x l]) (by simpa using nm.2) blk bs (fun e m => ?_)
      simp only [List.mem_append,List.mem_singleton] at m
      rcases m with m | rfl
      · exact rs e m
      · have := bs _ (lookup_mem' l)
        exact ⟨this.1,this.2,sz.encode _ _⟩
  | none :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,_,_,_,_,wn,wo⟩ := sz.widths
    obtain ⟨o,e,sm⟩ := honest_opens h rs _ (sz.sample (ω k) h.reads.length)
    have eo : honestOpens S (ω k) h = some o := e
    simp only [List.flatMap_cons,honestScript,honestStep,eo,Option.getD_some]
    refine ⟨rfl,⟨wn,by simpa using (sz.coins k).2.2⟩,?_,⟨wo,sm⟩,?_⟩
    · show honestPassesReply S plan all _ {} = _
      rw [inv]; exact e
    · refine honest_follows S plan ω sz all es _ _ (k+1) ws (fun x => by
        rw [List.append_assoc,List.append_assoc,List.singleton_append,List.singleton_append,inv,hp_close])
        (by simpa [Names] using nm) blk bs (by simp)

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

theorem honest_opened (h : Held) (v : View) (ra : ReadsAgree S h v) :
    ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) → ∃ o, ((ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map
      List.flatten) = some o ∧ opened S v.reads ts o = true
  | [], _ => ⟨[],rfl,rfl⟩
  | t :: ts, lt => by
    obtain ⟨o,e,op⟩ := honest_opened h v ra ts fun u m => lt u (List.mem_cons_of_mem _ m)
    have ti := lt t List.mem_cons_self
    obtain ⟨os,eo,rfl⟩ : ∃ os, (ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]) = some os ∧ os.flatten = o := by
      cases q : (ts.mapM fun t => h.reads[t]?.map fun (B,salt,E) => [B,salt,E]) with
      | none => rw [q] at e; cases e
      | some os => rw [q] at e; exact ⟨os,rfl,by simpa using e⟩
    have vi : t < v.reads.length := ra.1 ▸ ti
    obtain ⟨en,ec,ed⟩ := ra.2 t v.reads[t] h.reads[t] (List.getElem?_eq_getElem vi) (List.getElem?_eq_getElem ti)
    refine ⟨[h.reads[t].1,h.reads[t].2.1,h.reads[t].2.2] ++ os.flatten,?_,?_⟩
    · simp [List.mapM_cons,eo,List.getElem?_eq_getElem ti]
    · simp only [List.cons_append,List.nil_append,opened,List.getElem?_eq_getElem vi,Option.any_some,op,Bool.and_true]
      rw [Read.checks_iff]
      exact ⟨⟨ec,by rw [← en]; exact ed⟩,en⟩

/-- **The verifier reads the honest pass.** Its view of the honest messages of a pass's events holds the
    honest prover's blocks and reads. ONE execution. -/
theorem honest_view (plan : Plan) (ω : Nat → Nat) : ∀ (es : List Event) (tail : List (Option Event)) (h : Held) (k : Nat)
    (v : View) (ws : List Nat) (x : List (List Nat)), Agrees S h v → ReadsAgree S h v →
    (∀ j ∈ ws, ∃ B salt σ, h.blocks.lookup j = some (B,salt,σ)) → Names plan (es.map some ++ tail) ws h.reads.length = true →
    ∃ v' ws', view es (honestScript S plan ω (es.map some) h k ++ x) v = some (v',x) ∧
      Agrees S (honestHeld S plan ω (es.map some) h k) v' ∧ ReadsAgree S (honestHeld S plan ω (es.map some) h k) v' ∧
      (∀ j ∈ ws', ∃ B salt σ, (honestHeld S plan ω (es.map some) h k).blocks.lookup j = some (B,salt,σ)) ∧
      Names plan tail ws' (honestHeld S plan ω (es.map some) h k).reads.length = true
  | [], _, _, _, v, ws, _, ag, ra, blk, nm => ⟨v,ws,rfl,ag,ra,blk,nm⟩
  | .write j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,honestScript,honestHeld,honestStep,List.cons_append,List.nil_append]
    refine honest_view plan ω es tail _ (k+1) _ (j :: ws) x (fun j' B salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) (fun j' m => ?_) (by simpa [Names] using nm)
    · by_cases e : j' = j
      · rw [e] at l ⊢; simp [List.lookup] at l ⊢; obtain ⟨rfl,rfl,rfl⟩ := l; exact ⟨rfl,rfl⟩
      · have ne : (j' == j) = false := by simp [e]
        simp only [List.lookup,ne] at l ⊢
        exact ag j' B salt σ l
    · by_cases e : j' = j
      · rw [e]; exact ⟨plan.data h.writes,plan.salt h.writes,ω k,by simp [List.lookup]⟩
      · obtain ⟨B,salt,σ,l⟩ := blk j' (by simpa [e] using m)
        have ne : (j' == j) = false := by simp [e]
        exact ⟨B,salt,σ,by simp only [List.lookup,ne,l]⟩
  | .rekey j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨B0,salt0,σ0,l0⟩ := blk j nm.1
    simp only [List.map_cons,honestScript,honestHeld,honestStep,l0,List.cons_append,List.nil_append]
    refine honest_view plan ω es tail _ (k+1) _ ws x (fun j' B salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) (fun j' m => ?_) nm.2
    · by_cases e : j' = j
      · rw [e] at l ⊢
        simp only [List.lookup,beq_self_eq_true,Option.some.injEq,Prod.mk.injEq] at l ⊢
        obtain ⟨h1,h2,h3⟩ := l
        subst h1 h2 h3
        exact ⟨(ag j _ _ σ0 l0).1,rfl⟩
      · have ne : (j' == j) = false := by simp [e]
        simp only [List.lookup,ne] at l ⊢
        exact ag j' B salt σ l
    · by_cases e : j' = j
      · rw [e]; exact ⟨B0,salt0,ω k,by simp [List.lookup]⟩
      · obtain ⟨B,salt,σ,l⟩ := blk j' m
        have ne : (j' == j) = false := by simp [e]
        exact ⟨B,salt,σ,by simp only [List.lookup,ne,l]⟩
  | .read :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨B,salt,σ,l⟩ := blk _ nm.1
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
theorem honest_accepts (S : Scheme) (plan : Plan) (ω : Nat → Nat) (sample : ∀ c n, ∀ t ∈ S.sample c n, t < n) :
    ∀ (passes : List (List Event)) (h : Held) (k : Nat) (v : View) (ws : List Nat), h.reads = [] → Agrees S h v →
      (∀ j ∈ ws, ∃ B salt σ, h.blocks.lookup j = some (B,salt,σ)) → Names plan (closed passes) ws 0 = true →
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
    obtain ⟨o,eo,op⟩ := honest_opened S h' v' ra' _ (sample (ω (k + (es.map some).length)) h'.reads.length)
    have eo' : honestOpens S (ω (k + (es.map some).length)) h' = some o := eo
    unfold acceptsPasses
    simp only [honestScript,honestStep,eo',Option.getD_some,List.cons_append,List.nil_append] at e ⊢
    rw [e]
    simp only [Bool.and_eq_true]
    refine ⟨by rw [ra'.1]; exact op,?_⟩
    exact honest_accepts S plan ω sample ps _ _ v' ws' rfl ag' blk' (by simpa [Names] using nm')

/-- A chain of turns closed by a test of the verifier gives the test's verdict on its turns' messages. -/
theorem chain_verdict (σ : Strategy) (ω : Nat → Nat) (acts : List (∀ n, Action Ask n)) (check : List Message → Bool)
    (ms : List Message) (said_ : (said (acts.foldl (turn σ "prover" (coins ω)) [])).mapM id = some ms) :
    ((σ.play "prover" (coins ω) (chain 0 (acts ++ [fun _ => .test "verifier" fun xs => check xs.tail]))
      (fun _ => some [])).run []).1 () = some [check ms] := by
  have run := (play_eq_turns σ "prover" (coins ω) (acts ++ [fun _ => .test "verifier" fun xs => check xs.tail])).2
  rw [run,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn]
  have len' : (said (acts.foldl (turn σ "prover" (coins ω)) [])).length = acts.length := by
    simpa [said] using length_said_turns σ "prover" (coins ω) acts []
  rw [List.length_append,List.length_singleton,List.getElem?_cons_succ,
    List.getElem?_append_right (by rw [len']; exact Nat.le_refl _),len',Nat.sub_self]
  simp only [List.getElem?_cons_zero,Option.join_some,reply]
  generalize acts.foldl (turn σ "prover" (coins ω)) [] = L at said_ ⊢
  simp [StateT.run,said_,record_fst,Action.test,Action.respond,PrivateInput.respond]
  rfl

/-- **Completeness: the honest prover is accepted**, at every size. The honest device loads each block
    it is asked to write, keeps its data, salt and key, and answers each read with H of the read's
    seed and the block's encoding under its key in use; after each pass's sample coin it opens the
    sampled reads. For any passes, any plan that names only blocks it has written, and any coins,
    its run of Core's graph over the passes is accepted. ONE execution. Hypotheses: sizes (`Sizes`:
    the wire carries every word and coin, and a sample names reads of its pass); the codec is a
    codec (a field of `Codec`: decoding inverts encoding); the plan names written blocks (`Names`,
    what the honest prover is given). -/
theorem honest_accepted (S : Scheme) (passes : List (List Event)) (plan : Plan) (ω : Nat → Nat)
    (sizes : Sizes S plan ω) (names : Names plan (closed passes) [] 0 = true) :
    passVerdict S passes (honestPasses S passes plan) ω = some [true] := by
  let wd := passWidths S.widths passes
  let A : ∀ n, Action Ask n := fun n => ⟨"prover",.ask (.plan "prover"),fun plan xs => (honestPassesReply S plan (closed passes)
    (decs wd xs.tail) {}).map (encAt wd xs.tail)⟩
  let L := honestScript S plan ω (closed passes) {} 0
  have f := honest_follows S plan ω sizes (closed passes) (closed passes) [] {} 0 [] (fun _ => rfl) names
    (fun j m => by simp at m) (by simp) (by simp)
  rw [closed_turns] at f
  have run := follows_said_by wd A (fun _ => rfl) (honestPasses S passes plan)
    (fun ms => honestPassesReply S plan (closed passes) ms {}) ω
    (fun d pre m fits e => by
      change Fits (passWidths S.widths passes) pre at fits
      simp only [honestPasses,List.getLast?_append,List.getLast?_singleton,Option.some_or,Option.bind_some,
        List.tail_cons]
      show Option.map (encAt (passWidths S.widths passes) (encs (passWidths S.widths passes) pre))
          (honestPassesReply S plan (closed passes) (decs (passWidths S.widths passes) (encs (passWidths S.widths passes) pre)) {}) =
        some (enc ((passWidths S.widths passes).getD pre.length 0) m)
      rw [decs_encs fits,e]
      simp [encAt,length_encs])
    (passes.flatMap (wturns S.widths)) L [] [] rfl (by simp [wd,passWidths_wturns]) rfl (fun i m h => by simp at h) f
  have fits : Fits wd L := by
    simpa using f.fits (wd := wd) (by simp [wd,passWidths_wturns]) (fun i m h => by simp at h)
  rw [List.nil_append,passTurns_wturns] at run
  have moves : (passTurns passes).map (fun prover => if prover then A else coinTurn wd "verifier") =
      movesOf wd A (passTurns passes) := rfl
  unfold passVerdict passGraph
  rw [moves]
  have v := chain_verdict (honestPasses S passes plan) ω (movesOf wd A (passTurns passes))
    (fun ms => acceptsPasses S passes (decs wd ms) {}) (encs wd L) (by rw [run]; exact mapM_some _)
  refine v.trans ?_
  simp only [decs_encs fits]
  congr 2
  exact honest_accepts S plan ω sizes.sample passes {} 0 {} [] rfl (fun j B salt σ l => by simp [List.lookup] at l)
    (fun j m => by simp at m) names

end Constructions.ForcedReads
