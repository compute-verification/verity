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
  widths : 0 < S.widths.index ∧ 0 < S.widths.commitment ∧ 0 < S.widths.key ∧ 0 < S.widths.challenge ∧
    0 < S.widths.digest ∧ 0 < S.widths.coin ∧ 0 < S.widths.opening
  commit : ∀ B salt, S.commit B salt < 2^S.widths.commitment
  hash : ∀ s E, S.hash s E < 2^S.widths.digest
  encode : ∀ σ B, S.codec.encode σ B < 2^S.widths.opening
  data : ∀ i, plan.data i < 2^S.widths.opening ∧ plan.salt i < 2^S.widths.opening
  index : ∀ i, plan.index i < 2^S.widths.index
  coins : ∀ i, ω i < 2^S.widths.key ∧ ω i < 2^S.widths.challenge ∧ ω i < 2^S.widths.coin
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
      h.write S plan j (ω k))
  | some (.rekey j), h, k => ([[ω k]],match h.blocks.lookup j with
      | some (E,salt,σ) => h.rekey S j E salt σ (ω k)
      | none => h)
  | some .read, h, k => match h.blocks.lookup (plan.index h.reads.length) with
      | some (E,salt,σ) =>
        let (B,d) := S.codec.read S.hash σ E (ω k)
        ([[plan.index h.reads.length],[ω k],[d]], {h with reads := h.reads ++ [(B,salt,E)]})
      | none => ([],h)
  | none, h, k => ([[ω k],(h.openings (S.sample (ω k) h.reads.length)).getD []],{h with reads := []})

/-- The honest run's messages, coin k first. -/
def honestScript : List (Option Event) → Held → Nat → List (List Nat)
  | [], _, _ => []
  | e :: es, h, k =>
    let (ms, next) := honestStep S plan ω e h k
    ms ++ honestScript es next (k+1)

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
variable (S : Scheme) (plan : Witness) (es : List (Option Event)) (h : Held)

theorem hp_write (j σ : Nat) (c : List Nat) (x : List (List Nat)) : honestPassesReply S plan (some (.write j) :: es) (c :: [σ] :: x) h =
    honestPassesReply S plan es x (h.write S plan j σ) := by
  cases c <;> rfl

theorem hp_rekey (j τ E salt σ : Nat) (x : List (List Nat)) (l : h.blocks.lookup j = some (E,salt,σ)) :
    honestPassesReply S plan (some (.rekey j) :: es) ([τ] :: x) h =
      honestPassesReply S plan es x (h.rekey S j E salt σ τ) := by
  simp only [honestPassesReply,l]; rfl

theorem hp_digest (j s E salt σ : Nat) (l : h.blocks.lookup j = some (E,salt,σ)) :
    honestPassesReply S plan (some .read :: es) [[j],[s]] h = some [(S.codec.read S.hash σ E s).2] := by
  simp only [honestPassesReply,l]; rfl

theorem hp_read (j s d E salt σ : Nat) (x : List (List Nat)) (l : h.blocks.lookup j = some (E,salt,σ)) :
    honestPassesReply S plan (some .read :: es) ([j] :: [s] :: [d] :: x) h =
      honestPassesReply S plan es x {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]} := by
  simp only [honestPassesReply,l]; rfl

theorem hp_close (c : Nat) (o : List Nat) (x : List (List Nat)) :
    honestPassesReply S plan (none :: es) ([c] :: o :: x) h = honestPassesReply S plan es x {h with reads := []} := by
  cases o <;> rfl

end

theorem honest_opens {O : Nat} (h : Held) (small : ∀ e ∈ h.reads, e.1 < 2^O ∧ e.2.1 < 2^O ∧ e.2.2 < 2^O) :
    ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) → ∃ o, h.openings ts = some o ∧ ∀ x ∈ o, x < 2^O
  | [], _ => ⟨[],rfl,by simp⟩
  | t :: ts, lt => by
    obtain ⟨o,e,sm⟩ := honest_opens h small ts fun u m => lt u (List.mem_cons_of_mem _ m)
    have ti := lt t List.mem_cons_self
    have r := small h.reads[t] (List.getElem_mem ti)
    refine ⟨[h.reads[t].1,h.reads[t].2.1,h.reads[t].2.2] ++ o,?_,?_⟩
    · simp [Held.openings,e,List.getElem?_eq_getElem ti]
    · intro x m
      simp only [List.mem_append,List.mem_cons,List.mem_nil_iff,or_false] at m
      rcases m with (rfl|rfl|rfl) | m
      · exact r.1
      · exact r.2.1
      · exact r.2.2
      · exact sm x m

/-- **The honest prover's messages follow in its run.** ONE execution. -/
theorem honest_follows (S : Scheme) (plan : Witness) (ω : Nat → Nat) (sz : Sizes S plan ω) (all : List (Option Event)) :
    ∀ (es : List (Option Event)) (pre : List (List Nat)) (h : Held) (k : Nat) (ws : List Nat),
      (∀ x, honestPassesReply S plan all (pre ++ x) {} = honestPassesReply S plan es x h) →
      Names plan es ws h.reads.length = true →
      (∀ j ∈ ws, ∃ E salt σ, h.blocks.lookup j = some (E,salt,σ)) →
      (∀ e ∈ h.blocks, S.codec.decode e.2.2.2 e.2.1 < 2^S.widths.opening ∧ e.2.2.1 < 2^S.widths.opening) →
      (∀ e ∈ h.reads, e.1 < 2^S.widths.opening ∧ e.2.1 < 2^S.widths.opening ∧ e.2.2 < 2^S.widths.opening) →
      FollowsBy (fun ms => honestPassesReply S plan all ms {}) ω pre k (es.flatMap (closedTurns S.widths)) (honestScript S plan ω es h k)
  | [], _, _, _, _, _, _, _, _, _ => trivial
  | some (.write j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,wc,wk,_⟩ := sz.widths
    simp only [List.flatMap_cons,honestScript,honestStep]
    refine ⟨by have := inv []; rw [List.append_nil] at this; exact this.trans rfl,⟨wc,by simpa using sz.commit _ _⟩,rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    refine honest_follows S plan ω sz all es _ _ (k+1) (j :: ws) (fun x => by
        rw [List.append_assoc,List.append_assoc,List.singleton_append,List.singleton_append,inv,hp_write])
      (by simpa [Names,Held.write] using nm) (fun j' m => ?_) (fun e m => ?_) rs
    · by_cases e : j' = j
      · rw [e]; exact ⟨S.codec.encode (ω k) (plan.data h.writes),plan.salt h.writes,ω k,by simp [Held.write]⟩
      · obtain ⟨E,salt,σ,l⟩ := blk j' (by simpa [e] using m)
        have ne : (j' == j) = false := by simp [e]
        exact ⟨E,salt,σ,by simp only [Held.write,List.lookup,ne,l]⟩
    · simp only [Held.write,List.mem_cons] at m
      rcases m with rfl | m
      · simpa only [S.codec.decode_encode] using sz.data h.writes
      · exact bs e m
  | some (.rekey j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨E,salt,σ0,l⟩ := blk j nm.1
    have wk := sz.widths.2.2.1
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    refine honest_follows S plan ω sz all es _ _ (k+1) ws (fun x => by
        rw [List.append_assoc,List.singleton_append,inv,hp_rekey S plan es h j _ E salt σ0 x l]) nm.2 (fun j' m => ?_)
      (fun e m => ?_) rs
    · by_cases e : j' = j
      · rw [e]; exact ⟨S.codec.rekey σ0 E (ω k),salt,ω k,by simp [Held.rekey]⟩
      · obtain ⟨E,salt,σ,l⟩ := blk j' m
        have ne : (j' == j) = false := by simp [e]
        exact ⟨E,salt,σ,by simp only [Held.rekey,List.lookup,ne,l]⟩
    · simp only [Held.rekey,List.mem_cons] at m
      rcases m with rfl | m
      · simpa only [Codec.rekey,S.codec.decode_encode] using bs (j,E,salt,σ0) (lookup_mem l)
      · exact bs e m
  | some .read :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨E,salt,σ,l⟩ := blk _ nm.1
    obtain ⟨wi,_,_,ws',wd,_,_⟩ := sz.widths
    simp only [List.flatMap_cons,honestScript,honestStep,l]
    refine ⟨by have := inv []; rw [List.append_nil] at this; exact this.trans rfl,⟨wi,by simpa using sz.index _⟩,rfl,⟨ws',by simpa using (sz.coins k).2.1⟩,?_,
      ⟨wd,by simpa [Codec.read] using sz.hash (ω k) E⟩,?_⟩
    · show honestPassesReply S plan all _ {} = _
      rw [List.append_assoc,List.singleton_append,inv,hp_digest S plan es h _ _ E salt σ l]
    · refine honest_follows S plan ω sz all es _ _ (k+1) ws (fun x => by
        rw [List.append_assoc,List.append_assoc,List.append_assoc,List.singleton_append,List.singleton_append,
          List.singleton_append,inv,hp_read S plan es h _ _ _ E salt σ x l]; rfl) (by simpa using nm.2) blk bs (fun e m => ?_)
      simp only [List.mem_append,List.mem_singleton] at m
      rcases m with m | rfl
      · exact rs e m
      · have := bs _ (lookup_mem l)
        exact ⟨this.1,this.2,by simpa only [S.codec.encode_decode] using sz.encode σ (S.codec.decode σ E)⟩
  | none :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,_,_,_,_,wn,wo⟩ := sz.widths
    obtain ⟨o,e,sm⟩ := honest_opens h rs _ (sz.sample (ω k) h.reads.length)
    simp only [List.flatMap_cons,honestScript,honestStep,e,Option.getD_some]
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
  ∀ j E salt σ, h.blocks.lookup j = some (E,salt,σ) → v.data.lookup j = some (S.commit (S.codec.decode σ E) salt) ∧ v.keys.lookup j = some σ

/-- The view's reads are the honest prover's: each opened data and salt the read's commitment holds,
    the encoding the data's under the read's key, and the digest H of the read's challenge and it. -/
def ReadsAgree (h : Held) (v : View) : Prop :=
  v.reads.length = h.reads.length ∧ ∀ (i : Nat) (r : Read) (e : Nat × Nat × Nat), v.reads[i]? = some r → h.reads[i]? = some e →
    r.checks S e.1 e.2.1 e.2.2 = true

theorem honest_opened (h : Held) (v : View) (ra : ReadsAgree S h v) :
    ∀ ts : List Nat, (∀ t ∈ ts, t < h.reads.length) → ∃ o, h.openings ts = some o ∧ opened S v.reads ts o = true
  | [], _ => ⟨[],rfl,rfl⟩
  | t :: ts, lt => by
    obtain ⟨o,e,op⟩ := honest_opened h v ra ts fun u m => lt u (List.mem_cons_of_mem _ m)
    have ti := lt t List.mem_cons_self
    have vi : t < v.reads.length := ra.1 ▸ ti
    have check := ra.2 t v.reads[t] h.reads[t] (List.getElem?_eq_getElem vi) (List.getElem?_eq_getElem ti)
    refine ⟨[h.reads[t].1,h.reads[t].2.1,h.reads[t].2.2] ++ o,?_,?_⟩
    · simp [Held.openings,e,List.getElem?_eq_getElem ti]
    · show (Option.any _ v.reads[t]? && opened S v.reads ts o) = true
      simp only [List.getElem?_eq_getElem vi,Option.any_some,op,Bool.and_true]
      exact check

/-- **The verifier reads the honest pass.** Its view of the honest messages of a pass's events holds the
    honest prover's blocks and reads. ONE execution. -/
theorem honest_view (plan : Witness) (ω : Nat → Nat) : ∀ (es : List Event) (tail : List (Option Event)) (h : Held) (k : Nat)
    (v : View) (ws : List Nat) (x : List (List Nat)), Agrees S h v → ReadsAgree S h v →
    (∀ j ∈ ws, ∃ E salt σ, h.blocks.lookup j = some (E,salt,σ)) → Names plan (es.map some ++ tail) ws h.reads.length = true →
    ∃ v' ws', view es (honestScript S plan ω (es.map some) h k ++ x) v = some (v',x) ∧
      Agrees S (honestHeld S plan ω (es.map some) h k) v' ∧ ReadsAgree S (honestHeld S plan ω (es.map some) h k) v' ∧
      (∀ j ∈ ws', ∃ E salt σ, (honestHeld S plan ω (es.map some) h k).blocks.lookup j = some (E,salt,σ)) ∧
      Names plan tail ws' (honestHeld S plan ω (es.map some) h k).reads.length = true
  | [], _, _, _, v, ws, _, ag, ra, blk, nm => ⟨v,ws,rfl,ag,ra,blk,nm⟩
  | .write j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,honestScript,honestHeld,honestStep,List.cons_append,List.nil_append]
    refine honest_view plan ω es tail _ (k+1) _ (j :: ws) x (fun j' E salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) (fun j' m => ?_) (by simpa [Names,Held.write] using nm)
    · by_cases e : j' = j
      · rw [e] at l ⊢; simp [Held.write,List.lookup] at l ⊢; obtain ⟨rfl,rfl,rfl⟩ := l; simp [S.codec.decode_encode]
      · have ne : (j' == j) = false := by simp [e]
        simp only [Held.write,List.lookup,ne] at l ⊢
        exact ag j' E salt σ l
    · by_cases e : j' = j
      · rw [e]; exact ⟨S.codec.encode (ω k) (plan.data h.writes),plan.salt h.writes,ω k,by simp [Held.write]⟩
      · obtain ⟨E,salt,σ,l⟩ := blk j' (by simpa [e] using m)
        have ne : (j' == j) = false := by simp [e]
        exact ⟨E,salt,σ,by simp only [Held.write,List.lookup,ne,l]⟩
  | .rekey j :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨E0,salt0,σ0,l0⟩ := blk j nm.1
    simp only [List.map_cons,honestScript,honestHeld,honestStep,l0,List.cons_append,List.nil_append]
    refine honest_view plan ω es tail _ (k+1) _ ws x (fun j' E salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) (fun j' m => ?_) nm.2
    · by_cases e : j' = j
      · rw [e] at l ⊢
        simp only [Held.rekey,List.lookup,beq_self_eq_true,Option.some.injEq,Prod.mk.injEq] at l ⊢
        obtain ⟨h1,h2,h3⟩ := l
        subst h1 h2 h3
        simpa only [Codec.rekey,S.codec.decode_encode] using And.intro (ag j _ _ σ0 l0).1 (Eq.refl (some (ω k)))
      · have ne : (j' == j) = false := by simp [e]
        simp only [Held.rekey,List.lookup,ne] at l ⊢
        exact ag j' E salt σ l
    · by_cases e : j' = j
      · rw [e]; exact ⟨S.codec.rekey σ0 E0 (ω k),salt0,ω k,by simp [Held.rekey]⟩
      · obtain ⟨E,salt,σ,l⟩ := blk j' m
        have ne : (j' == j) = false := by simp [e]
        exact ⟨E,salt,σ,by simp only [Held.rekey,List.lookup,ne,l]⟩
  | .read :: es, tail, h, k, v, ws, x, ag, ra, blk, nm => by
    simp only [List.map_cons,List.cons_append,Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨E,salt,σ,l⟩ := blk _ nm.1
    obtain ⟨dc,dk⟩ := ag _ E salt σ l
    simp only [List.map_cons,honestScript,honestHeld,honestStep,l,List.cons_append,List.nil_append]
    have step : view (.read :: es) ([plan.index h.reads.length] :: [ω k] :: [S.hash (ω k) E] ::
        (honestScript S plan ω (es.map some) {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]} (k+1) ++ x)) v =
        view es (honestScript S plan ω (es.map some) {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]} (k+1) ++ x)
          {v with reads := v.reads ++ [⟨plan.index h.reads.length,S.commit (S.codec.decode σ E) salt,σ,ω k,S.hash (ω k) E⟩]} := by
      simp only [view,dc,dk]; rfl
    simp only [Codec.read]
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
      simp [Read.checks,Codec.read]

end

/-- **The verifier's check passes on the honest messages.** ONE execution. -/
theorem honest_accepts (S : Scheme) (plan : Witness) (ω : Nat → Nat) (sample : ∀ c n, ∀ t ∈ S.sample c n, t < n) :
    ∀ (passes : List (List Event)) (h : Held) (k : Nat) (v : View) (ws : List Nat), h.reads = [] → Agrees S h v →
      (∀ j ∈ ws, ∃ E salt σ, h.blocks.lookup j = some (E,salt,σ)) → Names plan (closed passes) ws 0 = true →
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
    unfold acceptsPasses
    simp only [honestScript,honestStep,eo,Option.getD_some,List.cons_append,List.nil_append] at e ⊢
    rw [e]
    simp only [Bool.and_eq_true]
    refine ⟨by rw [ra'.1]; exact op,?_⟩
    exact honest_accepts S plan ω sample ps _ _ v' ws' rfl ag' blk' (by simpa [Names] using nm')

/-- **Completeness: the honest prover is accepted**, at every size. The honest device loads each block
    it is asked to write, keeps its encoding, blind and key, and answers each read with H of the read's
    challenge and the block's encoding under its key in use; after each pass's sample coin it opens the
    sampled reads. For any passes, any plan that names only blocks it has written, and any coins,
    its run of Core's graph over the passes is accepted. ONE execution. Hypotheses: sizes (`Sizes`:
    the wire carries every word and coin, and a sample names reads of its pass); the codec is a
    codec (a field of `Codec`: decoding inverts encoding); the plan names written blocks (`Names`,
    what the honest prover is given). -/
theorem complete (S : Scheme) (passes : List (List Event)) (plan : Witness) (ω : Nat → Nat)
    (sizes : Sizes S plan ω) (names : Names plan (closed passes) [] 0 = true) :
    passVerdict S passes (honestPasses S passes plan) ω = some [true] := by
  let wd := passWidths S.widths passes
  let A := passProverTurn S passes "prover"
  let L := honestScript S plan ω (closed passes) {} 0
  have f := honest_follows S plan ω sizes (closed passes) (closed passes) [] {} 0 [] (fun _ => rfl) names
    (fun j m => by simp at m) (by simp) (by simp)
  rw [closed_turns] at f
  have run := follows_said_by wd A (fun _ => rfl) (honestPassesReply S plan (closed passes) · {}) ω
    (passes.flatMap (wturns S.widths)) L [] [] rfl (by simp [wd,passWidths_wturns]) rfl (fun i m h => by simp at h) f
  have fits : Fits wd L := by
    simpa using f.fits (wd := wd) (by simp [wd,passWidths_wturns]) (fun i m h => by simp at h)
  rw [List.nil_append,passTurns_wturns] at run
  rw [passVerdict, passGraph_eq]
  have v := chain_verdict (v := "verifier") (by decide) (movesOf wd A (passTurns passes))
    (fun xs => acceptsPasses S passes (decs (widthAt wd) xs.tail) {}) run
  refine v.trans ?_
  simp only [List.tail_cons,decs_encs fits]
  congr 2
  exact honest_accepts S plan ω sizes.sample passes {} 0 {} [] rfl (fun j E salt σ l => by simp [List.lookup] at l)
    (fun j m => by simp at m) names

end Constructions.ForcedReads
