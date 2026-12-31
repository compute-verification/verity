module

public import constructions.ForcedReads.Scripted

/-! An honest run with valid sizes and addresses finishes and follows the live protocol.
Every completed honest run passes the verifier. Together these give completeness. -/

@[expose] public section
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
variable {S : Scheme} {plan : Witness} {ω : Nat → Nat} {e : Option Event}
  {h next last : Held} {k : Nat} {ms sent : List (List Nat)}

theorem honestRun_cons (es : List (Option Event))
    (step : honestStep S plan e h (ω k) = some (sent,next)) :
    honestRun S plan ω (e :: es) h k = some (ms,last) ↔
      ∃ rest, honestRun S plan ω es next (k+1) = some (rest,last) ∧ ms = sent ++ rest := by
  simp [honestRun,step,Option.bind_eq_some_iff,Prod.exists,eq_comm (a := ms)]

/-- A complete event can be consumed in one step, whatever follows it. -/
theorem honestReply_step {coin : Nat} (step : honestStep S plan e h coin = some (sent,next))
    (es : List (Option Event)) (x : List (List Nat)) :
    honestReply S plan (e :: es) (sent ++ x) h = honestReply S plan es x next := by
  simp only [honestStep,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq, Prod.mk.injEq] at step
  obtain ⟨⟨r,h'⟩,a,rfl,rfl⟩ := step
  rcases e with _ | (_|_|_) <;> cases r <;>
    simp only [Held.before, List.cons_append, List.nil_append, Option.toList_some,
      Option.toList_none, honestReply] at a ⊢ <;> erw [a] <;> rfl

theorem honestRun_append (S : Scheme) (plan : Witness) (ω : Nat → Nat) (a b : List (Option Event))
    (h : Held) (k : Nat) :
    honestRun S plan ω (a ++ b) h k = (do
      let (xs,mid) ← honestRun S plan ω a h k
      let (ys,last) ← honestRun S plan ω b mid (k + a.length)
      return (xs ++ ys,last)) := by
  induction a generalizing h k with
  | nil => simp [honestRun]; cases honestRun S plan ω b h k <;> rfl
  | cons e es ih =>
    simp only [List.cons_append,honestRun,ih,List.length_cons,Nat.add_right_comm k 1,
      Nat.add_assoc,bind_assoc]
    simp [List.append_assoc]

end

theorem closed_turns (W : Widths) (passes : List (List Event)) :
    (closed passes).flatMap (closedTurns W) = passes.flatMap (wturns W) := by
  induction passes with
  | nil => rfl
  | cons es ps ih =>
    simp only [closed,List.flatMap_cons] at ih ⊢
    rw [List.flatMap_append,ih,wturns,List.flatMap_append,List.flatMap_map]
    rfl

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

/-- Under the size and address hypotheses the honest run finishes, and
    every message comes from the right turn of the live protocol. -/
theorem honest_follows (S : Scheme) (plan : Witness) (ω : Nat → Nat) (sz : Sizes S plan ω)
    (all : List (Option Event)) :
    ∀ (es : List (Option Event)) (pre : List (List Nat)) (h : Held) (k : Nat) (ws : List Nat),
      (∀ x, honestReply S plan all (pre ++ x) {} = honestReply S plan es x h) →
      Names plan es ws h.reads.length = true →
      (∀ j ∈ ws, (h.blocks.lookup j).isSome) →
      (∀ e ∈ h.blocks, S.codec.decode e.2.2.2 e.2.1 < 2^S.widths.opening ∧ e.2.2.1 < 2^S.widths.opening) →
      (∀ e ∈ h.reads, e.1 < 2^S.widths.opening ∧ e.2.1 < 2^S.widths.opening ∧ e.2.2 < 2^S.widths.opening) →
      ∃ ms last, honestRun S plan ω es h k = some (ms,last) ∧
        Follows (fun xs => honestReply S plan all xs {}) ω pre k (es.flatMap (closedTurns S.widths)) ms
  | [], _, h, _, _, _, _, _, _, _ => ⟨[],h,rfl,trivial⟩
  | some (.write j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,wc,wk,_⟩ := sz.widths
    let c := S.commit (plan.data h.writes) (plan.salt h.writes)
    have step : honestStep S plan (some (.write j)) h (ω k) =
        some ([[c],[ω k]], h.write S plan j (ω k)) := rfl
    have next := honest_follows S plan ω sz all es (pre ++ [[c],[ω k]]) (h.write S plan j (ω k)) (k+1)
      (j :: ws) (fun x => by rw [List.append_assoc,inv,honestReply_step step])
      (by simpa [Names,Held.write] using nm)
    obtain ⟨ms,last,run,ok⟩ := next (by
      intro i m
      rcases List.mem_cons.mp m with rfl | m
      · simp [Held.write]
      · exact (List.sublist_cons_self _ _).lookup_isSome (blk i m)) (by
      intro e m
      simp only [Held.write,List.mem_cons] at m
      rcases m with rfl | m
      · simpa only [S.codec.decode_encode] using sz.data h.writes
      · exact bs e m) rs
    refine ⟨_,last,(honestRun_cons es step).2 ⟨ms,run,rfl⟩,?_⟩
    rw [List.flatMap_cons]
    refine ⟨by simpa only [List.append_nil] using! (inv []),⟨wc,by simpa [c] using sz.commit (plan.data h.writes) (plan.salt h.writes)⟩,
      rfl,⟨wk,by simpa using (sz.coins k).1⟩,?_⟩
    simpa only [List.append_assoc,List.singleton_append] using! ok
  | some (.rekey j) :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨E,salt,σ⟩,l⟩ := Option.isSome_iff_exists.mp (blk j nm.1)
    have step : honestStep S plan (some (.rekey j)) h (ω k) =
        some ([[ω k]], h.rekey S j E salt σ (ω k)) := by
      simp [honestStep,Held.before,Held.advance,l]
    have next := honest_follows S plan ω sz all es (pre ++ [[ω k]]) (h.rekey S j E salt σ (ω k)) (k+1)
      ws (fun x => by rw [List.append_assoc,inv,honestReply_step step]) nm.2
    obtain ⟨ms,last,run,ok⟩ := next
      (fun i m => (List.sublist_cons_self _ _).lookup_isSome (blk i m)) (by
      intro e m
      simp only [Held.rekey,List.mem_cons] at m
      rcases m with rfl | m
      · simpa only [Scheme.rekey_eq,S.codec.decode_encode] using bs (j,E,salt,σ) (lookup_mem l)
      · exact bs e m) rs
    refine ⟨_,last,(honestRun_cons es step).2 ⟨ms,run,rfl⟩,?_⟩
    rw [List.flatMap_cons]
    exact ⟨rfl,⟨sz.widths.2.2.1,by simpa using (sz.coins k).1⟩,ok⟩
  | some .read :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    simp only [Names,Bool.and_eq_true,List.contains_iff_mem] at nm
    obtain ⟨⟨E,salt,σ⟩,l⟩ := Option.isSome_iff_exists.mp (blk _ nm.1)
    obtain ⟨wi,_,_,ws',wd,_,_⟩ := sz.widths
    let j := plan.index h.reads.length
    let d := S.hash (ω k) E
    let h' := {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]}
    have reply : h.advance S plan (some .read) [[j],[ω k]] = some (some [d],h') := by
      simp [Held.advance,j,l,d,h',Scheme.respond_eq]
    have step : honestStep S plan (some .read) h (ω k) = some ([[j],[ω k],[d]],h') := by
      simp only [honestStep]
      erw [reply]
      rfl
    obtain ⟨ms,last,run,ok⟩ := honest_follows S plan ω sz all es (pre ++ [[j],[ω k],[d]]) h' (k+1)
      ws (fun x => by rw [List.append_assoc,inv,honestReply_step step]) (by simpa [h'] using nm.2) blk bs (by
        intro e m
        simp only [h',List.mem_append,List.mem_singleton] at m
        rcases m with m | rfl
        · exact rs e m
        · have small := bs _ (lookup_mem l)
          exact ⟨small.1,small.2,by simpa only [S.codec.encode_decode] using sz.encode σ (S.codec.decode σ E)⟩)
    refine ⟨_,last,(honestRun_cons es step).2 ⟨ms,run,rfl⟩,?_⟩
    rw [List.flatMap_cons]
    refine ⟨by simpa only [List.append_nil] using! (inv []),⟨wi,by simpa [j] using sz.index h.reads.length⟩,
      rfl,⟨ws',by simpa using (sz.coins k).2.1⟩,?_,⟨wd,by simpa [d] using sz.hash (ω k) E⟩,?_⟩
    · show honestReply S plan all _ {} = _
      rw [List.append_assoc,List.singleton_append,inv]
      simp only [honestReply]
      erw [reply]
      rfl
    · simpa only [List.append_assoc,List.singleton_append] using! ok
  | none :: es, pre, h, k, ws, inv, nm, blk, bs, rs => by
    obtain ⟨_,_,_,_,_,wn,wo⟩ := sz.widths
    obtain ⟨o,e,sm⟩ := honest_opens h rs _ (sz.sample (ω k) h.reads.length)
    have step : honestStep S plan none h (ω k) = some ([[ω k],o],{h with reads := []}) := by
      simp [honestStep,Held.before,Held.advance,e]
    obtain ⟨ms,last,run,ok⟩ := honest_follows S plan ω sz all es (pre ++ [[ω k],o]) {h with reads := []} (k+1)
      ws (fun x => by rw [List.append_assoc,inv,honestReply_step step]) (by simpa [Names] using nm) blk bs (by simp)
    refine ⟨_,last,(honestRun_cons es step).2 ⟨ms,run,rfl⟩,?_⟩
    rw [List.flatMap_cons]
    refine ⟨rfl,⟨wn,by simpa using (sz.coins k).2.2⟩,?_,⟨wo,sm⟩,?_⟩
    · show honestReply S plan all _ {} = _
      rw [inv]; simp [honestReply,Held.advance,e]
    · simpa only [List.append_assoc,List.singleton_append] using! ok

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
    ∀ (ts o : List Nat), h.openings ts = some o → opened S v.reads ts o = true
  | [], o, ok => by simp [Held.openings] at ok; subst o; rfl
  | t :: ts, o, ok => by
    simp only [Held.openings,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
    obtain ⟨e,at_,rest,tail,rfl⟩ := ok
    have vi : t < v.reads.length := ra.1 ▸ (List.getElem?_eq_some_iff.mp at_).1
    have check := ra.2 t _ e (List.getElem?_eq_getElem vi) at_
    show (Option.any _ v.reads[t]? && opened S v.reads ts rest) = true
    simp only [List.getElem?_eq_getElem vi,Option.any_some,honest_opened h v ra ts rest tail,Bool.and_true]
    exact check

/-- On a completed run the verifier reconstructs the commitments, keys and
    reads. This needs no hypotheses about the widths or the plan. -/
theorem honest_view (plan : Witness) (ω : Nat → Nat) :
    ∀ (es : List Event) (h : Held) (k : Nat) (v : View) (ms : List (List Nat)) (last : Held)
      (x : List (List Nat)), Agrees S h v → ReadsAgree S h v →
      honestRun S plan ω (es.map some) h k = some (ms,last) →
      ∃ v', view es (ms ++ x) v = some (v',x) ∧ Agrees S last v' ∧ ReadsAgree S last v'
  | [], h, _, v, ms, last, _, ag, ra, run => by
    simp [honestRun] at run
    obtain ⟨rfl,rfl⟩ := run
    exact ⟨v,rfl,ag,ra⟩
  | .write j :: es, h, k, v, ms, last, x, ag, ra, run => by
    simp [honestRun,honestStep,Held.before,Held.advance,Option.bind_eq_some_iff,Prod.exists] at run
    obtain ⟨rest,run,rfl⟩ := run
    refine honest_view plan ω es _ (k+1) _ rest last x (fun j' E salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) run
    · by_cases e : j' = j
      · rw [e] at l ⊢; simp [Held.write,List.lookup] at l ⊢; obtain ⟨rfl,rfl,rfl⟩ := l; simp [S.codec.decode_encode]
      · have ne : (j' == j) = false := by simp [e]
        simp only [Held.write,List.lookup,ne] at l ⊢
        exact ag j' E salt σ l
  | .rekey j :: es, h, k, v, ms, last, x, ag, ra, run => by
    cases l0 : h.blocks.lookup j with
    | none => simp [honestRun,honestStep,Held.before,Held.advance,l0] at run
    | some val =>
      obtain ⟨E0,salt0,σ0⟩ := val
      simp [honestRun,honestStep,Held.before,Held.advance,l0,Option.bind_eq_some_iff,Prod.exists] at run
      obtain ⟨rest,run,rfl⟩ := run
      refine honest_view plan ω es _ (k+1) _ rest last x (fun j' E salt σ l => ?_) (by unfold ReadsAgree at ra ⊢; exact ra) run
      · by_cases e : j' = j
        · rw [e] at l ⊢
          simp only [Held.rekey,List.lookup,beq_self_eq_true,Option.some.injEq,Prod.mk.injEq] at l ⊢
          obtain ⟨h1,h2,h3⟩ := l
          subst h1 h2 h3
          simpa only [Scheme.rekey_eq,S.codec.decode_encode] using And.intro (ag j _ _ σ0 l0).1 (Eq.refl (some (ω k)))
        · have ne : (j' == j) = false := by simp [e]
          simp only [Held.rekey,List.lookup,ne] at l ⊢
          exact ag j' E salt σ l
  | .read :: es, h, k, v, ms, last, x, ag, ra, run => by
    cases l : h.blocks.lookup (plan.index h.reads.length) with
    | none => simp [honestRun,honestStep,Held.before,Held.advance,l] at run
    | some block =>
      obtain ⟨E,salt,σ⟩ := block
      simp [honestRun,honestStep,Held.before,Held.advance,l,Scheme.respond_eq,Option.bind_eq_some_iff,Prod.exists] at run
      obtain ⟨rest,run,rfl⟩ := run
      obtain ⟨dc,dk⟩ := ag _ E salt σ l
      simp only [List.cons_append,view,dc,dk]
      refine honest_view plan ω es {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]} (k+1) _ rest last x ag
        ⟨by simp [ra.1],fun i r e vr hr => ?_⟩ run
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
        simp [Read.checks,Scheme.respond_eq]

end

/-- Every completed honest run passes the verifier's check. -/
theorem honest_accepts (S : Scheme) (plan : Witness) (ω : Nat → Nat) :
    ∀ (passes : List (List Event)) (h : Held) (k : Nat) (v : View) (ms : List (List Nat)) (last : Held),
      h.reads = [] → Agrees S h v → honestRun S plan ω (closed passes) h k = some (ms,last) →
      acceptsPasses S passes ms v = true
  | [], _, _, _, _, _, _, _, run => by
    simp [closed,honestRun] at run
    rw [run.1]
    rfl
  | es :: ps, h, k, v, ms, last, none_, ag, run => by
    rw [show closed (es :: ps) = es.map some ++ (none :: closed ps) by simp [closed],honestRun_append] at run
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at run
    obtain ⟨⟨xs,mid⟩,first,⟨ys,last'⟩,tail,rfl,rfl⟩ := run
    obtain ⟨v',e,ag',ra'⟩ := honest_view S plan ω es h k {v with reads := []} xs mid ys ag
      ⟨by simp [none_],fun i r e vr => by simp at vr⟩ first
    generalize k + (es.map some).length = k' at tail
    cases op : mid.openings (S.sample (ω k') mid.reads.length) with
    | none => simp [honestRun,honestStep,Held.before,Held.advance,op] at tail
    | some o =>
      have step : honestStep S plan none mid (ω k') = some ([[ω k'],o],{mid with reads := []}) := by
        simp [honestStep,Held.before,Held.advance,op]
      obtain ⟨rest,fin,rfl⟩ := (honestRun_cons (closed ps) step).mp tail
      unfold acceptsPasses
      rw [e]
      simp only [List.cons_append,List.nil_append,Bool.and_eq_true]
      exact ⟨by rw [ra'.1]; exact honest_opened S mid v' ra' _ o op,
        honest_accepts S plan ω ps {mid with reads := []} _ v' _ _ rfl ag' fin⟩

/-- With valid widths, samples and addresses the honest prover is accepted
    by the protocol graph for every choice of the verifier's coins. -/
theorem complete (S : Scheme) (passes : List (List Event)) (plan : Witness) (ω : Nat → Nat)
    (sizes : Sizes S plan ω) (names : Names plan (closed passes) [] 0 = true) :
    passVerdict S passes (honestPasses S passes plan) ω = some [true] := by
  obtain ⟨ms,last,run,f⟩ := honest_follows S plan ω sizes (closed passes) (closed passes) [] {} 0 [] (fun _ => rfl) names
    (fun j m => by simp at m) (by simp) (by simp)
  rw [closed_turns] at f
  refine (follows_verdict S passes _ ω _ f).trans (congrArg (fun b => some [b]) ?_)
  exact honest_accepts S plan ω passes {} 0 {} ms last rfl (fun j B salt σ l => by simp [List.lookup] at l) run

end Constructions.ForcedReads
