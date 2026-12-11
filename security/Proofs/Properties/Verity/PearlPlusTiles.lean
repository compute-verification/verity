module

public import Properties.Verity.Game
public import Proofs.Properties.Composition
public import Proofs.Core.Game.Prob

/-!
# The game's Pearl+ check accepts what the code's accepts, and so does the game's verifier

Pearl+'s check in the game (`Verity.PearlPlusTiles.protocol`) has the code's id, parameters, commitment and digest, and
on the code's evidence it is the code's check, so wherever the code's answer accepts, its answer is that answer
(`replaces_pearlPlus`). A composition under `tiedSameB` of components each standing so for the code's (`Replaces`)
answers what the code's composition answers wherever that accepts (`tiedSameB_accepts`), so composite `k`'s verifier in
the game accepts whatever its code verifier accepts (`accepts_of_codeAccepts`), and soundness at the game's verifier is
soundness at the code's (`soundnessFor_code`).
-/

@[expose] public section

namespace Verity.PearlPlusTiles

open Core Core.Composition

/-- `Q` stands for `P` in a composition: the same id, the same digest of every commitment, and where `P`'s answer
accepts, `Q`'s is that answer. -/
def Replaces (P Q : Protocol) : Prop :=
  Q.id = P.id ∧ (∀ b, (Q.commitment b).toOption.map Q.digest = (P.commitment b).toOption.map P.digest) ∧
    ∀ a b e, (P.answer a b e).verdict = .accept → Q.answer a b e = P.answer a b e

theorem replaces_refl (P : Protocol) : Replaces P P := ⟨rfl, fun _ => rfl, fun _ _ _ _ => rfl⟩

variable {cs cs' : List Protocol}

theorem ids_eq (h : List.Forall₂ Replaces cs cs') : cs'.map (·.id) = cs.map (·.id) := by
  induction h with
  | nil => rfl
  | cons hPQ _ ih => simp only [List.map_cons, hPQ.1, ih]

theorem committedBy_eq (h : List.Forall₂ Replaces cs cs') (s : String) :
    ∀ ev, committedBy s cs' ev = committedBy s cs ev := by
  induction h with
  | nil => intro ev; rfl
  | @cons P Q cs cs' hPQ _ ih =>
    intro ev
    cases ev with
    | nil => rfl
    | cons k ev =>
      have ih' := ih ev
      unfold committedBy at ih' ⊢
      simp only [List.zip_cons_cons, List.find?_cons, hPQ.1]
      cases hb : (P.id == s)
      · simpa only using ih'
      · simpa only [Option.bind_some] using hPQ.2.1 k.commitment

theorem strays_eq (h : List.Forall₂ Replaces cs cs') (ss : List String) (ev : List Case) :
    strays ss cs' ev = strays ss cs ev := by
  unfold strays
  simp only [committedBy_eq h]

theorem answersOf_eq (h : List.Forall₂ Replaces cs cs') :
    ∀ ps ev, (∀ x ∈ answersOf cs ps ev, x.2.verdict = .accept) → answersOf cs' ps ev = answersOf cs ps ev := by
  induction h with
  | nil => intro _ _ _; rfl
  | @cons P Q cs cs' hPQ _ ih =>
    intro ps ev hacc
    cases ps with
    | nil => rfl
    | cons n ps =>
      cases ev with
      | nil => rfl
      | cons k ev =>
        have hacc' : ∀ x ∈ (P.id, P.answer n.params.toUTF8 k.commitment k.evidence) :: answersOf cs ps ev,
            x.2.verdict = .accept := hacc
        show (Q.id, Q.answer n.params.toUTF8 k.commitment k.evidence) :: answersOf cs' ps ev =
          (P.id, P.answer n.params.toUTF8 k.commitment k.evidence) :: answersOf cs ps ev
        rw [hPQ.1, hPQ.2.2 _ _ _ (hacc' _ List.mem_cons_self),
          ih ps ev fun x hx => hacc' x (List.mem_cons_of_mem _ hx)]

theorem find?_zip_none {β : Type} (h : List.Forall₂ Replaces cs cs') (q : Protocol × β → Bool)
    (hq : ∀ P P' y, q (P, y) = q (P', y)) : ∀ l, (cs.zip l).find? q = none → (cs'.zip l).find? q = none := by
  induction h with
  | nil => intro _ _; rfl
  | @cons P Q cs cs' _ _ ih =>
    intro l hl
    cases l with
    | nil => rfl
    | cons y l =>
      simp only [List.zip_cons_cons, List.find?_cons] at hl ⊢
      rw [hq Q P y]
      cases hy : q (P, y)
      · rw [hy] at hl
        exact ih l hl
      · rw [hy] at hl
        cases hl

/-- An accepting `judge` has every answer accepting. -/
theorem judge_accepts {id : String} {c : ByteArray} {answers : Answers} {pub prof : Keyed}
    (h : judge id c answers = .accept pub prof) : ∀ x ∈ answers, x.2.verdict = .accept := by
  unfold judge at h
  split at h
  · cases h
  rename_i h1
  split at h
  · cases h
  split at h
  · cases h
  rename_i h3
  intro x hx
  have r1 : x.2.verdict ≠ .reject := fun e => h1 (List.any_eq_true.2 ⟨x, hx, by simp [e]⟩)
  have r3 : x.2.verdict ≠ .undecided := fun e => h3 (List.any_eq_true.2 ⟨x, hx, by simp [e]⟩)
  cases hv : x.2.verdict
  · rfl
  · exact absurd hv r1
  · exact absurd hv r3

theorem run_replaces (h : List.Forall₂ Replaces cs cs') {ps : List Named} {ev : List Case} {answers : Answers}
    (hr : run cs ps ev = .ok answers) (hacc : ∀ x ∈ answers, x.2.verdict = .accept) :
    run cs' ps ev = .ok answers := by
  unfold run at hr ⊢
  dsimp only at hr ⊢
  rw [ids_eq h]
  split at hr
  · cases hr
  rename_i h1
  rw [if_neg h1]
  split at hr
  · cases hr
  rename_i h2
  rw [if_neg h2]
  split at hr
  · cases hr
  rename_i hf
  cases hr
  rw [find?_zip_none h _ (fun _ _ _ => rfl) _ hf]
  exact congrArg Except.ok (answersOf_eq h ps ev hacc)

/-- **A `same` composition of components standing for the code's accepts what the code's accepts**, with the same
outputs and profile. -/
theorem checkSame_replaces (h : List.Forall₂ Replaces cs cs') {id : String} {ss : List String} {ps : List Named}
    {c : ByteArray} {ev : List Case} {pub prof : Keyed} (ha : checkSame id ss cs ps c ev = .accept pub prof) :
    checkSame id ss cs' ps c ev = .accept pub prof := by
  unfold checkSame at ha ⊢
  cases hr : run cs ps ev with
  | error r => rw [hr] at ha; cases ha
  | ok answers =>
    rw [hr] at ha
    cases hs : strays ss cs ev with
    | some r => rw [hs] at ha; cases ha
    | none =>
      rw [hs] at ha
      dsimp only at ha
      rw [run_replaces h hr (judge_accepts ha), strays_eq h, hs]
      exact ha

theorem holdTies_accept {ties : List Tie} {ev : List Case} {o : Outcome Keyed Keyed} {pub prof : Keyed}
    (h : holdTies ties ev o = .accept pub prof) : o = .accept pub prof := by
  unfold holdTies at h
  split at h
  · cases h
  · split at h
    · cases h
    · exact h

/-- **A `tiedSameB` of components standing for the code's, on every blob list, accepts what the code's accepts**, and
answers what it answers. -/
theorem tiedSameB_accepts {id : String} {ss : List String} {ties : List Tie} {bcs bcs' : List BlobProtocol}
    (h : ∀ bs, List.Forall₂ Replaces (bcs.map (·.onBlobs bs)) (bcs'.map (·.onBlobs bs)))
    {a b e : ByteArray} {blobs : Array ByteArray}
    (ha : ((tiedSameB id ss ties bcs).answer a b e blobs).verdict = .accept) :
    (tiedSameB id ss ties bcs').answer a b e blobs = (tiedSameB id ss ties bcs).answer a b e blobs := by
  unfold BlobProtocol.answer BlobProtocol.on at ha ⊢
  unfold Protocol.answer at ha ⊢
  dsimp only [tiedSameB, tiedSame, same, product] at ha ⊢
  cases hp : (canonicalJson a >>= decodeParams) with
  | error r => rfl
  | ok p =>
  rw [hp] at ha
  dsimp only at ha ⊢
  cases hcm : decodeCommitment b with
  | error r => rfl
  | ok cm =>
  rw [hcm] at ha
  dsimp only at ha ⊢
  cases hev : decodeEvidence e with
  | error r => rfl
  | ok ev =>
  rw [hev] at ha
  dsimp only at ha ⊢
  cases hc : holdTies ties ev (checkSame id ss (bcs.map (·.onBlobs (Blobs.ofArray blobs))) p cm ev) with
  | reject r => rw [hc] at ha; cases ha
  | undecided r => rw [hc] at ha; cases ha
  | accept pub prof =>
    have ho := holdTies_accept hc
    have hc' : holdTies ties ev (checkSame id ss (bcs'.map (·.onBlobs (Blobs.ofArray blobs))) p cm ev) =
        .accept pub prof := by
      rw [checkSame_replaces (h _) ho]
      rw [ho] at hc
      exact hc
    rw [hc']

/-- **On the code's evidence the game's Pearl+ check answers as the code's**: wherever the code's Pearl+ evidence
decodes, the game's check on the same blobs gives the same answer. -/
theorem answer_pearlPlus (bs : Blobs) {a b e : ByteArray} {ev : PouwVerifier.PearlPlus.Protocol.Evidence}
    (he : PouwVerifier.PearlPlus.Protocol.evidenceOf e = .ok ev) :
    (protocol.onBlobs bs).answer a b e = (PouwVerifier.PearlPlus.Protocol.protocol.onBlobs bs).answer a b e := by
  have hn : evidenceOf e = .ok (.passes ev) := by
    unfold evidenceOf
    rw [he]
    rfl
  unfold Protocol.answer
  dsimp only [BlobProtocol.onBlobs, protocol, PouwVerifier.PearlPlus.Protocol.protocol]
  rw [hn, he]
  dsimp only [checkBlobs]
  split
  · rfl
  · split
    · rfl
    · split <;> rfl

/-- **The game's Pearl+ check stands for the code's**, on every blob list. -/
theorem replaces_pearlPlus (bs : Blobs) :
    Replaces (PouwVerifier.PearlPlus.Protocol.protocol.onBlobs bs) (protocol.onBlobs bs) := by
  refine ⟨rfl, fun _ => rfl, fun a b e ha => ?_⟩
  obtain ⟨_, _, ev, -, -, he, -⟩ := Properties.Composition.answerAccepts _ a b e ha
  exact answer_pearlPlus bs he

theorem replaces_codeAt (k : Verity.Registration.Composite) (a : Subprotocol) (bs : Blobs) :
    Replaces ((a.codeAt k).onBlobs bs) ((a.protocolAt k).onBlobs bs) := by
  unfold Subprotocol.codeAt
  split
  · rename_i h
    obtain ⟨rfl, hk⟩ := h
    simp only [Subprotocol.protocolAt, if_pos hk]
    exact replaces_pearlPlus bs
  · exact replaces_refl _

theorem components_replace (k : Verity.Registration.Composite) (bs : Blobs) :
    List.Forall₂ Replaces ((codeComponentsOf k).map (·.onBlobs bs)) ((componentsOf k).map (·.onBlobs bs)) := by
  unfold codeComponentsOf componentsOf
  simp only [List.map_map]
  generalize Subprotocol.all.filter (·.idAt k ∈ k) = l
  induction l with
  | nil => exact .nil
  | cons a l ih => exact .cons (replaces_codeAt k a bs) ih

/-- **Composite `k`'s verifier in the game answers as its code verifier wherever that accepts.** -/
theorem answer_of_codeAccepts {k : Verity.Registration.Composite} {s : Sent} (h : CodeAccepts k s) :
    (verifier k).answer s.params s.commitment s.evidence s.blobs =
      (codeVerifier k).answer s.params s.commitment s.evidence s.blobs :=
  tiedSameB_accepts (components_replace k) h

/-- **Composite `k`'s verifier in the game accepts whatever its code verifier accepts.** -/
theorem accepts_of_codeAccepts {k : Verity.Registration.Composite} {s : Sent} (h : CodeAccepts k s) : Accepts k s := by
  unfold Accepts
  rw [answer_of_codeAccepts h]
  exact h

end Verity.PearlPlusTiles

namespace Verity.Vocab

open ResourceAccounting

variable {ι α : Type} [Fintype α] {d : Device ι} (V : Vocab d α)

/-- Soundness for an acceptance is soundness for any acceptance it holds of. -/
theorem soundnessFor_mono {k : Verity.Registration.Composite} {acc acc' : Sent → Prop}
    (hle : ∀ s, acc' s → acc s) (h : V.SoundnessFor k acc) : V.SoundnessFor k acc' := by
  intro θ F c σ
  refine le_trans (Game.prob_mono ?_ _ σ) (h θ F c σ)
  rintro o ⟨ha, hr, hc⟩
  exact ⟨hle _ ha, hr, hc⟩

/-- **Soundness at composite `k`'s verifier in the game is soundness at its code verifier.** -/
theorem soundnessFor_code {k : Verity.Registration.Composite} (h : V.SoundnessAt k) :
    V.SoundnessFor k (CodeAccepts k) :=
  V.soundnessFor_mono (fun _ => PearlPlusTiles.accepts_of_codeAccepts) h

end Verity.Vocab
