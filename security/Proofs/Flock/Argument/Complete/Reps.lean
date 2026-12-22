import Proofs.Flock.Argument.Complete.Honest
import Proofs.Flock.Claims.Complete.Walk

/-!
# The honest session's two repetitions

`sessionP_reps_keyed`: a returning one-table session, at any coin tree, is its level-0 commitment, the extra claims
at the link's points, and two runs of `repP`: repetition 0 from the link's send, repetition 1 from where repetition 0
stopped; its proof files are their proofs' encodings. The deployed `JsonRT.sessionP_reps` is this at a session with
no keyed coin tree, where it also gives the record the session prints; Core's run writes its own record, so the
printed one is not read here.

* `recordJson_still`: printing the record sends nothing.
* `recordJson_returns`: it returns where the record's `hello` is written (`helloOf`).
-/

set_option autoImplicit false

namespace FlockArgument

open Flock Transcript FlockComplete FlockDeploy FlockComplete.JsonRT
open Lean (Json)

/-- The record's printing, after its `hello` is read: a pure function of it. -/
theorem recordJson_bind (h : ByteArray → ByteArray) (spec : SessionSpec) (rootB : Array ByteArray)
    (points : Array (Array F128)) (streams : Array (Array Round)) (proofs : Array ByteArray) :
    ∃ F : String × List (String × Json) → String,
      recordJson (Hashes.ofSha512 h : Hashes PS) spec rootB points streams proofs =
        (monadLift (helloOf spec) : PS _) >>= fun hc => pure (F hc) := by
  unfold recordJson roundJ
  simp only [dgWith_pure, pure_bind, List.mapM_pure, Array.mapM_pure, Array.forIn_pure_yield_eq_foldl, foldl_push_map]
  exact ⟨_, rfl⟩

/-- **Printing the record sends nothing.** -/
theorem recordJson_still (h : ByteArray → ByteArray) (spec : SessionSpec) (rootB : Array ByteArray)
    (points : Array (Array F128)) (streams : Array (Array Round)) (proofs : Array ByteArray) :
    Still (recordJson (Hashes.ofSha512 h : Hashes PS) spec rootB points streams proofs) := by
  obtain ⟨F, e⟩ := recordJson_bind h spec rootB points streams proofs
  rw [e]
  exact Still.bind (fun l => by rw [monadLift_go]) fun _ => Still.pure _

/-- **Printing the record returns** where its `hello` is written. -/
theorem recordJson_returns (h : ByteArray → ByteArray) (spec : SessionSpec) (rootB : Array ByteArray)
    (points : Array (Array F128)) (streams : Array (Array Round)) (proofs : Array ByteArray)
    {hc : String × List (String × Json)} (hh : helloOf spec = .ok hc) (l : Array Hash.Msg) :
    ∃ record, (recordJson (Hashes.ofSha512 h : Hashes PS) spec rootB points streams proofs).go l = (.ok record, l) := by
  obtain ⟨F, e⟩ := recordJson_bind h spec rootB points streams proofs
  refine ⟨F hc, ?_⟩
  rw [e, hh]
  rfl

/-- **The one-table session's two repetitions**, at any coin tree: the table's schedule, its level-0 commitment `cm`
and its extra claims `e` at the link's points; repetition 0 runs from the link's send, repetition 1 from where
repetition 0 stopped, and the proof files are their proofs' encodings. -/
theorem sessionP_reps_keyed (H : Hash.Msg → Hash.Msg) (resp : ℕ → Hash.Msg) {spec : SessionSpec} {t : String}
    (ht : spec.tables = #[t]) (st : Setup) (trs : Array Trace) (tape : Tape)
    {r : String × Array ByteArray} {bodies : Array Hash.Msg}
    (hrun : (sessionP (asksS resp) (Hashes.ofSha512 (Claims.hOf H)) spec #[st] trs tape).go #[] = (.ok r, bodies)) :
    ∃ sch cm e, fast100 st.m = some sch ∧
      commitP (Hashes.ofSha512 (Claims.hOf H) : Hashes V) st.merkle (sch.levels.getD 0 default)
        (packed trs[0]! st.m) (tape.salt 0 0 0) = .ok cm ∧
      st.extra (ptsOf spec (coinOf (resp 0))) = .ok e ∧
      ∃ p₀ t₀ l₁ p₁ t₁,
        ((repP (asksS resp) (Hashes.ofSha512 (Claims.hOf H)) st sch trs[0]! (packed trs[0]! st.m) cm e (tape.salt 0 0)
          (tape.nonce 0 0)).run (Transcript.init #[] (spec.domain spec.tables[0]! 0).toUTF8)).go
          #[linkBody [flat cm.cap] [ByteArray.empty]] = (.ok (p₀, t₀), l₁) ∧
        ((repP (asksS resp) (Hashes.ofSha512 (Claims.hOf H)) st sch trs[0]! (packed trs[0]! st.m) cm e (tape.salt 0 1)
          (tape.nonce 0 1)).run (Transcript.init #[] (spec.domain spec.tables[0]! 1).toUTF8)).go l₁ =
          (.ok (p₁, t₁), bodies) ∧
        r.2 = #[FlockVBridge.Family.encodeProof (shapeOf st sch e.size) p₀,
          FlockVBridge.Family.encodeProof (shapeOf st sch e.size) p₁] := by
  unfold sessionP at hrun
  obtain ⟨schs, l1, hA, hrun⟩ := go_bind_ok hrun
  have hschs := Ret.go (Ret.mapM_array _ (fun st' sch => fast100 st'.m = some sch) _ fun a _ => by
    cases hf : fast100 a.m with
    | none => exact Ret.throw' _
    | some sch => exact Ret.pure rfl) hA
  have hl1 := Still.go (Still.mapM_array (fun a => by
    split
    · exact Still.pure _
    · exact Still.throw _) _) hA
  subst hl1
  obtain ⟨sch, rfl, hsch⟩ : ∃ sch, schs = #[sch] ∧ fast100 st.m = some sch := by
    obtain ⟨hsz, hf⟩ := hschs
    have h1 : schs.size = 1 := by simpa using hsz
    exact ⟨schs[0], eq_singleton_of h1, by simpa using hf 0 (by simp) (by omega)⟩
  dsimp only at hrun
  obtain ⟨cms, l2, hB, hrun⟩ := go_bind_ok hrun
  have hcms := Ret.go (Ret.mapM_array _ (fun _ cm => commitP (Hashes.ofSha512 (Claims.hOf H) : Hashes V) st.merkle
      (sch.levels.getD 0 default) (packed trs[0]! st.m) (tape.salt 0 0 0) = .ok cm) _
    fun i hi => by
      have : i = 0 := by simpa using hi
      subst this
      exact Ret.of_pureS (commitP_pureS _ _ _ _ _) fun cm e => by simpa using e) hB
  have hl2 := Still.go (Still.mapM_array (fun i => by
    exact Still.of_pureS (commitP_pureS _ _ _ _ _)) _) hB
  subst hl2
  obtain ⟨cm, rfl, hcm⟩ : ∃ cm, cms = #[cm] ∧ commitP (Hashes.ofSha512 (Claims.hOf H) : Hashes V) st.merkle
      (sch.levels.getD 0 default) (packed trs[0]! st.m) (tape.salt 0 0 0) = .ok cm := by
    obtain ⟨hsz, hf⟩ := hcms
    have h1 : cms.size = 1 := by simpa using hsz
    exact ⟨cms[0], eq_singleton_of h1, hf 0 (by simp) (by omega)⟩
  obtain ⟨c₁, l₃, hL, hrun⟩ := go_bind_ok hrun
  rw [link_go] at hL
  simp only [Prod.mk.injEq, Except.ok.injEq, Array.size_empty] at hL
  obtain ⟨rfl, rfl⟩ := hL
  have hrs1 := repStreams_one ht
  obtain ⟨⟨ss, ps⟩, l₄, hF, hrun⟩ := go_bind_ok hrun
  rw [hrs1, ← Array.forIn_toList] at hF
  simp only [List.forIn_cons, List.forIn_nil] at hF
  obtain ⟨y₀, l₅, h0, hF⟩ := go_bind_ok hF
  obtain ⟨e₀, l₆, he₀, h0⟩ := go_bind_ok h0
  rw [monadLift_go] at he₀
  simp only [Prod.mk.injEq] at he₀
  obtain ⟨he₀, rfl⟩ := he₀
  obtain ⟨⟨p₀, t₀⟩, l₁, hr₀, h0⟩ := go_bind_ok h0
  simp only [go_pure, Prod.mk.injEq, Except.ok.injEq] at h0
  obtain ⟨rfl, rfl⟩ := h0
  dsimp only at hF
  obtain ⟨y₁, l₇, h1, hF⟩ := go_bind_ok hF
  obtain ⟨e₁, l₈, he₁, h1⟩ := go_bind_ok h1
  rw [monadLift_go] at he₁
  simp only [Prod.mk.injEq] at he₁
  obtain ⟨he₁, rfl⟩ := he₁
  rw [he₀] at he₁
  cases he₁
  obtain ⟨⟨p₁, t₁⟩, l₂, hr₁, h1⟩ := go_bind_ok h1
  simp only [go_pure, Prod.mk.injEq, Except.ok.injEq] at h1
  obtain ⟨rfl, rfl⟩ := h1
  simp only [go_pure, Prod.mk.injEq, Except.ok.injEq] at hF
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hF
  dsimp only at hrun
  obtain ⟨rec, l₆, hJ, hfin⟩ := go_bind_ok hrun
  have hstill := Still.go (recordJson_still _ _ _ _ _ _) hJ
  subst hstill
  simp only [go_pure, Prod.mk.injEq, Except.ok.injEq] at hfin
  obtain ⟨rfl, rfl⟩ := hfin
  exact ⟨sch, cm, e₀, hsch, hcm, by simpa [ptsOf] using he₀, p₀, t₀, _, p₁, t₁, by simpa using hr₀,
    by simpa using hr₁, by simp⟩

end FlockArgument
