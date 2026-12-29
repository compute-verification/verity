import Proofs.Constructions.Flock.Complete.Honest
import Proofs.Flock.Claims.Complete.Walk

/-!
# The honest session's two repetitions

`sessionP_reps_keyed`: a returning one-table session is its level-0 commitment, the extra claims at the link's points
and two runs of `repP`, and its proof files are their proofs' encodings.
-/

namespace FlockArgument

open Flock Transcript FlockComplete FlockDeploy FlockComplete.JsonRT
open Lean (Json)

/-- The one-table session's two repetitions, at any coin tree: repetition 0 runs from the link's send, repetition 1 from
where repetition 0 stopped, and the proof files are their proofs' encodings. -/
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
          FlockVBridge.Family.encodeProof (shapeOf st sch e.size) p₁] :=
  let ⟨sch, cm, e, hsch, hcm, he, p₀, t₀, l₁, p₁, t₁, h₀, h₁, hf, _⟩ := sessionP_reps_any H resp ht st trs tape hrun
  ⟨sch, cm, e, hsch, hcm, he, p₀, t₀, l₁, p₁, t₁, h₀, h₁, hf⟩

end FlockArgument
