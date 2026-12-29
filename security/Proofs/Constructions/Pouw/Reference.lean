import Proofs.Constructions.Pouw.Refines
import evidence.Constructions.Accounting.PearlPlusMaterialization
import security.Proofs.Complexity.Subtract

/-!
# PoUW, the library's draws in Core's reference check, and the tile's words on wires

`refines_reference`: an accepted run of the deployed graph is accepted by Core's reference `check` on its input and
openings, with the run's plan, and every tile the library draws at `deployed` is one that plan requests. `matches_tile`
is Core's `Matches` for the bits of a requested tile's formed products (`payload`), through Core's
`requested_segments`, `materialized_or_external` and `match_inputs`, or a late hit, or a segment outside the wire's
scope. `saving_tile` feeds that match to Core's `Complexity.subtract`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Reference

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw Verity.Constructions.Pouw.Refines Verity.PearlPlus

variable (width : ℕ) {B : Boundary} {P : Params} {select : Rounds.Message → Option Declaration}

/-- **The library's draws are requests of Core's reference check.** ONE execution, any prover; no assumption. The
deployed run's acceptance is Core's `check` accepting on the run's input and openings, its plan is the run's, and every
tile the library's sample at `deployed` draws is at a place `slot` names, one the plan requests. -/
theorem refines_reference (r : AcceptedRun B P select) (declared : List (ℕ × ByteArray))
    (hW : ticketTotal (tickets r.passes) ≠ 0) :
    (check r.input r.opener).accept = true ∧ (check r.input r.opener).plan = some r.decoded.plan ∧
      ∀ u ∈ _root_.Constructions.PearlPlus.picks (deployed width P.draws) (ticketOf declared r.passes)
        (code r.decoded.source), ∃ x, slot r.passes u = some x ∧ x ∈ r.decoded.plan.todo := by
  obtain ⟨pl, hplan, hq, -⟩ := acceptMeans r.input r.opener r.decoded.accept
  have same : pl = r.decoded.plan := by
    have e := hplan.symm.trans r.decoded.planned
    cases e
    rfl
  subst same
  exact ⟨r.decoded.accept, hq, drawn_of_run width r declared hW⟩

/-- **The designated bytes**: the formed products of the tile at place x (pass, tile id) of the run, as Core's
`payload` lays them out, the salted and noised products before the leaf hashes them; empty where the run holds none. -/
noncomputable def tileBytes (r : AcceptedRun B P select) (x : ℕ × ℕ) : ByteArray :=
  match r.passes[x.1]?, r.opener x.1 x.2 with
  | some p, .ok o => match p.tile? x.2 with
    | some (pos, rows, cols) => match formed p (noiseOf p x.2) rows cols p.records[pos]!.matmul o with
      | .ok oc => payload oc.2
      | .error _ => .empty
    | none => .empty
  | _, _ => .empty

/-- Bit k of the designated bytes, false past their end. -/
noncomputable def tileBit (b : ByteArray) (k : ℕ) : Bool :=
  if h : k < 8 * b.size then bitsOfBytes b ⟨k, h⟩ else false

/-- The segment query that holds bit k of the tile's bytes, and the gate a wiring reads it from. -/
noncomputable def segmentSource {G : Type} (b : ByteArray) (wire : ByteArray → ℕ → Fin 8 → Option G) (k : ℕ) :
    Option G :=
  (segments b)[k / 8 / 1024]?.bind fun m => wire m (128 + k / 8 % 1024) ⟨k % 8, by omega⟩

/-- **The tile's words on wires, or a named failure.** A FAMILY of executions E: an accepted deployed run `r w` at
each run, the query history `Q` a function `H` of the run's declaration and first challenge. Hypotheses, by kind:
* `hW`: the run's tickets hold weight. No assumption: the scope of `refines_reference`.
* `drawn`: the library draws one tile u, at the one place x, in every run, and its bytes have one size n (the same
  shape). Restriction on the family: it chooses the runs.
* `Q`, as `H` of the declaration and the salt's message. Enforced by the protocol: the run commitment is fixed before
  the sample, so a history recorded by then reads these alone.
* `observed`: Core's `observed` at each run, the bytes of each query in `Q` in scope read from the gates `wire w`
  names. Restriction on what the prover computes.
* `fixed`: the gate holding each used bit of the tile's segment queries is one, `source`, throughout E. Restriction
  on what the prover computes: one query wiring.
Conclusion: Core's `Matches` for the used bits of the tile's formed products; or, at some run of E, a late hit (a
checked message outside `Q` hashing to a target fixed before the sample); or, at some run, a nominated segment in `Q`
outside the wire's scope. -/
theorem matches_tile {W G I : Type} {E : W → Prop} {τ : W → G → Bool} (r : W → AcceptedRun B P select)
    (declared : W → List (ℕ × ByteArray)) (hW : ∀ w, E w → ticketTotal (tickets (r w).passes) ≠ 0)
    (H : Rounds.Message → Rounds.Message → List ByteArray) (inScope : ByteArray → Prop)
    (wire : W → ByteArray → ℕ → Fin 8 → Option G) (x : ℕ × ℕ) (u n : ℕ) (pos : I → ℕ)
    (bound : ∀ i, pos i < 8 * n) (source : I → Option G) (nonempty : ∃ w, E w)
    (drawn : ∀ w, E w → u ∈ _root_.Constructions.PearlPlus.picks (deployed width P.draws)
      (ticketOf (declared w) (r w).passes) (code (r w).decoded.source) ∧ slot (r w).passes u = some x ∧
      (tileBytes (r w) x).size = n)
    (observed : ∀ w, E w → ∀ m ∈ H (r w).transcript.declaration (r w).transcript.salt, inScope m →
      ∀ j byte, m[j]? = some byte → ∀ t : Fin 8, (wire w m j t).map (τ w) = some (byte.toBitVec.getLsbD t.val))
    (fixed : ∀ w, E w → ∀ i, segmentSource (tileBytes (r w) x) (wire w) (pos i) = source i) :
    Matches E τ (fun w i => tileBit (tileBytes (r w) x) (pos i)) (fun _ => True) (fun _ => True) ∨
    (∃ w, E w ∧ ∃ p o ops ch d, (r w).passes[x.1]? = some p ∧ (r w).opener x.1 x.2 = .ok o ∧
      (∃ q rows cols, p.tile? x.2 = some (q, rows, cols) ∧
        formed p (noiseOf p x.2) rows cols p.records[q]!.matmul o = .ok (ops, ch)) ∧
      transcriptDomain p.salt p.weightsRoot p.count HM96 = .ok d ∧
      LateHit (r w).decoded.plan.root (H (r w).transcript.declaration (r w).transcript.salt)
        (runMessage (r w).passes :: (rowsHashed d o.leaf ++ segHashed (payload ch)))) ∨
    (∃ w, E w ∧ ∃ i m, (segments (tileBytes (r w) x))[pos i / 8 / 1024]? = some m ∧
      m ∈ H (r w).transcript.declaration (r w).transcript.salt ∧ ¬inScope m) := by
  classical
  by_cases late : ∃ w, E w ∧ ∃ p o ops ch d, (r w).passes[x.1]? = some p ∧ (r w).opener x.1 x.2 = .ok o ∧
      (∃ q rows cols, p.tile? x.2 = some (q, rows, cols) ∧
        formed p (noiseOf p x.2) rows cols p.records[q]!.matmul o = .ok (ops, ch)) ∧
      transcriptDomain p.salt p.weightsRoot p.count HM96 = .ok d ∧
      LateHit (r w).decoded.plan.root (H (r w).transcript.declaration (r w).transcript.salt)
        (runMessage (r w).passes :: (rowsHashed d o.leaf ++ segHashed (payload ch)))
  · exact .inr (.inl late)
  by_cases outside : ∃ w, E w ∧ ∃ i m, (segments (tileBytes (r w) x))[pos i / 8 / 1024]? = some m ∧
      m ∈ H (r w).transcript.declaration (r w).transcript.salt ∧ ¬inScope m
  · exact .inr (.inr outside)
  refine .inl (match_inputs (source := source) (fun _ _ _ => trivial) nonempty fun w hw => ?_)
  obtain ⟨hu, hs, hn⟩ := drawn w hw
  obtain ⟨one, hplan, todo⟩ := refines_reference width (r w) (declared w) (hW w hw)
  obtain ⟨y, hy, req⟩ := todo u hu
  cases hs.symm.trans hy
  obtain ⟨-, p, o, q, rows, cols, ops, ch, d, hp, ho, ht, hf, hd, early⟩ :=
    requested_segments (r w).input (r w).opener (r w).decoded.plan x.1 x.2 one hplan req
      (H (r w).transcript.declaration (r w).transcript.salt)
  have bytes : tileBytes (r w) x = payload ch := by
    have hp' : (r w).passes[x.1]? = some p := hp
    simp only [tileBytes, hp', ho, ht, hf]
  have prior : ∀ m ∈ segments (payload ch), m ∈ H (r w).transcript.declaration (r w).transcript.salt := by
    rcases early with e | e
    · exact e
    · exact (late ⟨w, hw, p, o, ops, ch, d, hp, ho, ⟨q, rows, cols, ht, hf⟩, hd, e⟩).elim
  have inside : ∀ i, pos i < 8 * (payload ch).size := fun i => by rw [← bytes, hn]; exact bound i
  rcases materialized_or_external ch (τ w) (fun i => ⟨pos i, inside i⟩) _ inScope (wire w) prior
      (observed w hw) with ⟨i, m, hm, mem, out⟩ | seen
  · exact (outside ⟨w, hw, i, m, by rw [bytes]; exact hm, mem, out⟩).elim
  intro i
  have e := seen i
  rw [← fixed w hw i, segmentSource, bytes]
  simp only [Function.comp_apply] at e
  rw [e]
  simp only [tileBit, dif_pos (inside i)]

open Complexity in
/-- **The handoff for the tile's words, applied**: the match of `matches_tile` fed to Core's `Complexity.subtract`,
whose `run`, `different` and `novel` are taken verbatim; or `matches_tile`'s late hit or out-of-scope segment. A
FAMILY of executions E. The trace is the run's outputs Z, every gate eligible. -/
theorem saving_tile {Op : ℕ → Type} {eval : ∀ {n}, Op n → Bits n → Bool} {W I K O : Type} {E : W → Prop}
    {X : W → K → Bool} {Z : W → O → Bool} {g k : ℕ} (r : W → AcceptedRun B P select)
    (declared : W → List (ℕ × ByteArray)) (hW : ∀ w, E w → ticketTotal (tickets (r w).passes) ≠ 0)
    (H : Rounds.Message → Rounds.Message → List ByteArray) (inScope : ByteArray → Prop)
    (wire : W → ByteArray → ℕ → Fin 8 → Option O) (x : ℕ × ℕ) (u n : ℕ) (pos : I → ℕ)
    (bound : ∀ i, pos i < 8 * n) (source : I → Option O) (nonempty : ∃ w, E w)
    (drawn : ∀ w, E w → u ∈ _root_.Constructions.PearlPlus.picks (deployed width P.draws)
      (ticketOf (declared w) (r w).passes) (code (r w).decoded.source) ∧ slot (r w).passes u = some x ∧
      (tileBytes (r w) x).size = n)
    (observed : ∀ w, E w → ∀ m ∈ H (r w).transcript.declaration (r w).transcript.salt, inScope m →
      ∀ j byte, m[j]? = some byte → ∀ t : Fin 8, (wire w m j t).map (Z w) = some (byte.toBitVec.getLsbD t.val))
    (fixed : ∀ w, E w → ∀ i, segmentSource (tileBytes (r w) x) (wire w) (pos i) = source i)
    (run : X ⟶[eval, E, g, k] Z) (positions : List I)
    (different : DistinctOn E (fun w i => tileBit (tileBytes (r w) x) (pos i)) positions)
    (novel : ∀ i ∈ positions, ¬∃ j, ∀ w, E w → X w j = tileBit (tileBytes (r w) x) (pos i)) :
    (∃ v b, v ≤ g ∧ b ≤ k ∧ v + b + positions.length ≤ g + k ∧
      joint X (fun w i => tileBit (tileBytes (r w) x) (pos i)) ⟶[eval, E, v, b] Z) ∨
    (∃ w, E w ∧ ∃ p o ops ch d, (r w).passes[x.1]? = some p ∧ (r w).opener x.1 x.2 = .ok o ∧
      (∃ q rows cols, p.tile? x.2 = some (q, rows, cols) ∧
        formed p (noiseOf p x.2) rows cols p.records[q]!.matmul o = .ok (ops, ch)) ∧
      transcriptDomain p.salt p.weightsRoot p.count HM96 = .ok d ∧
      LateHit (r w).decoded.plan.root (H (r w).transcript.declaration (r w).transcript.salt)
        (runMessage (r w).passes :: (rowsHashed d o.leaf ++ segHashed (payload ch)))) ∨
    (∃ w, E w ∧ ∃ i m, (segments (tileBytes (r w) x))[pos i / 8 / 1024]? = some m ∧
      m ∈ H (r w).transcript.declaration (r w).transcript.salt ∧ ¬inScope m) := by
  rcases matches_tile width r declared hW H inScope wire x u n pos bound source nonempty drawn observed fixed with
    m | failed
  · exact .inl (subtract run positions (fun i _ => m i trivial) different novel)
  · exact .inr failed

end Verity.Constructions.Pouw.Reference
