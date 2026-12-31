module

public import constructions.FlockTyped.Extractor

/-! The list decoder sees exactly the transcripts on the seed's challenge
sequences. Agreement elsewhere is irrelevant to its output. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Security

theorem extract_rerunAll {C T W : Type} (oracle : C → T) : ∀ (cs : List C) (f : List T → Option W),
    (rerunAll cs f).extract oracle = f (cs.map oracle)
  | [], _ => rfl
  | c :: cs, f => by
    simp only [rerunAll, Extractor.extract]
    rw [extract_rerunAll oracle cs]
    rfl

theorem rerunAll_congr {C T W : Type} (cs : List C) (answer : List T → Option W)
    (f g : C → T) (agree : ∀ c ∈ cs, f c = g c) :
    (rerunAll cs answer).extract f = (rerunAll cs answer).extract g := by
  rw [extract_rerunAll,extract_rerunAll,List.map_congr_left agree]

/-- The output depends only on answers to challenges listed in the seed.
This is a semantic property. It places no bound on running time. -/
def UsesSeed {C T W : Type} (e : Unit → List C → Extractor C T W) : Prop :=
  ∀ x seed (f g : C → T), (∀ c ∈ seed, f c = g c) → (e x seed).extract f = (e x seed).extract g

theorem UsesSeed.onSupport {C T W : Type} {e : Unit → List C → Extractor C T W}
    (h : UsesSeed e) (valid : C → Prop) (x : Unit) (seed : List C) (hs : ∀ c ∈ seed, valid c)
    (f g : C → T) (agree : ∀ c, valid c → f c = g c) :
    (e x seed).extract f = (e x seed).extract g :=
  h x seed f g fun c hc => agree c (hs c hc)

variable {E Digest W : Type} [Add E] [Mul E] [Zero E] [OfNat E 1] [Inv E] [Extension E]
  [DecidableEq Digest] (lagrange : E → Fin 64 → E) (skip : SkipDomain E)
  (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

theorem extractor_usesSeed (S : Constraints) (decodeList : (Nat → List Word) → List (Table S))
    (decode : Table S → W) :
    UsesSeed fun _ => extractor lagrange skip pinned packing ω node leaf saltBits low S decodeList decode :=
  fun _ seed f g agree => rerunAll_congr seed _ f g agree

end Constructions.FlockTyped
