module

public import security.Properties.Recursion

/-! A public strategy for the concealed phase. The auditor (including
    auxiliary input and private randomness) is fixed when constructing this tree.
    Challenge dispatches, refusals, skips and public control can be computed
    between sends. Leaves specify the entire Core prefix observation. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Recursion

inductive Schedule where
  | stop (result : PrefixView)
  | send (index width : Nat) (next : Message → Schedule)

namespace Schedule

abbrev Tape := List Message

/-- Independent draws with replacement, retaining multiplicities. Unused
    draws still count when a public branch finishes early. -/
def tapes (randomness : List Message) : Nat → List Tape
  | 0 => [[]]
  | d+1 => randomness.flatMap fun r => (tapes randomness d).map (r :: ·)

/-- Sample a dummy commitment at the advertised width on each live step.
    Exhaustion at a send is excluded by Follows. -/
def sample (commit : Commit) : Schedule → Tape → PrefixView
  | .stop h, _ => h
  | .send .., [] => ([],none)
  | .send k w next, r :: rs =>
    sample commit (next (commit k (List.replicate w false) r)) rs

/-- A deterministic wiring and totality obligation, checked on the actual
    run for each supported input. At each node one reply must work for
    *all* current randomness and suffixes. It may depend on the secret and all
    earlier draws. Only the commitment selects the next public node. -/
def Follows (commit : Commit) (randomness : List Message) :
    Nat → Schedule → (Tape → PrefixView) → Prop
  | d, .stop h, real => ∀ rs ∈ tapes randomness d, real rs = h
  | 0, .send .., _ => False
  | d+1, .send k w next, real =>
    ∃ m : Message, m.length = w ∧ ∀ r ∈ randomness,
      Follows commit randomness d (next (commit k m r)) (fun rs => real (r :: rs))

/-- Only ask for single-commitment tests that run the public remainder
    with fixed dummy randomness before applying an allowed prefix test. -/
def Hiding (commit : Commit) (randomness : List Message) (δ : Nat)
    (single : (Message → Bool) → Prop) (early : (PrefixView → Bool) → Prop) :
    Nat → Schedule → Prop
  | _, .stop _ => True
  | 0, .send .. => False
  | d+1, .send k w next =>
    (∀ m : Message, m.length = w → Verity.Security.Close single δ
      (randomness.map (commit k m)) (randomness.map (commit k (List.replicate w false)))) ∧
    (∀ test, early test → ∀ rs ∈ tapes randomness d,
      single fun c => test (sample commit (next c) rs)) ∧
    ∀ c, Hiding commit randomness δ single early d (next c)

/-- Count errors in the full product space, one hybrid per possible send. -/
def loss (randomness : List Message) (δ : Nat) : Nat → Nat
  | 0 => 0
  | d+1 => randomness.length * loss randomness δ d + (tapes randomness d).length * δ

end Schedule

/-- Malformed but complete statements can have a public rejection path.
    Missing statements block the outer argument, including its verifier
    turns. A true statement gets the auxiliary-input ZK simulator. -/
def resume {A T : Type} (valid : List Message → Bool) (skips : Nat)
    (reject : A → View → List Message → View)
    (zkSim : A → View → List Message → T → View)
    (a : A) (h : PrefixView) (t : T) : View :=
  match h.2 with
  | none => List.replicate skips .skip ++ h.1
  | some s => if valid s then zkSim a h.1 s t else reject a h.1 s

end Rounds.Recursion
