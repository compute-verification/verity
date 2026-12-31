module

public import constructions.Flock.Plain.Level

/- Exactly one bundle for each public level. A nonterminal level also
   commits to its successor. The last sends the residual word instead. -/
@[expose] public section
set_option autoImplicit false
set_option synthInstance.maxSize 1024
namespace Constructions.Flock.Plain.PCS
open Verity.Dataflow FlockTyped Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

def Chain (F : Level → Level → Type) (Z : Level → Type) : Level → List Level → Type
  | a, [] => Z a
  | a, b :: rest => F a b × Chain F Z b rest

instance chainLayout {F : Level → Level → Type} {Z : Level → Type}
    [step : ∀ a b, Layout (F a b)] [last : ∀ a, Layout (Z a)] :
    ∀ (a : Level) (ls : List Level), Layout (Chain F Z a ls)
  | a, [] => last a
  | a, b :: rest => @Layout.instProd (F a b) (Chain F Z b rest) (step a b)
      (@chainLayout F Z step last b rest)

abbrev LastDraws (a : Level) := Vec a.lanes K × QueryDraws a
abbrev Last (a : Level) := Vec a.lanes (Said E) × Vec (2^(a.cols+1)) E
abbrev Challenges := Chain Draws LastDraws
abbrev Messages := Chain Packet Last
abbrev Proofs := Chain (fun l _ => Answers l) Answers
abbrev Tape := Chain (fun _ b => Salts b) (fun _ => Vec 0 Bool)

def close (a : Level) :
    (State (a.cols+a.lanes) × Tree a × LastDraws a) ⟶ (Answers a × Last a) :=
  named "last" <|
  program (state, tree, rounds, queries) do
    let (folded, messages) ← lanes a false (state, rounds)
    let word ← atParty prover (compute (A := State a.cols) (B := Vec (2^(a.cols+1)) E)
      fun s i => splitOf (read s).word i.val) folded
    let sent ← receive (Vec (2^(a.cols+1)) E) word
    let answers ← atParty prover (compute (A := Tree a × QueryDraws a)
      fun (t,q) => queryAt a t q.1) (tree, queries)
    return (answers, messages, sent)

def levels : ∀ (a : Level) (ls : List Level),
    (State (a.cols+a.lanes) × Tree a × Tape a ls × Challenges a ls) ⟶ (Proofs a ls × Messages a ls)
  | a, [] =>
    program (s, t, unused, c) do
      let result ← close a (s, t, c)
      return result
  | a, b :: rest =>
    program (s, t, tape, draws) do
      let (salt, salts) ← (.ret id : Tape a (b :: rest) ⟶ (Salts b × Tape b rest)) tape
      let (c, cs) ← (.ret id : Challenges a (b :: rest) ⟶ (Draws a b × Challenges b rest)) draws
      let (next, tree, answer, msg) ← reduce a b (s, t, salt, c)
      let (answers, messages) ← levels b rest (next, tree, salts, cs)
      let proof ← (.ret id : (Answers a × Proofs b rest) ⟶ Proofs a (b :: rest)) (answer, answers)
      let transcript ← (.ret id : (Packet a b × Messages b rest) ⟶ Messages a (b :: rest)) (msg, messages)
      return (proof, transcript)

/-- Recover the verifier's inputs from the fixed-width bundles. -/
def queries (a : Level) (q : QueryDraws a) : QueryCoins E :=
  ⟨List.ofFn q.1.1, List.ofFn q.1.2, q.2⟩

def draws : ∀ (a : Level) (ls : List Level), Challenges a ls →
    List (FoldCoins E) × List K × QueryCoins E
  | a, [], (rs,q) => ([], List.ofFn rs, queries a q)
  | a, b :: rest, ((rs,(x,u),(y,v),q),cs) =>
    let (fs,last,lastQ) := draws b rest cs
    (⟨List.ofFn rs,[(List.ofFn x,u),(List.ofFn y,v)],queries a q⟩ :: fs,last,lastQ)

def messages : ∀ (a : Level) (ls : List Level), Messages a ls →
    List (Fold Hash E) × List (Said E) × List E
  | _, [], (last,w) => ([], List.ofFn last, List.ofFn w)
  | _, b :: rest, ((rs,cap,x,y,q),ms) =>
    let (fs,last,w) := messages b rest ms
    (⟨List.ofFn rs,cap.toList,[x,y],q⟩ :: fs,last,w)

def rows (a : Level) (ans : Answers a) : Queried Hash :=
  let entries := ans.toList
  ⟨entries.map (fun x => List.ofFn x.1), entries.map (fun x => List.ofFn x.2.1),
    entries.map (fun x => x.2.2.toList)⟩

def answers : ∀ (a : Level) (ls : List Level), Proofs a ls → Openings Hash
  | a, [], x => [rows a x]
  | a, b :: rest, (x,xs) => rows a x :: answers b rest xs
end Constructions.Flock.Plain.PCS
