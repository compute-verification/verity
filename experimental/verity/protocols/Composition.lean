import Std.Data.HashMap
import verity.protocols.Round

namespace Rounds
variable {I : Inputs}

/-- One turn per child, skipping finished children. Each entry retains
    its child's index and local round number until routing is complete. -/
def weave (children : List (Protocol I)) :=
  let lengths := 0 :: children.map List.length
  let rows := (children.map List.toArray).zipIdx
  (List.range (lengths.max (by simp [lengths]))).flatMap fun i =>
    rows.filterMap fun (g,k) => g[i]?.map fun r => ((k,i),r)

/-- Place a child's reference. The first n indices are parent inputs. -/
def place (order : List ((Nat × Nat) × Round I)) (n k i : Nat) :=
  if i < n then i else n + order.findIdx fun entry => entry.1 == (k,i-n)

private def positions (order : List ((Nat × Nat) × Round I)) (start : Nat) :=
  (order.zipIdx start).foldr (fun (e,i) (m : Std.HashMap (Nat × Nat) Nat) => m.insert e.1 i) ∅

private theorem lookup (order : List ((Nat × Nat) × Round I)) (start : Nat) (key : Nat × Nat) :
    ((positions order start)[key]?).getD (start + order.length) =
      start + order.findIdx (fun e => e.1 == key) := by
  induction order generalizing start with
  | nil => simp [positions]
  | cons e es ih =>
    have step : positions (e :: es) start = (positions es (start+1)).insert e.1 start := rfl
    rw [step,Std.HashMap.getElem?_insert,List.findIdx_cons]
    split
    · simp
    · rw [List.length_cons,show start + (es.length + 1) = start + 1 + es.length by omega,
        ih]; omega

def routed (order : List ((Nat × Nat) × Round I)) (n : Nat) :=
  order.map fun ((k,_),r) => r.reindex (place order n k)

-- Index the schedule once when executing a composition. The kernel can
-- reason about the same list without reducing hash table operations.
private def indexed (order : List ((Nat × Nat) × Round I)) (n : Nat) :=
  let ids := positions order n
  let endPos := n + order.length
  order.map fun ((k,_),r) => r.reindex fun i =>
    if i < n then i else ids[(k,i-n)]?.getD endPos

@[csimp] private theorem indexed_eq : @routed = @indexed := by
  funext I order n
  simp only [routed,indexed,lookup]
  rfl

def interleave (children : List (Protocol I)) (n := 0) : Except String (Protocol I) := do
  unless children.all (fun g => g.valid n) do throw "invalid child inputs"
  return routed (weave children) n

/-- Attach an argument after a list of earlier messages. Its public body
    lists only messages the verifier may read. From the earlier messages
    alone, choose how many of these rounds to use and how to check them.
    Unused challenges still run. Unused replies must equal the filler. -/
def continueWith (v : Party) (next : Nat) (inputs : List Nat) (body : Protocol I)
    (choose : List Message → Option (Nat × (List Message → Bool)))
    (filler : Message := []) : Protocol I :=
  body ++ [verdict v (inputs ++ List.range' next body.length) fun xs =>
    let (prior, messages) := xs.splitAt inputs.length
    inputs.all (· < next) && (choose prior).any fun (n, check) =>
      n ≤ body.length && messages.length == body.length &&
        ((body.drop n).zip (messages.drop n)).all (fun (r,m) => r.party == v || m == filler) &&
        check (messages.take n)]

namespace Protocol

/-- Plug labelled outputs into a child's input positions, in order. -/
def plug (a : Protocol I) (n : Nat) (i : Nat) :=
  if i < n then (a.outputs[i]?).getD 0 else a.length + (i - n)

def unmark (g : Protocol I) : Protocol I :=
  g.map fun r => {r with output := false}

/-- Plug the labelled outputs of a into the first n inputs of b, in order. -/
def connect (a : Protocol I) (n : Nat) (b : Protocol I) : Except String (Protocol I) := do
  unless a.valid && b.valid n && a.outputs.length == n do throw "incompatible inputs"
  return a.unmark ++ b.map (·.reindex (a.plug n))

/-- Insert n earlier rounds, keeping the shared parent inputs in place. -/
def under (g : Protocol I) (n : Nat) (shared := 0) : Protocol I :=
  g.map (·.reindex (fun i => if i < shared then i else i + n))

/-- Run two protocols in order. Both retain their outputs. Only the
    shared parent inputs are available to both through dependencies. -/
def followedBy (a b : Protocol I) (shared := 0) : Except String (Protocol I) := do
  unless a.valid shared && b.valid shared do throw "invalid period"
  return a ++ b.under a.length shared

/-- Every result must be exactly one bit. -/
def andBits (xs : List Message) : Option Message :=
  if xs.all (fun x => x.length == 1) then some [!xs.isEmpty && xs.all (· == [true])] else none

def allOf (v : Party) (ids : List Nat) : Round I :=
  ⟨v,ids,.none,fun _ => andBits,true⟩

/-- Combining another party's outputs would release them. Such a
    disclosure must be explicit in the parent. In an open protocol,
    the first n indices belong to the parent. -/
def conjunction (g : Protocol I) (v : Party) (n := 0) : Except String (Protocol I) := do
  unless g.valid n && !g.outputs.isEmpty do throw "expected verdicts"
  unless g.all (fun r => !r.output || r.party == v) do throw "private output"
  return g.unmark ++ [allOf v (g.outputs.map (n + ·))]

end Protocol
end Rounds
