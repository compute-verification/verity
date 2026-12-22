import rounds.Composition

namespace Rounds
variable {I : Inputs} {X Y Z : Type}

def source (p : Party) (input : I p X) (f : X → Message) : Protocol I :=
  [⟨p, [], .ask input, fun x _ => some (f x), true⟩]

def test (v : Party) (args : List Nat) (f : List Message → Bool) : Round I :=
  ⟨v, args, .none, fun _ xs => some [f xs], true⟩

/-- Receive the fixed data before requesting the challenge. -/
def challenge (v : Party) (fixed : List Nat) (coins : I v Message) : Round I :=
  ⟨v, fixed, .ask coins, fun bits _ => some bits, false⟩

/-- The argument gets the next index, the prover's two samples and
    the verifier's four statement inputs. -/
def spot (p v : Party) (witness : I p X) (first second : I v Message)
    (commit : X → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I) : Protocol I :=
  [challenge v [0] first,
   ⟨p, [1], .ask witness, fun x xs => xs.head?.bind (commit x), false⟩,
   challenge v [2] second] ++ base 4 [1,3] [0,1,2,3]

def pouw (p v : Party) (witness : I p X) (salt sample : I v Message)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol I :=
  [challenge v [0] salt,
   ⟨p, [1], .ask witness, fun x xs => xs.head?.bind (form x), false⟩,
   challenge v [2] sample,
   ⟨p, [1,3], .ask witness, fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   test v [0,1,2,3,4] check]

def network (attester v : Party) (input : I attester X) (observe : X → Message)
    (check : Message → Message → Bool) : Protocol I :=
  [⟨attester, [], .ask input, fun x _ => some (observe x), false⟩,
   test v [0,1] fun xs => match xs with
      | [d,r] => check d r
      | _ => false]

private def report (v : Party) (i : Nat) : Round I :=
  test v [i] fun xs => xs == [[true]]

def pous (p a v : Party) (count : Nat) (witness : I p X)
    (address : Fin count → I a Message) (measurement : Fin count → I a Y)
    (read : X → Message → Option Message)
    (timely : Fin count → Y → Message → Message → Bool) : Protocol I :=
  let probe := fun i : Fin count =>
    let j := 3*i.val
    [challenge a [] (address i),
     ⟨p, [j], .ask witness, fun x xs => xs.head?.bind (read x), false⟩,
     ⟨a, [j,j+1], .ask (measurement i), fun x xs => match xs with
        | [q,b] => some [timely i x q b]
        | _ => none, false⟩]
  (List.finRange count).flatMap probe ++
    [⟨a, (List.range count).map (fun i => 3*i+2), .none,
       fun _ xs => some [count > 0 && xs.all (· == [true])], false⟩,
     report v (3*count)]

def poub (p a v : Party) (witness : I p X) (seed : I a Message)
    (sample : I a Y) (measurement : I a Z)
    (receipt : X → Message → Option Message)
    (position : Y → Message → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (pass : Z → List Message → Bool) : Protocol I :=
  [challenge a [] seed,
   ⟨p, [0], .ask witness, fun x xs => xs.head?.bind (receipt x), false⟩,
   ⟨a, [0,1], .ask sample, fun t xs => match xs with
      | [s,r] => position t s r
      | _ => none, false⟩,
   ⟨p, [0,2], .ask witness, fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   ⟨a, [0,1,2,3], .ask measurement, fun x xs => some [pass x xs], false⟩,
   report v 4]

/-- Each child sees one common declaration at index zero. -/
def period (v : Party) (declaration : Protocol I) (policy : Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : Except String (Protocol I) := do
  let check := test (I := I) v [0] fun xs => xs.head?.any policy
  let children := [check] :: proof :: accounting
  unless children.all (fun child => (Protocol.outputs child).length == 1) do throw "expected one verdict per child"
  let body ← interleave children 1
  (← declaration.connect 1 body).conjunction v

end Rounds
