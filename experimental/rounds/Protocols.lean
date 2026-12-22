import rounds.Composition

namespace Rounds
variable {I : Inputs}

/-- A single source outside the protocol can supply a registration,
    a declaration or a measurement. The parent wires each use. -/
def source (p : Party) (f : I p → Message) : Protocol I :=
  [⟨p, [], fun x _ => some (f x), true⟩]

def test (v : Party) (args : List Nat) (f : I v → List Message → Bool) : Round I :=
  ⟨v, args, fun x xs => some [f x xs], true⟩

/-- Receive the fixed data even when the challenge only reads private coins. -/
def challenge (v : Party) (fixed : List Nat) (coins : I v → Option Message) : Round I :=
  ⟨v, fixed, fun t _ => coins t, false⟩

/-- The argument gets the next index, the prover's two samples and
    the verifier's four statement inputs. -/
def spot (p v : Party) (coins : I v → Option Message)
    (commit : I p → Message → Option Message)
    (base : Nat → List Nat → List Nat → Protocol I) : Protocol I :=
  [challenge v [0] coins,
   ⟨p, [1], fun x xs => xs.head?.bind (commit x), false⟩,
   challenge v [2] coins] ++ base 4 [1,3] [0,1,2,3]

def flock (p v : Party) (frame : Fin 2 → I p → List Message → Option Message)
    (check : I v → List Message → Message → Message → Bool)
    (next : Nat) (samples statement : List Nat) : Protocol I :=
  [⟨p, samples, frame 0, false⟩,
   ⟨p, samples, frame 1, false⟩,
   test v (next :: (next+1) :: statement) fun x xs => match xs with
      | a :: b :: args => check x args a b
      | _ => false]

def pouw (p v : Party) (coins : I v → Option Message)
    (form : I p → Message → Option Message)
    (opening : I p → Message → Message → Option Message)
    (check : I v → List Message → Bool) : Protocol I :=
  [challenge v [0] coins,
   ⟨p, [1], fun x xs => xs.head?.bind (form x), false⟩,
   challenge v [2] coins,
   ⟨p, [1,3], fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   test v [0,1,2,3,4] check]

def network (attester v : Party) (observe : I attester → Message)
    (check : I v → Message → Message → Bool) : Protocol I :=
  [⟨attester, [], fun x _ => some (observe x), false⟩,
   test v [0,1] fun x xs => match xs with
      | [d,r] => check x d r
      | _ => false]

private def report (v : Party) (i : Nat) : Round I :=
  test v [i] fun _ xs => xs == [[true]]

def pous (p a v : Party) (count : Nat)
    (address : Fin count → I a → Option Message)
    (read : I p → Message → Option Message)
    (timely : Fin count → I a → Message → Message → Bool) : Protocol I :=
  let probe := fun i : Fin count =>
    let j := 3*i.val
    [⟨a, [], fun t _ => address i t, false⟩,
     ⟨p, [j], fun x xs => xs.head?.bind (read x), false⟩,
     ⟨a, [j,j+1], fun x xs => match xs with
        | [q,b] => some [timely i x q b]
        | _ => none, false⟩]
  (List.finRange count).flatMap probe ++
    [⟨a, (List.range count).map (fun i => 3*i+2),
       fun _ xs => some [count > 0 && xs.all (· == [true])], false⟩,
     report v (3*count)]

def poub (p a v : Party) (seed : I a → Option Message)
    (receipt : I p → Message → Option Message)
    (position : I a → Message → Message → Option Message)
    (opening : I p → Message → Message → Option Message)
    (pass : I a → List Message → Bool) : Protocol I :=
  [challenge a [] seed,
   ⟨p, [0], fun x xs => xs.head?.bind (receipt x), false⟩,
   ⟨a, [0,1], fun t xs => match xs with
      | [s,r] => position t s r
      | _ => none, false⟩,
   ⟨p, [0,2], fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   ⟨a, [0,1,2,3], fun x xs => some [pass x xs], false⟩,
   report v 4]

/-- Each child sees one common declaration at index zero. -/
def period (v : Party) (declaration : Protocol I) (policy : I v → Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : Except String (Protocol I) := do
  let check := test (I := I) v [0] fun x xs => xs.head?.any (policy x)
  let children := [check] :: proof :: accounting
  unless children.all (fun child => (Protocol.outputs child).length == 1) do throw "expected one verdict per child"
  let body ← interleave children 1
  (← declaration.connect 1 body).conjunction v

end Rounds
