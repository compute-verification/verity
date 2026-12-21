import verity.Exchange.Schedule

namespace Exchange
open Verity (Bits Message)

abbrev prover := "prover"
abbrev verifier := "verifier"
abbrev memory := "memory"
abbrev network := "network"
def parties := [prover,verifier,memory,network]
/-- A convenience for the four roles in the examples. Other protocols
    supply their own string-indexed input types. -/
def roles (P V M N : Type) (p : Party) : Type :=
  if p = prover then P else if p = verifier then V else if p = memory then M
  else if p = network then N else Unit

def assign {P V M N : Type} (w : P) (v : V) (m : M) (n : N) (p : Party) :
    roles P V M N p := by
  unfold roles
  split
  · exact w
  split
  · exact v
  split
  · exact m
  split
  · exact n
  exact ()

abbrev Script (I : Inputs) := Build I verifier
variable {I : Inputs} {n a b c : Nat} {S : Type}

/-- Only the parent chooses which statement goes to which proof. -/
def publish (f : Expr (I prover → Message n)) : Script I (Expr (Bits n)) :=
  message prover [verifier] f

def random (n : Nat) : Script I (Expr (Bits n)) := challenge verifier [prover] n

/-- Common two-stage SPOT order. Its caller owns the earlier declaration. -/
def spot (first second : Nat)
    (commit : Expr (Bits first → I prover → Message n))
    (derive : Expr (Bits first → Bits n → Bits second → Option S))
    : Script I (Expr (Option S)) := do
  let group ← random first
  let digest ← publish (commit <*> group)
  let member ← random second
  let request := derive <*> group <*> digest <*> member
  check ((fun x _ => x.isSome) <$> request)
  return request

/-- A single opening against the parent's statement. Salt and roots can
    be shared by any number of products. -/
def pouw (opening : Expr (I prover → Message n))
    (verify : Expr (Bits n → I verifier → Bool)) : Script I Unit := do
  let w ← publish opening
  check (verify <*> w)

def attestation (party : Party) (report : Expr (I party → Message n))
    (verify : Expr (Bits n → I verifier → Bool)) : Script I Unit := do
  let r ← message party [verifier] report
  check (verify <*> r)

private def certify (ok : Expr (I memory → Bool)) : Script I Unit :=
  attestation memory ((fun f x => Thunk.pure (fun _ => f x)) <$> ok : Expr (I memory → Message 1))
    (pure fun r _ => r 0)

/-- The verifier receives one bit. Queries, replies and timing stay local. -/
def pous (count : Nat) (query : Fin count → Expr (I memory → Option (Bits a)))
    (reply : Bits a → I prover → Message b)
    (test : Fin count → Expr (Bits a → Bits b → I memory → Bool)) : Script I Unit := do
  let mut ok : Expr (I memory → Bool) := pure fun _ => count > 0
  for i in List.finRange count do
    let q ← message? memory [prover] (query i)
    let r ← message prover [memory] (reply <$> q)
    ok := (fun f g x => f x && g x) <$> ok <*> (test i <*> q <*> r)
  certify ok

def poub (seed : Expr (I memory → Bits n))
    (commit : Bits n → I prover → Message a)
    (query : Bits n → Bits a → I memory → Bits b)
    (reveal : Bits n → Bits b → I prover → Message c)
    (test : Bits n → Bits a → Bits b → Bits c → I memory → Bool) : Script I Unit := do
  let s ← message memory [prover] ((fun f x => Thunk.pure (f x)) <$> seed)
  let root ← message prover [memory] (commit <$> s)
  let q ← message memory [prover] ((fun a b x => Thunk.pure (query a b x)) <$> s <*> root)
  let r ← message prover [memory] (reveal <$> s <*> q)
  certify (test <$> s <*> root <*> q <*> r)

/-- A period with a shared declaration. Each child supplies its own
    checks. Only the parent connects their inputs and selects the proof. -/
def period {I : Inputs} {S : Type} {w a n b : Nat}
    (declare : I prover → Message w)
    (valid : Bits w → I verifier → Bool)
    (commit : Bits w → Bits a → I prover → Message n)
    (derive : Bits w → Bits a → Bits n → Bits b → Option S)
    (prove : Expr (Option S) → Script I Unit)
    (work link : Expr (Bits w) → Script I Unit)
    (storage : Script I Unit) : Script I Unit := do
  let d ← publish (pure declare)
  check (valid <$> d)
  let audit : Script I Unit := do
    let request ← spot a b (commit <$> d) (derive <$> d)
    prove request
  parallel audit (parallel (work d) (parallel (link d) storage))

end Exchange
