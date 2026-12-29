import constructions.Network.Protocol
import security.Proofs.Protocols.Strategy

/-! The honest attester and the honest prover as functions of what they have seen, at a toy scheme,
    and runs of the graph by evaluation. -/
set_option autoImplicit false
namespace Constructions.Network
open Rounds Rounds.Execution

/-- The honest attester's report of a window whose ingress and egress rows it saw: it commits each
    direction's rows and signs their head, and certifies the three records. -/
def attest (S : Scheme) (p : Params S) (sign : S.Key → Stamp S.Word → S.Word → S.Sig) (record wiring : S.Word)
    (w : Nat) (ingress egress : List (List Bool)) : Option (Phase S) :=
  (entryAt p w).map fun e =>
    let cert := fun d => (⟨record, sign e.key (e.stamp d w) record⟩ : Certificate S)
    let rows := fun d rs => (⟨S.commit rs, wiring,
      sign e.key (e.stamp d w) (S.head (e.stamp d w) p.schedule wiring (S.commit rs))⟩ : Rows S)
    ⟨[cert .ingress, cert .egress, cert .fails], [rows .ingress ingress, rows .egress egress]⟩

namespace Toy

/-- A stamp as one number. -/
def code (st : Stamp Nat) : Nat :=
  st.session * 100 + (match st.end with | .ingress => 0 | .egress => 1 | .fails => 2) * 10 + st.window

def sign (k : Nat) (st : Stamp Nat) (dg : Nat) : Nat := (k * 31 + code st * 7 + dg) % 65521

/-- Toy primitives over numbers. A registration is the sequence of the pairs of a root and a domain
    it names, each as one number. -/
@[reducible] def scheme : Scheme where
  Word := Nat
  Key := Nat
  Sig := Nat
  Reg := List Nat
  verify k st dg sig := sig == sign k st dg
  head st schedule wiring root := (code st * 3 + schedule * 5 + wiring * 7 + root * 11) % 9973
  domain st schedule := (code st + schedule) % 997
  commit rows := rows.foldl (fun h r => (h * 31 + r.foldl (fun n b => 2 * n + b.toNat) 1) % 9973) 7
  id reg := reg.foldl (fun h x => (h * 13 + x) % 9973) 1
  names reg root dom := reg.contains (root * 1000 + dom)

/-- Words on the wire: 32 bits each, low bit first. -/
def word (n : Nat) : Message := (List.range 32).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
def enc (ws : List Nat) : Message := ws.flatMap word
def decN : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take 32) :: decN f (m.drop 32)
def dec (m : Message) : List Nat := decN m.length m

def phases : Nat → List Nat → Option (List (Phase scheme))
  | _, [] => some []
  | f+1, d₁ :: s₁ :: d₂ :: s₂ :: d₃ :: s₃ :: r₁ :: w₁ :: t₁ :: r₂ :: w₂ :: t₂ :: rest =>
    (phases f rest).map (⟨[⟨d₁, s₁⟩, ⟨d₂, s₂⟩, ⟨d₃, s₃⟩], [⟨r₁, w₁, t₁⟩, ⟨r₂, w₂, t₂⟩]⟩ :: ·)
  | _, _ => none

def answersOf : Nat → List Nat → Option (List (Answer scheme))
  | _, [] => some []
  | f+1, i :: ok :: u :: rest => (answersOf f rest).map (⟨i, ok == 1, u⟩ :: ·)
  | _, _ => none

def pairs : List Nat → List (List Nat)
  | a :: b :: rest => [a, b] :: pairs rest
  | _ => []

/-- The toy wire. A declaration is the number of windows, two numbers a window, then one a compute
    audit; the answers are the number of windows, then three numbers an answer. -/
def reader : Reader scheme where
  declaration m := match dec m with
    | n :: ws => some ⟨pairs (ws.take (2 * n)), (ws.drop (2 * n)).map ([·])⟩
    | [] => none
  report m := phases (dec m).length (dec m)
  answers m := match dec m with
    | n :: ws => (answersOf ws.length ws).map fun as => ⟨as.take n, as.drop n⟩
    | [] => none

def encPhase (x : Phase scheme) : List Nat :=
  x.certificates.flatMap (fun c => [c.digest, c.signature]) ++ x.rows.flatMap fun r => [r.root, r.wiring, r.signature]

/-- One session of key 5 from window 3 on; the period is window 4; a scan of 9 units. -/
def params : Params scheme := ⟨[⟨5, 2, 3⟩], 4, 1, 77, 9⟩

inductive Ask : Inputs where
  | seen : Ask "attester" (List (List Bool) × List (List Bool))
  | work : Ask "prover" Unit
  | coin : Ask "verifier" Message

/-- The attester's message: its report of the period's one window. -/
def observe (rows : List (List Bool) × List (List Bool)) : Message :=
  enc (((attest scheme params sign 8 0 4 rows.1 rows.2).map encPhase).getD [])

/-- The honest prover's declaration: the window's registration names the report's two roots under
    their domains, and one compute audit is registered. -/
def declare (report : Message) : Option Message := do
  let [x] ← reader.report report | none
  let [i, o] := x.rows | none
  let e ← entryAt params 4
  some (enc [1, i.root * 1000 + scheme.domain (e.stamp .ingress 4) params.schedule,
    o.root * 1000 + scheme.domain (e.stamp .egress 4) params.schedule, 42])

/-- The honest prover's answers: each audit accepted for its registration. -/
def answer (ms : List Message) : Option Message := do
  let [_, d, _] := ms | none
  let d ← reader.declaration d
  some (enc (1 :: (d.windows.flatMap fun reg => [scheme.id reg, 1, 9]) ++
    d.audits.flatMap fun reg => [scheme.id reg, 1, 0]))

def protocol : Graph Ask 0 :=
  graph reader params "attester" "prover" "verifier" Ask.seen observe Ask.work (fun _ => declare) (Ask.coin, 8)
    fun _ => answer

/-- The honest prover: its first turn declares, its second answers. -/
def honest : Strategy := fun d => match d with
  | [[report]] => declare report
  | [_, ms] => answer ms
  | _ => none

/-- What the attester saw, and the verifier's coins. -/
def inputs (rows : List (List Bool) × List (List Bool)) (_ : Nat) : Provider Ask Id := fun
  | .seen => some rows
  | .work => some ()
  | .coin => some (List.replicate 8 true)

def traffic : List (List Bool) × List (List Bool) := ([[true, false], [], [true]], [[false], [true, true]])

/-- The verdict of a prover's run. -/
def verdict (σ : Strategy) : Option Message :=
  ((σ.play "prover" (inputs traffic) protocol nofun).run []).1 ()

-- An honest run is accepted.
#guard verdict honest = some [true]

-- A prover whose registration names another root is rejected.
#guard verdict (fun d => match d with
  | [[report]] => (declare report).map fun m => enc ((dec m).set 1 0)
  | _ => honest d) = some [false]

-- A prover whose answer is for another registration is rejected.
#guard verdict (fun d => match d with
  | [_, ms] => (answer ms).map fun m => enc ((dec m).set 1 0)
  | _ => honest d) = some [false]

-- A prover that sends no declaration is not accepted.
#guard verdict (fun _ => none) = none

end Toy
end Constructions.Network
