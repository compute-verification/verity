module

public import InferenceOnlyVerifier.Theta

/-!
# What θ's provenance check's acceptance means

`InferenceOnlyCheck.Theta.evaluate` (`verity/protocols/policy/inference_only/verifier/lean/InferenceOnlyCheck/Theta.lean`) is the inference-only check of
record: the policy check, then each θ entry's provenance against the trusted input, the runs' records, the run's own
record, the program function's parameters and the registration log's θ items. What θ must hold is registered
information: public data the deployment's registration log registers as θ.

* `ThetaProvenance`: on every instance and trusted input it accepts, the trusted input's records are in R6's chain from
  a record that opens it (`Chained`), the run's own record is one of them and is this Program's whatever θ is (its
  `program` is the Program's SHA-512), the parameters are the trusted input's (`ParamsOf`), and every θ entry `t`
  is `HeldRegistered`: its provenance cites a value and a root, the trusted input's θ items hold an item of that value
  under that root, and the run's own record registers the parameter whose input node θ names under that same root.

What this does not give is what no check sees, since commitments are hiding: that equal roots hold equal values (the
binding premise the reduction would name, `InferenceOnly.Assumptions.RootsBind`, not stated in Lean yet), and that the
data a θ item registers was public and not computed off the books. Nor does it give what the policy's check does not
read: that the trusted input's θ items are those of a registration log the registration protocol accepts, the
deployment's, and that the log registers them before its first declaration.
`theta-width` (the cited value's dimensions give the parameter's gates) is checked but not stated here: under the
binding premise equal roots already give equal rows.

Proved as `InferenceOnlyCheck.Properties.SecurityProofs.ThetaProvenance : InferenceOnlyCheck.Properties.ThetaProvenance` in
`Proofs.Properties.InferenceOnly.Theta`.
-/

@[expose] public section

namespace InferenceOnlyVerifier.Properties

open Lean (Json)
open Flock.Program (Prog Ty)
open InferenceOnlyVerifier.Theta (getD strAt digest lastWith ownersOf itemOf)

/-- `log` is the runs' records in R6's chain, oldest first: every record has a digest, the first record's `previous` is
`null`, and each later record's `previous` is the digest of the record before it. -/
def Chained (log : Array Json) : Prop :=
  ∀ n < log.size, (∃ d, digest log[n]! = .ok d) ∧ (n = 0 → getD log[n]! "previous" = .null) ∧
    ∀ m d, n = m + 1 → digest log[m]! = .ok d → strAt log[n]! "previous" = some d

/-- `ps` are the parameters the trusted input `tr` gives, `[[name, type], ...]` in order. -/
def ParamsOf (tr : Json) (ps : Array (String × Ty)) : Prop :=
  ∃ a, getD tr "params" = .arr a ∧ a.size = ps.size ∧
    ∀ n < a.size, ∃ b, a[n]! = .arr b ∧ b.size = 2 ∧ b[0]! = .str ps[n]!.1 ∧ Ty.ofJson b[1]! = .ok ps[n]!.2

/-- The trusted input `tr` holds the runs' records `log`, in R6's chain, the run's own record `run`, one of them
named by its digest, the parameters `ps` and the registration log's θ items `items`. -/
def TrustedHolds (tr : Json) (log : Array Json) (run : Json) (ps : Array (String × Ty)) (items : Array Json) : Prop :=
  getD tr "log" = .arr log ∧ Chained log ∧
    (∃ n < log.size, log[n]! = run ∧ ∃ r, digest run = .ok r ∧ strAt tr "run" = some r) ∧ ParamsOf tr ps ∧
    getD tr "theta" = .arr items

/-- θ entry `t` of `j`, whose fields are `i`'s and whose Program is `P`, holds registered information, as the θ items
`items`, the run's record `run` and the parameters `ps` show it. Its provenance, entry `t` of `j`'s `provenance`, is of
the `registered` kind and cites the value `V` and the root `R`, and `items` hold an item of the value `V` (the first of
that name) under the root `R`. θ names the root input node `k`, one of the parameter `ps[p]`'s input nodes (`ownersOf`:
the parameters lowered onto the root's input nodes). And the run's own record registers that parameter under the same
root `R`. -/
def HeldRegistered (j : Json) (i : Instance) (P : Prog) (items : Array Json) (run : Json)
    (ps : Array (String × Ty)) (t : Nat) : Prop :=
  ∃ (prov : Array Json) (V R : String),
    getD j "provenance" = .arr prov ∧ prov.size = i.theta.size ∧
    strAt prov[t]! "kind" = some "registered" ∧
    strAt prov[t]! "value" = some V ∧ strAt prov[t]! "root" = some R ∧
    (∃ e, itemOf items V = some e ∧ strAt e "root" = some R) ∧
    ∃ (k p : Nat) (own : Array (Option Nat)), natOf? i.theta[t]! = some k ∧ ownersOf P ps = some own ∧
      own[k]? = some (some p) ∧
      ∃ e', lastWith run "registered" "value" ps[p]!.1 = some e' ∧ strAt e' "root" = some R

/-- What acceptance on `j` with the trusted input `tr` means: `j`'s fields (`parse`, which reads them as
`Properties.InferenceOnly.Parses` states, `parse_ok`) and Program `P`, and the trusted records, run, parameters and θ
items, where the run's own record is `P`'s, whatever θ is, and against which every θ entry is `HeldRegistered`. -/
def ProvenanceHeld (j tr : Json) : Prop :=
  ∃ (i : Instance) (P : Prog) (log : Array Json) (run : Json) (ps : Array (String × Ty)) (items : Array Json),
    parse j = .ok i ∧ Flock.Program.decode i.program.toUTF8 = .ok P ∧ TrustedHolds tr log run ps items ∧
      strAt run "program" = some (Flock.hexOf P.sha512) ∧ ∀ t < i.theta.size, HeldRegistered j i P items run ps t

/-- **θ holds what the registration log's θ items register.** On every instance `j` and trusted input `tr` that
`InferenceOnlyCheck.Theta.evaluate` accepts, `ProvenanceHeld j tr`. -/
def ThetaProvenance : Prop :=
  ∀ (j tr out : Json), Theta.evaluate j tr = .ok out → ProvenanceHeld j tr

end InferenceOnlyVerifier.Properties
