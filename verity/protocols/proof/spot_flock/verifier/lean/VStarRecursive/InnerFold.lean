/-
What V*'s staging reads of the inner statement at the inner run's coins, from the Lean verifier and nothing the prover
sends: the extra claims at the link points (`Setup.extra`) and, per rep, the lincheck's circuit fold `comb`
(`CircuitFold.folded`) at the rep's fold points. `verity_flock.rec_vstage` hands `comb` to the algebra as a public
input.
-/
module

public import VStarRecursive.FlockPlainInner

@[expose] public section

namespace VStar.InnerFold

open Lean (Json)
open Flock

def hxs (a : Array F128) : Json := .arr (a.map (.str ·.toHex))

def claimJson (c : Claim) : Json := Json.mkObj [("value", .str c.value.toHex), ("skip", hxs c.skip), ("x", hxs c.x)]

def one (j : Json) (k : String) : V F128 := do f128OfHex (← Record.str j k)

def many (j : Json) (k : String) : V (Array F128) := do Record.f128s (← Record.arr j k)

/-- **The fold of the setup `st` at the points `pts`** (`rec_vstage.points`: `{"link": [[hex, ...], ...], "reps":
[{"alpha", "beta", "lw", "rho_in", "ts"}]}`): `{"m", "k_log", "extras", "reps": [{"comb"}]}`, `rec_vstage.stage`'s
`fold`. -/
def run (st : Setup) (pts : Json) : V Json := do
  let link ← (← Record.arr pts "link").mapM fun p => match p.getArr? with
    | .ok a => Record.f128s a
    | .error _ => throw "points: a link point is not a list"
  let extras ← st.extra link
  let reps ← (← Record.arr pts "reps").mapM fun rep => do
    let full ← st.fold.folded (← one rep "alpha") (← one rep "beta") (← many rep "lw") (← many rep "rho_in")
      (← many rep "ts")
    if full.size != 64 then throw "the circuit fold has the wrong width"
    pure (Json.mkObj [("comb", hxs full)])
  pure (Json.mkObj [("m", .num st.m), ("k_log", .num st.kLog), ("extras", .arr (extras.map claimJson)),
    ("reps", .arr reps)])

/-- `run` on the inner statement of the files at the sample `d`, set up as the inner run's record is
(`FlockPlainInner.innerSetup`). -/
def ofFiles (circuit pub : ByteArray) (partition : Json) (program : ByteArray) (d pts : Json) : V Json := do
  let (_, st) ← FlockPlainInner.innerSetup circuit pub partition (some program) d
  run (Setup.ofCircuit st) pts

end VStar.InnerFold
