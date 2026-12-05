module

public import Definitions.Core.RegisteredCircuit

/-!
# The declared circuit only grows (trusted)

The declared circuit `D` is the developer's own record of its computation, declared an interval at a time. As a
message it is the registration and each interval's advice (`RegisteredCircuit`): the registered compiler's output at
setup on the registered values, with one execution block appended for each interval's advice. `D_e`
(`RegisteredCircuit.upTo`) is that output by the end of interval `e`.

`Guarantees.DeclaredGrows`: `D_0` is the compiler's output at setup, `D` is `D_e` at the last interval, and `D_e`
contains `D_(e-1)` (`Verity.Contains`): each gate declared by the end of interval `e - 1` is a gate of `D_e` of the
same width, an input where it was one and otherwise reading the same gates and applying the same operation. Nothing
declared is changed or removed.
-/

@[expose] public section

namespace Verity

/-- **`D_e`, the declared circuit by the end of interval `e`**: the registered compiler's output on the registered
values and the advice of the first `e` intervals. -/
def RegisteredCircuit.upTo (d : RegisteredCircuit) (e : ℕ) : Compiler.Output :=
  d.B.run d.log.theta (d.a.take e)

/-- **The declared circuit only grows.** For every registration and advice: `D_0` is the compiler's output at setup
on the registered values, the declared circuit is `D_e` at the last interval, and for every interval `e`, `D_(e+1)`
contains `D_e`. -/
def Guarantees.DeclaredGrows : Prop :=
  ∀ d : RegisteredCircuit, d.upTo 0 = d.B.init d.log.theta ∧ d.upTo d.a.length = d.out ∧
    ∀ e, Contains (d.upTo e).D (d.upTo (e + 1)).D

end Verity
