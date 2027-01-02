module

public import verity.math.Determination

@[expose] public section
namespace Verity

/-- At unlimited cost an arbitrary function on the reachable inputs suffices.
    This also applies to histories and to values without a bit encoding. -/
scoped notation:50 X:51 " ⟶[∞,0] " Y:51 => Determines X Y

end Verity
