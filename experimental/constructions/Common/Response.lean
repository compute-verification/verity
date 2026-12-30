module

/-! A response can be transformed independently of the useful result. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Common

def mapResponse {Y T R : Type} (f : T → R) : Y × T → Y × R :=
  Prod.map id f

theorem mapResponse_fst {Y T R : Type} (f : T → R) (p : Y × T) :
    (mapResponse f p).1 = p.1 := rfl

theorem mapResponse_comp {Y T R U : Type} (f : T → R) (g : R → U) (p : Y × T) :
    (p |> mapResponse f |> mapResponse g) = mapResponse (g ∘ f) p :=
  Prod.map_map id f id g p

end Constructions.Common
