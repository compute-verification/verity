module

/-! A response can be transformed independently of the useful result. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Common

def mapResponse {Y T R : Type} (f : T → R) : Y × T → Y × R :=
  Prod.map id f

end Constructions.Common
