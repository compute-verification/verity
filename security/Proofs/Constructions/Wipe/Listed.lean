import CoreOnsite
import Proofs.Constructions.Wipe.Sound

/-!
# What onsite's list runs of the wipe
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

/-- **What onsite's list runs**: its `wiped` entry is the wipe's own rounds, whose last is `verify`, and no tie of the
list names the wipe. -/
theorem listed : _root_.Core.Onsite.wiped = .ofRun _root_.Core.Onsite.tied _root_.Core.Onsite.ties
      MemoryAttester.WipeProtocol.protocol (MemoryAttester.WipeSpec.hosted MemoryAttester.WipeProtocol.protocol) id
      MemoryAttester.WipeSpec.case ∧
    _root_.Core.Composition.readers _root_.Core.Onsite.tied _root_.Core.Onsite.ties
      MemoryAttester.WipeProtocol.protocol = [] :=
  ⟨rfl, by decide +kernel⟩

end Verity.Constructions.Wipe
