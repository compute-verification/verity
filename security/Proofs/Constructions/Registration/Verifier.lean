module

public import Definitions.Registration.View
public import Properties.Core.Site
public import Properties.Registration.Premises

/-!
# The verifier, and the log it reads

`check` is the deployed check of a registration log, `Core.Registration.check`. `denote` reads a deployed log as the
model's: the same hardware, θ values and declarations, each builder with the compiler its digest names. The model has
no configuration item, which the check refuses, and no field for a θ value's checkpoint or a declaration's blocks.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Core.Registration (Log State)
open Core.Site.Registration (Auditor Composite)

/-- **The verifier**: the deployed check, with the log it folded where it accepts. -/
def accepted (A : Auditor) (c : Composite) (log : Log) : Option State :=
  (Core.Registration.check A c log).toOption

variable (compiler : String → Compiler)

def thetaOf (t : Core.Registration.Theta) : Registration.Theta :=
  { value := t.value, root := t.root, leaves := t.leaves, words := t.words, wordBits := t.wordBits, domain := t.domain }

def item? : Core.Registration.Item → Option Registration.Item
  | .theta t => some (.theta (thetaOf t))
  | .builder b => some (.builder ⟨b.digest, b.advice, compiler b.digest⟩)
  | .configuration _ => none

def declaredOf (d : Core.Registration.Declared) : Registration.Declared := ⟨d.day, d.program⟩

def entryOf : Core.Registration.Entry → Registration.Entry
  | .site e => Properties.Site.regEntry e
  | .information p items => .information p (items.filterMap (item? compiler))
  | .declaration p d => .declaration p (declaredOf d)

/-- **The log a deployed log denotes**, where `compiler` names each builder's compiler by its digest. -/
def denote (log : Log) : Registration := log.map (entryOf compiler)

/-- **The view a deployed view denotes.** -/
def viewOf (v : Core.Registration.View) : Registration.View where
  site := Properties.Site.site v.site
  theta := v.theta.map thetaOf
  builder := v.builder.map fun b => ⟨b.digest, b.advice, compiler b.digest⟩
  declarations := v.declarations.map declaredOf
  head := v.head
  heads := v.heads

end Verity.Constructions.Registration
