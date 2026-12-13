# core_hardware: the hardware description
`Core.HardwareDescription` is the hardware description in code: data sheets, locations and links, the views the
protocols read, and what the auditor brings (`Registration.Auditor`). The site log it is folded from is registration's. Hardware is a public parameter of a run, and no protocol's.

The guarantee: none of its own; `Properties.Core.HardwareDescription` states that registration's fold and checks over it are the spec's `Verity.HardwareDescription`.

Its Python mirror is `verity/hardware/device.py`, beside this package; registration's difftest (`hardware-difftest`) holds it to this one.

## Pieces
| piece | what it is | where |
| --- | --- | --- |
| the hardware description | `HardwareDescription`: sheets, locations, links, a sheet's digest (`Sheet.sha512`), the auditor and its views | `CoreHardware.lean` |
| its example | one node's onsite hardware description, which registration's and the account's examples read | `CoreHardwareExample.lean` |

## What varies
Nothing: one hardware description per registration; its figures are each sheet's (`DeviceFigures`).

## Interfaces
- From the base package: ratios (`Core.Ratio`, in `Base.Ratio`), in which a sheet's figures are written.
- It gives: the hardware description, to registration (`RegistrationLog.SiteLog`, `RegistrationLog.HardwareCheck`), the account and the network verifier.

## Try it
~~~sh
lake build   # here: builds the hardware description and its example
~~~
