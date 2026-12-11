# core_site: the registered hardware
`Core.Site` is the registered hardware in code: data sheets, locations and links folded from the registration log
(`Site.ofLog`), and the views the protocols read. Hardware is a public parameter of a run, and no protocol's.

The guarantee: none of its own; `Properties.Core.Site` states that its fold and checks are the spec's `Verity.Site`.

Its Python mirror is `verity/site/device.py`, beside this package; registration's difftest (`site-difftest`) holds it to this one.

## Pieces
| piece | what it is | where |
| --- | --- | --- |
| the Site | `Site`: sheets, locations, links, the log's entries, refusals and digests, and its views | `CoreSite.lean` |
| its example | one node's onsite Site, which registration's and the account's examples read | `CoreSiteExample.lean` |

## What varies
Nothing: one Site per registration; its figures are each sheet's (`DeviceFigures`).

## Interfaces
- From the base package: ratios (`Core.Ratio`, in `Base.Ratio`), in which a sheet's figures are written.
- It gives: the Site, to registration (`RegistrationLog.SiteCheck`), the account, the network verifier and on site.

## Try it
~~~sh
lake build   # here: builds the Site and its example
~~~
