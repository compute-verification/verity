# core_account: what an accounting protocol accounts for
`Core.Account` is a value beside a `Core.Protocol`: for each amount the protocol publishes, the part of the registered
hardware it is about, its unit, the side of the capacity it bounds and its error. `Account.rows` reads the answers.

The guarantee: none of its own; each accounting protocol's guarantee is stated over the amounts its account names.

Not yet: `rows` reads none of memory's further fields (`Amount.held`, `Amount.tiers`, `Account.alternatives`).

## Pieces
| piece | what it is | where |
| --- | --- | --- |
| the account | `Account`, its amounts (`Account.Amount`, `Part`, `Pool`) and `rows` | `CoreAccount.lean` |
| its example | the example protocol's account and `#guard`s on `rows` at the example hardware description | `tests/verity/protocols/lean/ProtocolExamples/Account.lean` |

## What varies
Each protocol's account is written with that protocol; a row's capacity is the hardware description's (`Account.Part.capacity`).

## Interfaces
- From the interface: answers (`Core.Answer`); the base package: ratios (`Core.Ratio`); `core_hardware`: the hardware description (`Core.HardwareDescription`).
- It gives: the accounting rows (`Account.Row`: `metric`, `capacity`, `verified`, `free` and `error`).

## Try it
~~~sh
lake build ProtocolExamples.Account   # in tests/verity/protocols/lean: elaborates the example's #guards, and fails on the first that doesn't hold
~~~
