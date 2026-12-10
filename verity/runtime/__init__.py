"""The deployment layer: a protocol-agnostic runtime for parties that exchange messages over channels. `runner` runs a
deployment's parties, live, simulated, replayed or mixed (`run`); `loop` a party of a spec, on the one loop Lean walks;
`stream` a party's side as another process or machine runs it; `sources` the clocks and coins. Outside code imports
from those four, the names the README's Interface section lists. Internal: `transcript`, a party's view and the record,
its public projection; `channels`, the pipes; `process`, a party in a process of its own; `framing`, a message's frame
and its parse; and `handshake`, the exchange that opens every channel. The layer reads no message's meaning and imports
no protocol: a party's interface is `verity.party`'s, what a protocol declares `verity.protocol`'s, the configuration
`verity.build`'s and what a message declares `verity.channel`'s.
"""
