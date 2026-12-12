"""A stand-in for `product spec serve`: each line asks a spec's parties or its entries, which it answers as the specs
`product spec` hosts have them: the two lists, and PoUS's setup, Pearl+'s run and registration, which are no list."""
import json
import sys

PARTIES = {"verity/remote/v1": ["verifier", "prover"], "verity/onsite/v1": ["verifier", "prover", "network", "memory"],
           "verity/pous/p2/v4/setup": ["prover", "verifier"], "adaptive(verity/pouw/pearl-plus/v1)": ["prover", "verifier"],
           "adaptive(verity/registration/log/v1)": ["prover", "verifier"]}
ENTRIES = {"verity/remote/v1": ["verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"],
           "verity/onsite/v1": ["verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run",
                                "verity/pouw/pearl-plus/v1", "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1",
                                "verity/wipe/v0"],
           "verity/pous/p2/v4/setup": [], "adaptive(verity/pouw/pearl-plus/v1)": [],
           "adaptive(verity/registration/log/v1)": []}
ASKS = {"parties": PARTIES, "entries": ENTRIES}

for line in sys.stdin:
    asked = json.loads(line)
    said = ({"error": f"spec: {asked['spec']} is none here"} if asked["spec"] not in PARTIES else
            ASKS[asked["ask"]][asked["spec"]] if asked["ask"] in ASKS else
            {"error": f"the stand-in answers no {asked['ask']}"})
    print(json.dumps(said), flush=True)
