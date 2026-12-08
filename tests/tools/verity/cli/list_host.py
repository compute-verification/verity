"""A stand-in for `product spec serve`: each line asks a list's parties or its entries, which it answers as the lists'
specs have them."""
import json
import sys

PARTIES = {"verity/remote/v1": ["verifier", "prover"], "verity/onsite/v1": ["verifier", "prover", "network", "memory"]}
ENTRIES = {"verity/remote/v1": ["verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"],
           "verity/onsite/v1": ["verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run",
                                "verity/pouw/pearl-plus/v1", "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1",
                                "verity/wipe/v0"]}
ASKS = {"parties": PARTIES, "entries": ENTRIES}

for line in sys.stdin:
    asked = json.loads(line)
    said = ({"error": f"spec: {asked['spec']} is none here"} if asked["spec"] not in PARTIES else
            ASKS[asked["ask"]][asked["spec"]] if asked["ask"] in ASKS else
            {"error": f"the stand-in answers no {asked['ask']}"})
    print(json.dumps(said), flush=True)
