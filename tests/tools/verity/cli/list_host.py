"""A stand-in for `product spec serve`: each line asks a list's parties, which it answers as the lists' specs have them."""
import json
import sys

PARTIES = {"verity/remote/v1": ["verifier", "prover"], "verity/onsite/v1": ["verifier", "prover", "network", "memory"]}

for line in sys.stdin:
    asked = json.loads(line)
    said = PARTIES[asked["spec"]] if asked["ask"] == "parties" else {"error": f"the stand-in answers no {asked['ask']}"}
    print(json.dumps(said), flush=True)
