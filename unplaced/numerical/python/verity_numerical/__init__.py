"""verity_numerical: the Python the proof system's benchmarks share.  ``unplaced/README.md`` says what a caller may
import (each module's ``__all__``) and what the package never does.

    bench       what a measured result must say about itself (``contract``), its interaction time, the census as Python
                and the synthetic input sets' command
    checker     one reference checker for the transition unit and the VU, witness generators, range lemmas,
                negative tests and the adversarial (exhaustive / SMT) search for accepted-but-wrong outputs
    settings    every environment variable the package reads
"""
