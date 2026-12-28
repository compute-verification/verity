"""Usage: verity calibrate learning COMMAND [ARGS]

Measure complexity on CPU
  task               Minimize total input to copies of F across a finite task (Lean)
  local              Minimize total input bits and capped block count on one trace

Separate matrix experiments on enwik8
  fit                Train a JAX learner on enwik8 and measure development perplexity
  frontier           Measure one unrestricted pre-training recipe
  continuation       Search or confirm a program on fresh starts
  regrade            Rank recipes or score continuations against the frontier

Inspect a program without training data
  catalog            Compile full-sized Llama, DeepSeek and GRPO recipes
  structure          Inspect a functional update and its tensor dependencies
  build              Compile compact matrix circuits for one or more programs
  replay-bound       Bound jointly hard work using a small forward state
  projection-cover   Cover forward weights, activations and running sums

Analyze saved runs
  survey             Compare glue structure and Boolean costs across saved graphs
  collect            Import reference and continuation measurements
  envelope           Find the best observed loss at each matrix budget
  dot-bounds         Price cuts through the saved matrix products

  grade              Reproduce the earlier single-curve analysis

Use COMMAND --help for arguments. See calibration/learning/README.md for a first run.
"""

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "--list"):
        print(__doc__.rstrip())
        return
    command, *args = argv
    if command in ("collect", "envelope", "dot-bounds"):
        from . import population

        return population.main(argv)
    if command == "catalog":
        from .experiments.jax_training import catalog

        return catalog(args)
    if command == "fit":
        from .experiments.jax_training import fit

        return fit(args)
    if command == "local":
        from . import local as action
    elif command == "task":
        from . import task as action
    elif command == "frontier":
        from .experiments import frontier as action
    elif command == "continuation":
        from .experiments import continuation as action
    elif command == "regrade":
        from .experiments import reference as action
    elif command == "replay-bound":
        from .conjectures import joint as action
    elif command == "structure":
        from .experiments import jax_training as action
    elif command == "survey":
        from . import survey as action
    elif command == "build":
        from . import build as action
    elif command == "projection-cover":
        from .witnesses import blocks as action
    elif command == "grade":
        from .experiments import gain as action
    else:
        raise SystemExit(
            f"verity calibrate learning: invalid choice {command!r}. Use --help to list commands."
        )
    return action.main(args)
