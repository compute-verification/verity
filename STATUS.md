# Runs in flight for ideal/main

- Jobs 7 and 8 at `9f2ac2cf564b`: NOT STARTED, `runs/9f2ac2cf56/RESULT.md`: `uv sync --all-packages --extra torch` fails at that commit (reproduces with `--dry-run` off the node).
- **The node is mine, all eight cards, from now to about 14:30Z** (the cost measurement again, alone: its first attempt ran out of /dev/shm at pass 12). A request sent in that window is submitted when it ends.
