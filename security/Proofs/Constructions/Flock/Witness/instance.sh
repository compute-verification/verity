#!/usr/bin/env bash
# Build masked Flock's closed instance (`Instance.lean`), which no default root loads, and audit its axioms.
# One module a call: `CircuitFile` alone takes 11 GB, and two of these side by side run a 15 GB machine out of memory.
# `Instance.lean` also loads close to Linux's default limit on a process's file mappings (65,284 of 65,530, measured);
# past it Lean fails with "failed to read file". Narrowing `import Lean` in `SessionLoop/Concrete/Fwd.lean` frees it.
set -euo pipefail
cd "$(dirname "$0")/../../.."
top=Proofs.Constructions.Flock.Witness.Instance
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The modules built on their own, each after its imports.
declare -A seen
order=()
visit() {
  local m file=../${1//.//}.lean
  [[ -z "${seen[$1]:-}" && -f $file ]] || return 0
  seen[$1]=1
  for m in $(sed -nE 's/^(public )?import (all )?(Proofs\.[^ ]*).*/\3/p' "$file"); do visit "$m"; done
  case $1 in
    Proofs.Flock.SessionLoop.Concrete.*|Proofs.Properties.Flock.Nets*|Proofs.Constructions.Flock.Witness.*) order+=("$1") ;;
  esac
}
visit "$top"

# The peak resident memory of the process compiling the module, and the part of it that is not mapped files, in MB:
# 0 where the module was already built.
peak() {
  local file=${1//.//}.lean pid rss anon hwm=0 own=0
  while kill -0 "$2" 2>/dev/null; do
    for pid in $(pgrep -f "/lean .*/$file " || true); do
      read -r rss anon < <(awk '/^VmHWM/ {h = $2} /^RssAnon/ {a = $2} END {print h + 0, a + 0}' "/proc/$pid/status" 2>/dev/null) || continue
      ((rss <= hwm)) || hwm=$rss
      ((anon <= own)) || own=$anon
    done
    sleep 0.5
  done
  echo $((hwm / 1024)) $((own / 1024))
}

printf '%-52s %8s %12s %12s\n' module seconds resident_MB own_MB
begin=$SECONDS
for m in "${order[@]}"; do
  start=$SECONDS
  lake build "$m" > "$work/log" 2>&1 &
  build=$!
  read -r resident own < <(peak "$m" "$build")
  wait "$build" || { grep -A12 -E '^(error|✖)' "$work/log" | grep -v '^trace' >&2 || tail -20 "$work/log" >&2; echo "$m does not build" >&2; exit 1; }
  printf '%-52s %8d %12d %12d\n' "$m" $((SECONDS - start)) "$resident" "$own"
done
printf '%-52s %8d\n' total $((SECONDS - begin))

theorem=FlockArgument.Witness.Copy16.masked_complete_instance
printf 'import %s\n#print axioms %s\n' "$top" "$theorem" > "$work/audit.lean"
axioms=$(lake env lean "$work/audit.lean")
echo "$axioms"
[[ $axioms == "'$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" ]] ||
  { echo "expected exactly propext, Classical.choice and Quot.sound" >&2; exit 1; }
