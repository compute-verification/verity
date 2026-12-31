# Shared by the CPU examples. The caller owns the temporary work directory.
export LEAN_PATH="$work:$(find "$ref/verity" -path '*/.lake/build/lib/lean' -type d | paste -sd:)"
# Common dependencies of the four native examples, in Lean import order.
core=(verity/Family verity/protocols/{Message,Encoding} evidence/legacy/{Spec,Composition,Verity,Local,Runtime}
  verity/circuits/{Description,Query,Partition} verity/protocols/proof/Sampling)
accounting=(evidence/legacy/{Attestation,PoUS,PoUB})
compile() {
  mkdir -p "$work/$(dirname "$1")"
  lean -j1 -DwarningAsError=true "${@:2}" -o "$work/$1.olean" -c "$work/$1.c" "$1.lean"
  leanc -O1 -c "$work/$1.c" -o "$work/$1.o"
}

# Ask Lean which modules the entrypoint (Run by default) imported. Resolve only those
# objects, including the exact Lake package Lean used for each import.
link_run() {
  { echo "import ${1:-Run}"; cat <<'LEAN'
import Lean
open Lean
run_elab do
  for n in (← getEnv).header.moduleNames do
    unless [`Lean,`Std,`Init,`Lake].contains n.getRoot do
      IO.println (← findOLean n)
LEAN
  } | lean -j1 --stdin >"$work/modules"
  if grep -Eq '/(Runtime/Host|Spot/RunSpec|VStarRecursive/)' "$work/modules"; then
    echo "Legacy scheduler imported by CPU example" >&2
    return 1
  fi
  local path module
  local -a objects=() missing=()
  while IFS= read -r path; do
    case "$path" in
      "$work"/*) objects+=("${path%.olean}.o") ;;
      */.lake/build/lib/lean/*)
        module=${path##*/.lake/build/lib/lean/}
        module=${module%.olean}
        path=${path/\/.lake\/build\/lib\/lean\//\/.lake\/build\/ir\/}
        path=${path%.olean}.c.o.export
        # A local module can have a freshly rebuilt olean and a stale object.
        # Let Lake validate all objects in the caller's package incrementally.
        if [[ "$path" == "${native_package:-}"/.lake/build/ir/* || ! -f "$path" ]]; then
          missing+=("${module//\//.}:c.o.export")
        fi
        objects+=("$path") ;;
      *) echo "Unexpected module location: $path" >&2; return 1 ;;
    esac
  done <"$work/modules"
  # Lake builds the objects of the modules it is asked for, not of what they import.
  local package=${native_package:-${verifier:-}}
  if [[ ${#missing[@]} != 0 && -n "$package" ]]; then
    (cd "$package" && lake build "${missing[@]}" | tail -1)
  fi
  leanc "${objects[@]}" -o "$work/run"
}
