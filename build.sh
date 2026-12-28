#!/bin/bash
# build.sh RATTLE OUT: RATTLE is the rattle folder of a bootstrapped checkout
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"; out=$(cd "$2" && pwd)
cd "$1"
source bootstrap/steps.sh
compiler=$PWD/build/rattle
port=port/sfft
dependencies() {
  case $1 in $port) echo library/core library/std;; library/core) ;; *) echo library/core; sed -En 's|^ *(deps = \[)?"//([^"]*).*|\2|p' "${1%:*}/BUILD.bazel" | grep -vx library/core;; esac || true
}
crates() {
  if [ "$1" = $port ]; then for c in core os access heap global alloc std; do echo library/$c; done; echo $port
  else ( declare -A seen; visit() { local d; seen[$1]=yes; for d in $(dependencies "$1"); do [ "${seen[$d]:-}" ] || visit "$d"; done; echo "$1"; }; visit "$1" ); fi
}
root() { if [ "$1" = $port ]; then echo "$here/src/main.rs"; else ls "${1%:*}"/src/{lib,main}.rt 2>/dev/null; fi; }
[ -f "$out/std.bodies" ] || compile "$compiler" "$out" library/std bodies
for s in interface codegen-interface bodies; do source_step "$compiler" "$out" $port $s; done
jobs=()
for c in $(crates $port); do
  n=$(name "$c")
  if [ "$n" = sfft ] || [ ! -f "$out/$n.object" ]; then optimize_crate "$compiler" "$out" "$c" -O3 & jobs+=($!); fi
done
for j in "${jobs[@]}"; do wait "$j"; done
step "$compiler" "$out" sfft link --unproved "$out"/{core,os,access,heap,global,alloc,std,sfft}.object
install -m 755 "$out/sfft.link" "$out/sfft-rattle"
