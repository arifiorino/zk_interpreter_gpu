#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src="$PWD/benchmarks/protocols/sql_full"
repo="$PWD/sxt-proof-of-sql"
out="$PWD/benchmarks/protocols/build/sql_full"
deps="$PWD/benchmarks/sumcheck/build/deps"
mkdir -p "$out" "$deps"
work=$(mktemp -d "${TMPDIR:-/tmp}/zksql.XXXXXX")
echo "Proof of SQL temporary build directory $work" >&2
export CARGO_HOME=${CARGO_HOME:-"$work/cargo"}
export CARGO_NET_GIT_FETCH_WITH_CLI=true
export CUDA_HOME=${CUDA_HOME:-/sw/apps/cuda/12.8}
export CARGO_TARGET_DIR="$work/target"
export BLITZAR_LIBRARY_PATH="$deps"

fetch() {
    local name=$1 digest=$2 url=$3
    if [[ ! -f "$deps/$name" ]]; then
        curl --fail --silent --show-error --location --retry 2 "$url" -o "$work/$name"
        echo "$digest  $work/$name" | sha256sum --check -
        cp "$work/$name" "$deps/$name"
    fi
    echo "$digest  $deps/$name" | sha256sum --check -
}
fetch blitzar-sys-1.109.0.crate \
    01501cbdb71fff69fe3ab325fb43a83223dc0ba796cdd08038aca02e4f461ac8 \
    https://static.crates.io/crates/blitzar-sys/blitzar-sys-1.109.0.crate
fetch libblitzar-linux-x86_64.so \
    19617abcb1621ac7bae445406ff7389a7f6de2098cb530bbedbd93bc1bfdc648 \
    https://github.com/spaceandtimelabs/blitzar/releases/download/v1.109.0/libblitzar-linux-x86_64.so
mkdir "$work/blitzar-sys"
tar -xzf "$deps/blitzar-sys-1.109.0.crate" --strip-components=1 -C "$work/blitzar-sys"
# Use the verified shared object in place of the crate's download at build time.
# The original Rust bindings and GPU code remain unchanged.
sed -i '/^\[build-dependencies/,$d' "$work/blitzar-sys/Cargo.toml"
cat > "$work/blitzar-sys/build.rs" <<'RS'
fn main() {
    println!("cargo:rustc-link-search=native={}", std::env::var("BLITZAR_LIBRARY_PATH").unwrap());
    println!("cargo:rustc-link-lib=dylib=blitzar-linux-x86_64");
}
RS
cat > "$work/build.rs" <<'RS'
fn main() {
    println!("cargo:rustc-link-search=native={}/lib64", std::env::var("CUDA_HOME").unwrap());
}
RS
cp "$src/bench.rs" "$src/Cargo.lock" "$work/"
cp "$repo/crates/proof-of-sql-benches/src/utils/benchmark_accessor.rs" "$work/"
sed "s|@SOURCE@|$repo|g" "$src/Cargo.toml.in" > "$work/Cargo.toml"
cd "$work"
cargo +nightly build --locked --release -j "${CARGO_BUILD_JOBS:-16}"
features=$(cargo +nightly tree --locked -e features -i blitzar)
grep -q 'blitzar feature "gpu"' <<< "$features"
if grep -q 'blitzar feature "cpu"' <<< "$features"; then
    echo 'Unexpected Blitzar CPU-only switch' >&2
    exit 1
fi
cp target/release/sql "$out/sql"
