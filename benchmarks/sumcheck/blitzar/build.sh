#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# blitzar 4.3.0's packaged Cargo.lock resolves blitzar-sys to 1.109.0.
# The published C library exposes GPU sumcheck independently of Proof of SQL.
mkdir -p build/deps
fetch() {
    local file="$1" url="$2" sha="$3"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 2 --silent --show-error "$url" -o "$file.part"
        printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | sha256sum -c -
}
fetch build/deps/libblitzar-linux-x86_64.so \
    https://github.com/spaceandtimelabs/blitzar/releases/download/v1.109.0/libblitzar-linux-x86_64.so \
    19617abcb1621ac7bae445406ff7389a7f6de2098cb530bbedbd93bc1bfdc648
fetch build/deps/blitzar_api.h \
    https://raw.githubusercontent.com/spaceandtimelabs/blitzar/v1.109.0/cbindings/blitzar_api.h \
    729595e276b8771d64fa446d144471310112997e241bf8cbb7954d28d89ee0b1

cuda=${CUDA_HOME:-/sw/apps/cuda/12.8}
gmp=${GMP_ROOT:-/sw/apps/gmp/6.3.0}
boost=${BOOST_ROOT:-/sw/apps/boost/1.87.0}
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra blitzar/prove.cpp -o build/blitzar \
    -Ibuild/deps -I"$cuda/include" -I"$boost/include" -I"$gmp/include" \
    -Lbuild/deps -L"$cuda/lib64" -L"$gmp/lib" \
    -Wl,-rpath,'$ORIGIN/deps' -Wl,-rpath,"$cuda/lib64:$gmp/lib" \
    -lblitzar-linux-x86_64 -lcudart -lcrypto -lgmp
