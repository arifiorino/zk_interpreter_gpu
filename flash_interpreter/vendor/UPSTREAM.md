# Vendored Dory dependencies

These directories contain the library sources of `dory-pcs` 0.5.0 and
`dory-derive` 0.3.0 from [a16z/dory](https://github.com/a16z/dory), distributed
under the included MIT or Apache 2.0 licenses. The corresponding published
crate source is available at:

- https://docs.rs/crate/dory-pcs/0.5.0/source/
- https://docs.rs/crate/dory-derive/0.3.0/source/

The source was materialized from the published docs.rs source views because
the development environment could not contact the Cargo registry. Syntax
highlighting whitespace around integer suffixes was normalized back into Rust
tokens. The vendored manifests retain the library dependencies and features;
upstream examples, benchmark targets, and development dependencies are omitted.

Local packaging changes:

- `dory-pcs/src/error.rs` and `src/primitives/serialization.rs` implement the
  standard `Display`, `Error`, and conversion traits explicitly instead of using
  the `thiserror` procedural derive. Public variants and error text are preserved.
- `tracing` is pinned to 0.1.41 so the cached tracing-attributes 0.1.29 can be
  used for offline builds. Tracing instrumentation is preserved.
- The derive dependency is a relative path to the vendored 0.3.0 crate.
- `dory-pcs/src/regression_tests.rs` adds local protocol, tampering, hidden
  evaluation, homomorphism, and serialization regression tests.

The Dory protocol equations and transcript ordering are upstream code. In
particular, these sources include the opening-point binding fix from 0.4.0;
the earlier 0.3.0 ZK protocol must not be substituted.
