# Unmodified native Ludo sources

Minimal quoted-include closure and three Python adapters copied from the supplied
KVCompass checkout at commit `dd2bf779b66dc850fb8db65d978e3bf54a81184e`.
`source_manifest.json` records the exact SHA256 of each upstream file.
The original checkout is not modified. No native binary is shipped.

The author's wrappers retain their MIT license in `LICENSE`. Vendored Smash,
FarmHash, and debugbreak files retain their original copyright/license headers;
the Apache 2.0 license text is also included as `LICENSE.Apache-2.0`.
Build scripts use this subset by default, so a server checkout of this repository
does not need a second clone of the author's repository.

Since 0.3.1 the build copies this source into its output directory and applies
audited portability repairs to that copy. The files here remain unmodified;
`src/kvcompass_ascend/native_build.py` and the generated `repairs.json` identify
the changed headers/binding and their input/output hashes. A successful compile
also requires a first-insert smoke in a fresh process.
