# Upstream engine snapshot — Strata v0.2.40 / engine 0.1.92

Source: [Niko1221/Strata](https://github.com/Niko1221/Strata), commit
`715c2c3b1d19d4b87b1a930e20a3286d25765d11` (`upstream/main`, fetched 2026-12-23).
Engine version from `engine/CMakeLists.txt`: **0.1.92**.

This directory is an isolated copy of the upstream `engine/` subtree
(`git archive upstream/main engine`). It is **not** built by the fork's root
CMake build and does not touch the running P2200 Gemma 4 services.

Licence: MIT, as upstream — see the fork's top-level `LICENSE` and each
subtree's own notices. The `src/glimmer/` subtree (Meta Muse-Glimmer 1.5
cleanroom engine, added upstream in Strata 0.2.38) carries its own
provenance comments; model weights are **not** part of this snapshot.

Japanese notes: [docs/UPSTREAM_ENGINE.ja.md](../docs/UPSTREAM_ENGINE.ja.md).