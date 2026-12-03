---
id: T-20261204-02
date: 2026-12-04
status: parked
trigger: next build in any existing native/build-* tree, or next llama-swap reload
areas: [tooling, serving, multi-gpu]
question: Reconfigure stale build caches and model-server launch paths after the oblinfer rebrand.
---

# Rebrand migration: build caches + llama-swap launch paths

After `e7833e5`, every CMake tree configured before it holds `INGINE_*` cache entries and Makefile
targets for binaries that no longer exist under those names. Old binaries remain on disk under old
names until rebuilt — do not trust a stale `build-*/apps/serve/ingine-serve` as current (L-20261203-01
class trap: a mirror tree building from another tree).

- [ ] Reconfigure every tree on every box: `cmake -B native/<dir>` (drops stale `INGINE_*` cache
      entries; renames targets). Trees in use: `build-inkling`, `build-dev`, `build-tests`, `build-q35srv`,
      `build-q38srv`, `build-nh`, plus the supra mirror trees (`ob-ink-ep/build-ep`, `ob-lay`,
      `ob-38`, `ob-ink-38m`).
- [ ] `OBLINFER_ARCH_PACK` is the new `-D` name — update any scripted configure lines (pack READMEs
      already updated in-tree; mirror-tree helper scripts are not).
- [ ] llama-swap: each server definition that launches
      `.../apps/serve/ingine-serve` with `INGINE_*` env points at a deleted binary name — update the
      path to `.../apps/serve/oblinfer` (and its env) before the next reload, or the model fails to
      start. Verify with a load/unload cycle, not just a config save.
- [ ] After rebuild, delete the stale old-name binaries from build dirs so nobody benches an orphan:
      `find native/build-*/apps -name 'ingine-*' -delete`.
