---
id: T-20261204-01
date: 2026-12-04
status: parked
trigger: next server start or env refresh on any box
areas: [serving, process]
question: Migrate deployed config and env to the oblinfer brand after e7833e5.
---

# Rebrand migration: config + env (owner, per box)

The rebrand commit `e7833e5` does NOT read old brand paths. Per box (both two-16 GB rigs and anywhere
`ingine` was deployed):

- [ ] `mv ~/.config/ingine ~/.config/oblinfer` (the wrapper and installer now read/write
      `~/.config/oblinfer/env`; the saved `INGINE_MODEL_DIR` line inside it must also become
      `OBLINFER_MODEL_DIR`).
- [ ] Rename exported env: `INGINE_MODEL_DIR`, `INGINE_ABLATION`, `INGINE_CTX`, `INGINE_EXTRA_ARGS`
      → `OBLINFER_*`. Grep the deploy surface for what actually sets them (shell profiles, systemd
      units, container env files, cron/bench scripts):
      `grep -rl INGINE_ ~/.config ~/.bashrc ~/.profile /etc/systemd 2>/dev/null`.
- [ ] Systemd: any installed `inkling-ingine` unit → `inkling-oblinfer`
      (`systemctl disable --now inkling-ingine; re-run installer option 5`), and `~/.local/bin/ingine`
      is stale — option 5 installs `~/.local/bin/oblinfer` now; remove the old symlink.
- [ ] `~/.nv/nvidia-application-profiles-rc.d/50-ingine`: the installer writes `50-oblinfer` now.
      The old file keys on the procname `ingine-serve`, so after the rename it matches nothing —
      remove it and re-run the installer step that writes it (P0-state bonus, ~0.8% tg).
- [ ] `scripts/ingine` is gone (`git mv` → `scripts/oblinfer`); any hand-written cron/alias pointing at
      it needs the new path.
