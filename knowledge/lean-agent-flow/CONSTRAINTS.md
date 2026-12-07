# CONSTRAINTS — index of given boundaries

Constraints are not choices: laws, external contracts, capacity, standing owner
limits — what shrinks the feasible set. State them at the edge; design freely
inside. Bodies live in `constraints/{YYYYMMDD}_{slug}.md`, beside this index; a changed constraint
gets a new dated entry (constraints are history too).

## Standing

| **Supra dual-5070 Ti** (2026-11-28, standing) | serving, gpu | 2× 5070 Ti 16 GB (equal 70-SM cards), arrived 11-26, confirmed live 11-28; qwen38 tables share this pair and re-measure within 0.4 tok/s. | `constraints/20261128_supra-dual-5070ti.md` |
| **Supra GPU lock discipline** (2026-11-28, standing) | serving, coordination | flock per run, never around a sweep; long holds declared in IN_FLIGHT with duration; owner's llama-server outranks all — wait, never kill. | `constraints/20261128_gpu-lock-discipline.md` |
| **Supra dual-Blackwell bar** (2026-11-24, superseded by C-20261128-01) | serving, gpu | Said 5070 Ti + 5060 Ti; the second 5070 Ti landed. | `constraints/20261124_supra-5070ti-5060ti.md` |
| **Supra two-GPU depth bar** (2026-11-24, superseded by C-20261124-02) | serving, gpu | Said 2× 5060 Ti; box is mixed. | `constraints/20261124_supra-two-gpu-depth.md` |
| **tmpfs paths are RAM-backed** (2026-12-03, standing) | fleet, infra | turbo `~/.cache`+`/tmp` AND supra `/tmp` are tmpfs: 100 MB+ artifacts and HF downloads go to disk (`/DATA/...`, `/home/tisaak/...`) only — past OOM, re-confirmed on supra 2026-12-03. | `constraints/20261203_tmpfs-paths-are-ram-backed.md` |
| **Turbo GPU0 chipset x4 slot** (2026-12-07, given) | qwen35moe, serving, hardware | Two fleet topology CLASSES, both first-class targets (D-20261207-03): turbo/X570 = CPU-direct x8 + chipset x4 (card0 pack 2.1x slower, measured); supra/X870E = Gen5 x8/x8 symmetric. Wire-hiding must win on both; speed rows from both hosts. | `constraints/20261207_turbo-gpu0-x4-chipset-slot.md` |
