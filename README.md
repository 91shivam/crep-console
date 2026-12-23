# CReP Console — Receiver-Initiated Repair

Interactive browser console and companion experiment scripts for **CReP** (*"Receiver-Initiated Repair for Noisy Multi-Agent Communication: When Is Repair Worth the Cost?"*).

The web console ([index.html](index.html), mirrored identically in [crep-console.html](crep-console.html)) runs entirely client-side with zero build step and zero backend dependencies.

---

## Repository Contents

| Path | Description |
| --- | --- |
| [index.html](index.html) | Self-contained interactive web console (served as homepage on static hosts) |
| [crep-console.html](crep-console.html) | Identical mirror copy of `index.html` |
| [scripts/](scripts/) | Standalone Python experiment scripts (`crep_10_1_grid.py`–`crep_10_8_loss_trained.py`) and [scripts/README.md](scripts/README.md) |
| [README.md](README.md) | Project and console overview |

---

## Console Views

1. **Overview (`1`)** — Hero summary card with live headline metrics (`p = 0.20`), noise-sweep chart, and Semester IV report reconciliation (`Table 2` / `Table 4`).
2. **Live session (`2`)** — Step-by-step interactive `8 × 8` grid simulation with belief display, message trace, policy selector (`Mismatch rule`, `Capped at 3`, `First flag only`, `Ask once`, `Random`, `No repair`, `Oracle`), and `Persistent` / `Fresh-per-step` message mode toggle.
3. **Benchmark (`3`)** — Paired-seed evaluation across policies with Wilson 95% CIs (success) and normal-approximation 95% CIs (mean return), single-line CI table (`#ex-table`), CI whisker bars, `Persistent` / `Fresh-per-step` toggle, and CSV export (`succ_ci_lo`, `succ_ci_hi`, `ret_ci_lo`, `ret_ci_hi`).
4. **Detection & checks (`4`)** — Collision structure and detection law across geometric check schemes:
   - `parity` (`M = 2`)
   - `dir4` (`M = 4`, cardinal E/W/N/S)
   - `directional` (`M = 5`, null + E/W/N/S)
   - `dir8` (`M = 8`, angular octants via `atan2(dy, dx)`)
   - Includes the **Alphabet sweep (Corollary 4.5)** chart and exact collision enumeration table against the measured cost ratio threshold.
5. **Cost & return channel (`5`)** — Finite-horizon dynamic programming and noisy return-channel analysis:
   - Loss-aware backward induction (`theoryPolicy(p, extra, { loss })`) for return loss `r ∈ [0, 1]`.
   - Interactive **Forward noise `p`** and **Bandwidth weight `λ_bw`** sliders.
   - Interactive **DP policy heatmap (`ask[F][m]`)** with `Extra λ_q` and `Loss r` sliders highlighting the `m = 1` exception.
   - Live **Post-hoc bandwidth trade-off (Figure 6)** chart using §7.5 total bits per transmission (`Dir-5 = 5`, `Parity = 3`, `No-check random = 2`, `No repair = 2`).
6. **Transfer (`6`)** — Evaluates geometry transfer across `8 × 8` (4 goals) and `12 × 12` (4 or 5 goals) boards using each board's own goal coordinates on both initial transmissions and retransmissions, with a balanced `3 × 2` KPI grid and single-pass chart/table evaluation.
7. **Method notes (`7`)** — Protocol description, reproducibility details, stated limitations, and provenance-separated **cited** experimental tables from the Semester IV final report (**Tables 1, 6, 7, and 9**) with inline `CITED` badges.

---

## Evidence Provenance

The console strictly separates three classes of numbers:

- **`LIVE`** — Rule-based policy evaluations, collision counts, detection rates, posterior probabilities, and crossover points computed in the browser from seeded simulations (report Tables 2–5 & 8).
- **`DERIVED`** — Post-hoc bandwidth accounting (report Table 10, Figure 6) reweighting fixed-policy returns by transmitted bit counts.
- **`CITED`** — Verbatim summaries from the Semester IV final report (Tables 1, 6, 7 & 9) requiring trained checkpoints or external MPE2 dynamics.

---

## Core Technical Details

- **Reproducibility:** Four independent seeded streams keyed by episode index (`scenario`, `channel`, `policy`, `return-loss`).
- **Loss-aware backward induction:**
  $$Q_{\text{act}}(f, m) = c_m b_f + V(f, m-1)$$
  $$Q_{\text{ask}}(f, m) = c_q + \text{extra} + (1 - r)\bigl(\pi_0 V(0, m-1) + \pi_1 V(1, m-1)\bigr) + r\,V(f, m-1)$$
  $$V(f, m) = \min\bigl(Q_{\text{act}}(f, m),\, Q_{\text{ask}}(f, m)\bigr)$$
- **Post-hoc bandwidth accounting:**
  $$\bar{R}_\lambda = \bar{R}_0 - \lambda \cdot B$$
- **Selectivity controls:** `once` asks at step 0 only; `first_flag` asks at most once per episode when `F = 1`.
- **Null test:** `Fresh-per-step` mode redraws a fresh transmission on each move step to confirm that `no_repair`, `mismatch`, and `oracle` converge when messages do not persist.

---

## Interface & Accessibility

- **Typography:** `Inter` and `JetBrains Mono` with local system font fallbacks for offline use.
- **Theme toggle:** Top-bar `Light / Dark` switcher (`localStorage` persisted) with dark-framed canvas charts so plots stay high-contrast on light backgrounds and projectors.
- **Navigation & motion:** Keyboard shortcuts (`1–7`), floating hover/focus tooltips on the collapsed icon-only sidebar (`≤ 1240px`), subtle tab fade-ins and card hover polish, and full `@media (prefers-reduced-motion: reduce)` support.

---

## Companion Python Scripts

Standalone Python scripts covering report sections §10.1–10.8 (`Tables 2–9`) are located in [scripts/](scripts/). See [scripts/README.md](scripts/README.md) for script mappings and run commands.

---

## Running & Deployment

- **Local:** Open [index.html](index.html) directly in any modern browser, or serve the folder locally:
  ```bash
  python3 -m http.server 8765
  ```
- **Static hosting:** Deploy directly with **GitHub Pages**, **Netlify Drop**, or **Vercel** — no build step required (`index.html` is served automatically as the homepage).
