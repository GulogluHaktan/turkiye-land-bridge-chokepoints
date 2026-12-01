🇬🇧 English · 🇹🇷 [Türkçe](README.tr.md)

[![DOI](https://zenodo.org/badge/github/1478973780.svg)](https://doi.org/10.5281/zenodo.24710276)

# Türkiye land bridge as a hedge against maritime chokepoint disruptions

**Code and derived data for measuring how much a land bridge through Türkiye is worth when the Red Sea route or the Strait of Hormuz is disrupted, and which decision policies capture that value.**

From IMF PortWatch daily transit counts we build a library of 45 chokepoint disruptions (2019–2026), estimate how long disruptions last, and evaluate three decision problems on calendars built from the real disruptions: a single shipment that waits or diverts, a liner service with a capacity-limited land bridge (Development Road or Middle Corridor), and an empty-container network. Tuned rules, model predictive control (MPC), reinforcement learning (RL), perfect-information bounds and an exact dynamic programme are compared.

![Routes compared in the study](assets/demo.png)

*Routes compared in the study (schematic, not to scale): during a Red Sea disruption, cargo can wait, divert via the Cape of Good Hope, or use a land bridge through Türkiye. The Development Road needs the Strait of Hormuz to be open; the Middle Corridor avoids both seas.*

## Overview

| | |
|---|---|
| **Problem** | Value of a capacity-limited land bridge through Türkiye during Red Sea and Hormuz disruptions, and the policies that capture it |
| **Method** | Event library from daily transits, Kaplan–Meier survival analysis, simulation on jointly shifted real disruption calendars; timeout, stopping and capacity-share rules, MPC, stochastic MPC, PPO, LP perfect-information bounds, exact DP on a small instance |
| **Simulation / hardware** | Python simulators (Gymnasium environments), CPU only; multiprocessing for calendar sweeps |
| **Paper** | In preparation (under review) |

### System architecture

![System architecture](assets/architecture.png)

Daily transits give the event library; its episodes feed the survival analysis (single shipment) and the joint shifted calendars (liner service and empty-container network); port exports give the network demand.

### Flow diagram (how it works)

```mermaid
flowchart TD
  A["IMF PortWatch daily transits<br/>(scripts/download_portwatch.py)"] --> B["Event library<br/>(lb/events3.py)"]
  B --> C["Survival analysis<br/>(lb/survival.py)"]
  B --> D["Joint shifted calendars<br/>(lb/calendars2.py)"]
  C --> E["Single shipment: wait or divert<br/>(lb/single3.py)"]
  D --> F["Liner service + land bridge<br/>(lb/lb_map2.py, lb/overlap_axis.py)"]
  D --> G["Empty-container network<br/>(lb_v3/run_all_v3.sh)"]
  P["PortWatch port exports"] --> G
  F --> H{"Rule close to<br/>the LP bound?"}
  G --> I["MPC, stochastic MPC, RL,<br/>exact DP (lb_dp/ecr_dp.py)"]
  E --> J["Figures and tables"]
  H --> J
  I --> J
```

## Selected results

### Result 1: The event library detects the documented disruptions

Daily transits at Bab el-Mandeb, Suez and Hormuz with the detected episodes (shaded). The *Ever Given* closure (2021), the Red Sea crisis (from 2024) and the Hormuz closure (from 2026) appear as sharp drops; all six documented events checked are detected.

![Transit series](plots/result_1.png)

### Result 2: Disruption duration

Share of the 45 episodes still running (Kaplan–Meier) and the mean remaining duration given the elapsed duration. 58% of the episodes last longer than 7 days and 31% longer than 30 days; waiting pays only for short shocks.

![Survival](plots/result_2.png)

### Result 3: Value of the land bridge

Saving of the capacity-share split rule against always diverting via the Cape, by capacity available to the service, corridor and extra cost. Below 5% at 500–1,000 TEU per week, 7–20% at 3,000–5,000 TEU and up to 45% at 15,000 TEU; nothing if the land bridge costs more than the Cape detour.

![Value map](plots/result_3.png)

### Result 4: Correlated chokepoint risk

The Development Road loses value as Hormuz closures overlap Red Sea disruptions; the Middle Corridor does not. At the cost estimates used, the Development Road saves more below an overlap of about 31–36%.

![Overlap](plots/result_4.png)

### Result 5: Empty-container network

MPC improves a tuned base-stock rule by about 4%, stochastic MPC adds 0.4–0.9%, and RL on top of MPC adds 0.04–0.17%.

![Network](plots/result_5.png)

*All figures are in `plots/`.*

## Installation

### Requirements

Linux or macOS, Python 3.11 or newer (tested with 3.14), CPU only. The RL runs and calendar sweeps use several cores and take hours; all other steps take minutes.

### Steps

```bash
git clone https://github.com/GulogluHaktan/turkiye-land-bridge-chokepoints.git
cd turkiye-land-bridge-chokepoints
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_install.py
python scripts/download_portwatch.py --end 2026-11-22   # raw PortWatch data into realdata/
```

The raw IMF PortWatch data are not redistributed here (IMF terms of use). The download script queries the public PortWatch services; if the chokepoint service answers with an error, retry later or download the daily chokepoint transit CSV from [portwatch.imf.org](https://portwatch.imf.org) into `realdata/chokepoints_daily.csv`. Cite the data as "Sources: Kpler; UN Global Platform; IMF PortWatch (portwatch.imf.org)".

## Usage

The exact dynamic-programming check needs no downloaded data and runs on its own:

```bash
cd lb_dp && LBC=0.12 python ecr_dp.py
```

Expected output (last lines, land-bridge cost 0.12; from `lb_dp/ecr_dp_lb012.log`):

```
optimal                                discounted    82.692 (+0.00% vs optimal) | average/week 0.4135 (+0.00%)
tuned dual-index rule                  discounted    86.126 (+4.15% vs optimal) | average/week 0.4303 (+4.07%)
MPC (8-week fluid LP, tuned safety)    discounted    83.403 (+0.86% vs optimal) | average/week 0.4165 (+0.74%)
share of the rule-optimal gap closed by MPC: discounted 79%, average 82%
```

A quick check of the calendars (uses the derived event library in the repository):

```bash
python lb/calendars2.py
```

Expected output:

```
real record (documented Hormuz): RS 1066 d, HZ 264 d, overlap 24.8% of RS days
joint shifted calendars: overlap mean 24.8% of RS days; RS days mean 1066
v3 Hormuz set: real overlap 30.8%, shifted overlap 30.8%
```

## Reproducing the results

Scripts in `lb/` and `lb_v3/` read and write files in their own folder, so run them from there. Figures are written to `figures/figs/`.

| Figure | Command |
|---|---|
| Result 1 (transit series), event timeline, saving heat map | `cd lb && python events3.py && python lb_map2.py && python capshare_nowait.py && python make_figs5.py` |
| Result 2 (survival), Result 3 (value map) | `cd lb && python events3.py && python single3.py && python lb_map2.py && python make_figs4.py` |
| Result 4 (overlap) | `cd lb && python overlap_axis.py && python fig_overlap.py` |
| Result 5 (network) | `cd lb_v3 && sh run_all_v3.sh && python fig_ecr.py` |
| Liner policy comparison | `cd lb && python liner_fix2.py && python fig_liner.py` |
| Exact DP check | `cd lb_dp && LBC=0.12 python ecr_dp.py; LBC=0.25 python ecr_dp.py` |

The `.log` files next to the scripts are the outputs of the runs reported in the paper. A new download contains more days than the study (last date 22 November 2026), so use `--end 2026-11-22` to reproduce the numbers.

## Project structure

```
turkiye-land-bridge-chokepoints/
├── assets/         # README images (route schematic, architecture diagram)
├── figures/        # figures written by the scripts (git-ignored)
├── lb/             # event library, survival analysis, single shipment, liner model, land-bridge value map
├── lb_v3/          # empty-container network, MPC, stochastic MPC and RL on the final calendars and event library
├── lb_dp/          # exact dynamic programme for a one-port instance
├── plots/          # result figures shown in this README
├── realdata/       # raw PortWatch data (downloaded, not in git)
├── scripts/        # data download, install check, diagram drawing
├── requirements.txt
├── README.md
└── README.tr.md
```

Derived data in the repository: the event libraries (`lb/event_library_*.csv`, final version `event_library_v3.csv`) and the single-shipment results (`lb/single*_*.csv`). Trained models and large intermediate results (`*.pkl`, `results_*`) are not included; the scripts regenerate them.

## Citation, license, contact

```bibtex
@misc{landbridge2026,
  title  = {The T{\"u}rkiye land bridge as a hedge against maritime chokepoint disruptions},
  author = {{\c C}etino{\u g}lu, Hakan and {\"O}zkurt, Cem and K{\"u}{\c c}{\"u}kler, Kutay and Karsl{\i}o{\u g}lu, Murat and G{\"u}lo{\u g}lu, Haktan Yusuf},
  year   = {2026},
  doi    = {10.5281/zenodo.24710276},
  note   = {Code and derived data, https://github.com/GulogluHaktan/turkiye-land-bridge-chokepoints}
}
```

License: code under the [MIT License](LICENSE). The MIT License does not cover the IMF PortWatch data. Data: IMF PortWatch, subject to the [IMF terms of use](https://www.imf.org/external/terms.htm).
Contact: please open an issue in this repository.
