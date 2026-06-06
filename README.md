# Deep Reinforcement Learning for Dynamic Resource Allocation and Task Scheduling in Edge-based IoT Systems

> **Mini Project, Winter '26, Dhirubhai Ambani University (DAU)**
> EdgeSimPy for physically-grounded scheduling, pure PyTorch for federated learning.

> An Implementation of S. Mali et al., *["Federated reinforcement learning-based dynamic resource allocation and task scheduling in edge for IoT applications,"](https://www.mdpi.com/1424-8220/25/7/2197)* **Sensors**, vol. 25, no. 7, p. 2197, 2025.

| | |
|---|---|
| **Authors** | Dhruv Jain (202301272) · Yug Tejani (202301487) |
| **Mentor** | Prof. Abhishek Gupta |
| **Notebook** | [`bmp_2026.ipynb`](https://github.com/dhruvkjain/rl_for_dynamic_resource_allocation/blob/main/bmp_2026.ipynb) |
| **Slides** | [`bmp_presentation.pdf`](https://github.com/dhruvkjain/rl_for_dynamic_resource_allocation/blob/main/bmp_presentation.pdf) |

---

## Overview

IoT tasks have heterogeneous CPU, memory, latency, and deadline requirements that vary per device and over time. For each task we must decide **where to run it**, on the **Device, Edge, Fog, or Cloud** tier and **how much resource to allocate**. A wrong choice either wastes energy or breaches the latency SLA, and static offline policies do not generalise to dynamic workloads. On top of that, raw telemetry often cannot be centralised because of privacy constraints.

This project tackles three issues:

1. **Compare two scheduling paradigms** for the per-task tier+allocation decision:
   - **Method A:** an online RL agent (**Double DQN**)
   - **Method B:** a **BiLSTM-GRU-Attention** sequence predictor feeding a greedy heuristic
2. **Ground evaluation in physics.** All scheduling decisions run inside **[EdgeSimPy](https://github.com/EdgeSimPy/EdgeSimPy)**, a discrete-event edge simulator, so power is measured in **watts (W)** and latency in **milliseconds (ms)** rather than abstract units.
3. **Train without sharing raw data.** A **Federated Learning** layer (FedAvg) trains across 5 edge sites, and an **RL-based client selector** chooses which sites participate each round to cut communication while targeting the highest-signal sites.

<br/>
<br/>

## Our Research Findings

Mali et al. (Sensors 2025) compare BiLSTM-GRU against simple Best/First/Worst-Fit heuristics and measure **power *stability*** (variance across servers) - there the hybrid predictor wins. 

We instead compare against a **learned DQN** and measure **mean power per task** - there DQN wins.

<br/>
<br/>

---

## System model

### 4-tier chain topology

```
Device  ->  Edge  ->  Fog  ->  Cloud
```

Simulated with EdgeSimPy. Cluster utilisation decays between tasks (factor `0.92`), and power per tier follows a linear model:

```
P(ρ) = P_idle + ρ · (P_max − P_idle)
```

| Tier   | P_idle (W) | P_max (W) | Hop latency (ms) | CPU | Mem (MB) |
|--------|-----------:|----------:|-----------------:|----:|---------:|
| Device | 5          | 15        | 2                | 30  | 2048     |
| Edge   | 40         | 150       | 8                | 60  | 8192     |
| Fog    | 80         | 260       | 15               | 90  | 16384    |
| Cloud  | 120        | 400       | 35               | 100 | 32768    |

### State vector (16-dim)

- **4** - workload-type one-hot encoding
- **8** - scaled task features: `cpu, mem, latency, jitter` + 5-step rolling means of `cpu, mem, latency, exec_ms`
- **4** - per-tier cluster utilisation (exponential decay, α = 0.92)

### Action space (20 discrete)

`4 tiers × 5 allocation bins {50, 60, 70, 80, 90}%`

### Reward function

```
r = 1.0·r_f  −  0.2·P̃  −  0.3·(ℓ/100)  −  0.3·o
```

| Term | Meaning |
|------|---------|
| `r_f`  | **+1** if the task fits on the chosen tier, **−1** otherwise (feasibility) |
| `P̃`   | tier power / tier max power (normalised power) |
| `ℓ`    | hop latency + observed network latency |
| `o`    | over-provisioning = `max(0, alloc% − cpu_need%) / 100` |

A placement is feasible only if `cpu_used + δ ≤ CPU_tier` **and** `mem_used + μ ≤ Mem_tier`.

---

## The two schedulers

### Method A - Double DQN

- **Architecture:** `16 -> 128 -> 128 -> 20` (ReLU)
- **Loss / optimiser:** Smooth-L1, Adam (η = 1e-3), gradient clip 5.0
- **Replay buffer:** 10,000 transitions, batch 64
- **Exploration:** ε-greedy, 1.0 to 0.05 over 2,000 steps
- **Target network:** hard-synced every 200 gradient steps
- **Training:** 10 epochs over the 800-task stream

### Method B - BiLSTM-GRU-Attention + heuristic

- **Predictor:** window of 6 prior steps per device -> **BiLSTM (hidden 48)** -> soft attention -> **GRU (hidden 48)** -> linear head predicting `cpu, latency, exec_ms`
- **Training:** MSE loss, Adam + weight decay 1e-4, early stopping (patience 3)
- **Heuristic:** enumerate all 20 actions, filter infeasible ones via the capacity guard, then pick `arg min (0.35·Ẽ + 0.35·ℓ̃ + 0.30·o)`

---

## Federated learning

**Setup:** 20 devices split into 5 sites (4 each). Each site keeps a private data slice, a local DQN, and its own EdgeSimPy cluster. **No raw data ever leaves a site.**

**FedAvg round** (6 rounds × 3 local epochs):
1. Broadcast `w_global` to all 5 sites
2. Each site trains locally for 3 epochs
3. Each site uploads weights only (`w_local`)
4. Aggregate: `w_global = Σ (|D_k| / Σ|D_j|) · w_k`
5. Evaluate on the union of all test slices

**RL client selection** :- instead of using every site each round, a selector agent picks **3 of 5 sites** (≈40% less communication):

- **State (7-dim):** round progress + last reward + per-site selection frequency
- **Action:** pick k = 3 of 5 sites
- **Reward:** Δ global mean reward vs the previous round

Six selector variants are compared: `random`, `dqn`, `ddqn`, `dueling_dqn`, `dueling_ddqn`, `d4pg`.

---

## Dataset

- **Source:** Kaggle *[Multi-Tier IoT Resource Allocation Dataset](https://www.kaggle.com/datasets/ziya07/multi-tier-iot-resource-allocation-dataset)* - 1,000 rows.
- **Cadence:** 1 task per second (1 tick = 1 row).
- **Split:** 80/20 chronological i.e.  **800 train / 200 test**.
- **Raw columns:** CPU %, Memory MB, Latency ms, Jitter, Exec time, Sensor data, Workload type. The `Sensor_Data` text field is parsed into `temp_c` and `humidity_pct`.

> Place the CSV next to the notebook (or in a `data/` folder). The notebook auto-detects `iot_resource_allocation_dataset_full.csv` / `iot_resource_allocation_dataset.csv`, or falls back to the first `*.csv` it finds.

---

<br/>
<br/>

## Results

### Scheduler head-to-head (test set, 200 tasks)

| Method | Mean reward | SLA met | Mean power (W) | Mean latency (ms) |
|--------|------------:|--------:|---------------:|------------------:|
| **DQN**                     | 0.57 | 0.96 | **146.32** | 60.62 |
| BiLSTM-GRU-Attn + heuristic | 0.60 | 0.99 | 203.89 | 60.88 |
| Random (baseline)           | 0.43 | 0.90 | 112.25 | 50.04 |
| Actual-from-data (ref)      | 0.51 | 0.94 | 125.88 | 52.38 |

The DQN learns a **balanced tier preference dynamically** and uses the least power among the *learned* schedulers, while BiLSTM-GRU edges it on raw reward/SLA at the cost of much higher power. (Random/Actual look cheaper only because they place fewer tasks on costly tiers at a lower SLA.)

### Federated learning convergence

| Method | Final reward | Final SLA | Final power (W) | Final latency (ms) |
|--------|-------------:|----------:|----------------:|-------------------:|
| FedAvg (all clients) | 0.63 | 1.00 | 146.80 | 57.71 |
| FL + random          | 0.62 | 0.98 | 126.53 | 50.56 |
| FL + dqn             | 0.65 | 1.00 | 127.19 | 50.16 |
| FL + ddqn            | 0.61 | 0.96 | 108.23 | 44.98 |
| FL + dueling_dqn     | 0.57 | 0.96 | 141.97 | 49.20 |
| FL + dueling_ddqn    | 0.65 | 1.00 | 140.17 | 50.80 |
| FL + d4pg            | 0.56 | 0.96 | 119.14 | 49.56 |

RL-based client selection matches or beats FedAvg-all on reward/SLA while using only **3 of 5 sites per round** and `ddqn` reaches the lowest power and latency overall.

---

## References

1. S. Mali et al., *["Federated reinforcement learning-based dynamic resource allocation and task scheduling in edge for IoT applications,"](https://www.mdpi.com/1424-8220/25/7/2197)* **Sensors**, vol. 25, no. 7, p. 2197, 2025.
