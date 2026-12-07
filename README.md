# GCN 16-Bit Numerical Precision Study (Cora)

A bare-metal C++ experiment comparing **6 16-bit number formats** on a 2-layer Graph Convolutional Network (`1433 → 16 → 7`, Cora, 200 epochs) using the [Stillwater Universal](universal/sw) library, audited against an **80-bit `long double`** ground truth.

---

## Formats Tested

| Format | C++ Type (`sw::universal`) | Description |
|--------|----------------------------|-------------|
| `cfloat16-NoSub` | `cfloat<16, 5>` | FP16 without subnormals (flush-to-zero) |
| `cfloat16-WithSub` | `cfloat<16, 5, uint16_t, true, false, false>` | Exact IEEE 754 FP16 (`half`) with subnormals |
| `BFloat16` | `bfloat16` | 1 sign, 8 exponent, 7 mantissa bits |
| `Posit16 (es=1)` | `posit<16, 1>` | Standard Posit16 ($es=1$) |
| `Posit16 (es=2)` | `posit<16, 2>` | Posit16 ($es=2$), wider dynamic range |
| `Posit16 (es=1) + Quire` | `posit<16, 1>` + `quire` | Exact quire accumulation in graph edge summation |

## Training Modes

1. **Mode 1 — Vanilla GD** (`lr = 0.5`)
2. **Mode 2 — Pure 16-bit Adam** (`lr = 0.01`, optimizer moments stored in 16-bit)
3. **Mode 3 — Double Adam** (`lr = 0.01`, optimizer moments stored in 64-bit `double`)

---

## Results (200 Epochs, vs 80-bit Ground Truth)

| Mode | Format | Test Acc | Val Loss | MAE | Max Error | Flips |
|------|--------|:---:|:---:|:---:|:---:|:---:|
| Mode 1 (Vanilla GD) | `cfloat16-NoSub` | 19.30% | 1.9343 | 5.24×10⁻⁴ | 4.32×10⁻² | 21 |
| Mode 1 (Vanilla GD) | `cfloat16-WithSub` | 25.80% | 1.9155 | 1.15×10⁻⁴ | 1.06×10⁻² | 5 |
| Mode 1 (Vanilla GD) | `BFloat16` | 26.20% | 1.9181 | 9.40×10⁻⁴ | 7.54×10⁻² | 25 |
| Mode 1 (Vanilla GD) | `Posit16 (es=1)` | **27.60%** | **1.9124** | 4.36×10⁻⁵ | 1.88×10⁻³ | 2 |
| Mode 1 (Vanilla GD) | `Posit16 (es=2)` | 26.50% | 1.9150 | 6.00×10⁻⁵ | 3.67×10⁻³ | 3 |
| Mode 1 (Vanilla GD) | `Posit16 (es=1) + Quire` | 27.50% | 1.9125 | **3.15×10⁻⁵** | **9.07×10⁻⁴** | **1** |
| Mode 2 (Pure 16b Adam) | `cfloat16-NoSub` | 43.60% | 6.9872 | 9.32×10⁻³ | 2.19×10⁻¹ | 1 |
| Mode 2 (Pure 16b Adam) | `cfloat16-WithSub` | 77.70% | 0.8152 | 1.72×10⁻³ | 5.59×10⁻² | 1 |
| Mode 2 (Pure 16b Adam) | `BFloat16` | 14.90% | 1.9390 | 0.00×10⁰ | 0.00×10⁰ | 0 |
| Mode 2 (Pure 16b Adam) | `Posit16 (es=1)` | 77.80% | 0.8066 | 2.81×10⁻⁴ | 1.01×10⁻² | 1 |
| Mode 2 (Pure 16b Adam) | **`Posit16 (es=2)`** | **80.30%** | 0.8323 | 3.30×10⁻⁴ | 9.90×10⁻³ | **0** |
| Mode 2 (Pure 16b Adam) | `Posit16 (es=1) + Quire` | 77.80% | **0.8058** | **2.38×10⁻⁴** | **4.18×10⁻³** | **0** |
| Mode 3 (Double Adam) | `cfloat16-NoSub` | 71.20% | 1.2453 | 3.32×10⁻³ | 1.66×10⁻¹ | 6 |
| Mode 3 (Double Adam) | `cfloat16-WithSub` | 80.20% | 0.8300 | 6.57×10⁻⁴ | 2.46×10⁻² | 0 |
| Mode 3 (Double Adam) | `BFloat16` | **80.30%** | 0.8517 | 4.81×10⁻³ | 1.97×10⁻¹ | 1 |
| Mode 3 (Double Adam) | `Posit16 (es=1)` | 80.20% | 0.8320 | 2.25×10⁻⁴ | 1.19×10⁻² | 0 |
| Mode 3 (Double Adam) | `Posit16 (es=2)` | **80.30%** | 0.8308 | 3.30×10⁻⁴ | 1.08×10⁻² | 0 |
| Mode 3 (Double Adam) | `Posit16 (es=1) + Quire` | 80.20% | **0.8307** | **1.94×10⁻⁴** | **3.20×10⁻³** | **0** |

### Key Takeaways
- **Subnormals matter for FP16:** `cfloat16-NoSub` fails (`19.3%` / `43.6%` / `71.2%`); enabling IEEE 754 subnormals (`cfloat16-WithSub`) recovers to `77.7%` / `80.2%`.
- **Pure 16-bit Adam:** `BFloat16` collapses (`14.9%`) due to its 7-bit mantissa; `Posit16 (es=2)` is the only format to reach `80.30%` without 64-bit optimizer states.
- **Accuracy vs Precision:** Under 64-bit Adam (Mode 3), `cfloat16-WithSub`, `BFloat16`, and `Posit16` all tie at `80.2–80.3%` test accuracy, while `Posit16 (es=1)` has **2.9× lower MAE** than `cfloat16-WithSub` and **21× lower MAE** than `BFloat16`.
- **Quire:** Cuts worst-case `Max Error` by **2.1×–3.7×** across high-degree hub nodes without changing final accuracy on a 2-layer GCN.

---

## Quick Start

Requires `g++` (C++20), `python3` with `reportlab`, and `pdftoppm` (`poppler-utils`).

```bash
cd experiment_200ep_3modes

# Compile
g++ -std=c++20 -O3 -I../universal/sw src/cpp/train_2layer_gd_200ep.cpp -o train_mode1_gd
g++ -std=c++20 -O3 -I../universal/sw src/cpp/train_2layer_pure16_adam_200ep.cpp -o train_mode2_pure16_adam
g++ -std=c++20 -O3 -I../universal/sw src/cpp/train_2layer_double_adam_200ep.cpp -o train_mode3_double_adam
g++ -std=c++20 -O3 -I../universal/sw src/cpp/evaluate_3modes_numerical_accuracy.cpp -o evaluate_3modes_numerical_accuracy

# Run
./train_mode1_gd
./train_mode2_pure16_adam
./train_mode3_double_adam
./evaluate_3modes_numerical_accuracy

# Plot
python3 src/python/plot_all_modes.py
python3 src/python/plot_numerical_accuracy_3modes.py
python3 src/python/plot_master_compiled_summary.py
```

Outputs are saved in `experiment_200ep_3modes/results/logs/` and `experiment_200ep_3modes/results/plots/`.
