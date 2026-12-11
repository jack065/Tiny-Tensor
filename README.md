# Mini-Tensor: a 3-tile GF180MCU Mini-GPU, golden model and ablations

Mini-Tensor is a small, disaggregated 4-bit "GPU". It is built from three
[Tiny Tapeout](https://tinytapeout.com) tiles on the open GF180MCU process, taped out on the
**Tiny Tapeout GF 26g** shuttle, and orchestrated by the RP2040 on the Tiny Tapeout demo board.
All results in this repository are pre-silicon.

This repository holds the bit-exact Python golden model of the three tiles, an RTL replay harness
that checks the model cycle-by-cycle against the Verilog, four reproducible ablation studies
and their figures.

The full tape-out RTL, cocotb testbenches, hardening configs and GDS summaries are in the three tile repositories:

| Tile | Repository (full tape-out RTL) | Top module | Size | Flip-flops | Synth. area | Est. power | f<sub>max</sub> typ / slow corner |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| 1 | [jack065/tinytapeout_MXFP4_Quantizer](https://github.com/jack065/tinytapeout_MXFP4_Quantizer) | `tt_um_mxfp4_quant` | 1×1 | 52 | 12,403 µm² | 1.34 mW | ~39.2 / ~22.8 MHz |
| 2 | [jack065/tinytapeout_4x4_systolic_array](https://github.com/jack065/tinytapeout_4x4_systolic_array) | `tt_um_mxfp4_tensor_core` | 1×2 | 351 | 62,739 µm² | 7.01 mW | ~36.1 / ~19.6 MHz |
| 3 | [jack065/tinytapeout_vector_sfu](https://github.com/jack065/tinytapeout_vector_sfu) | `tt_um_vector_sfu` | 1×1 | 114 | 30,079 µm² | 2.88 mW | ~34.7 / ~18.9 MHz |

The figures come from each repository's `GDS_SUMMARY.md` (LibreLane flow, `gf180mcuD`, 40 ns constraint).
All three tiles are DRC- and LVS-clean.

The slowest tile, Tile 3, sets the system clock limit: 18.9 MHz at the worst-case slow corner and 34.7 MHz at the typical corner.
The RP2040 drives all tiles at 18 MHz (55.56 ns per cycle).

Unmodified copies of the three `src/project.v` files are vendored in [`rtl/`](rtl/) (see
[`rtl/SOURCES.md`](rtl/SOURCES.md) for the commit pins), so the RTL replay and the ablations run from this repository alone.
The golden-model self-check against each tile's own golden model also needs the three tile repositories (see [How the golden model is verified](#how-the-golden-model-is-verified)).

---

## Contents

- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [System architecture](#system-architecture)
- [Tile reference (pin maps and protocols)](#tile-reference)
- [How the golden model is verified](#how-the-golden-model-is-verified)
- [The four ablations and headline results](#the-four-ablations)
- [RTL behaviours that shape the results](#rtl-behaviours-that-shape-the-results)
- [Assumptions of the system model](#assumptions-of-the-system-model-ablation-4)
- [Acknowledgements](#acknowledgements)

---

## Repository layout

```
Mini-Tensor/
├── golden_model.py          bit-exact model of Tiles 1-3, Tile 2 host schedules, Ozaki helpers
├── run_ablations.py         the four ablations -> results/*.csv
├── seed_sweep.py            Ablation 1 over seeds 42-46 (run_ablations.py calls it)
├── plot_figures.py          IEEE 1-column figures -> figures/*.pdf + 300-DPI *.png
├── requirements.txt
├── rtl/                     vendored tile RTL (unmodified) + SOURCES.md commit pins
├── rtl_check/
│   ├── run_rtl_check.py     builds stimulus traces from the golden model, runs them on the RTL
│   └── replay_test.py       cocotb test that replays a trace cycle-by-cycle
├── results/                 CSVs, assumptions, run metadata
├── figures/                 fig_ablation_quant, fig_ablation_cycles, fig_system_breakdown
└── data/                    stories260K.bin (downloaded on first run, git-ignored)
```

## Quick start

You need Python 3.10 or newer. [Icarus Verilog](https://steveicarus.github.io/iverilog/) is only needed for the RTL replay.

```bash
# the three tile repos sit next to Mini-Tensor; the golden-model self-check reads their test/golden.py
git clone https://github.com/jack065/tinytapeout_MXFP4_Quantizer.git
git clone https://github.com/jack065/tinytapeout_4x4_systolic_array.git
git clone https://github.com/jack065/tinytapeout_vector_sfu.git
git clone https://github.com/jack065/Mini-Tensor.git && cd Mini-Tensor
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. optional: check the golden model against the RTL (Icarus Verilog + cocotb)
PATH=$PWD/.venv/bin:$PATH python rtl_check/run_rtl_check.py

# 2. run all four ablations (~30 s; downloads stories260K.bin, ~1 MB, into data/)
.venv/bin/python run_ablations.py

# 3. regenerate the figures
.venv/bin/python plot_figures.py
```

Every run is deterministic (seed 42). Ablation 1 is also repeated for seeds 42–46 (`seed_sweep.py`, called by `run_ablations.py`). `run_ablations.py --n-ozaki N` changes the number of Ozaki GEMMs (default 1000).

| Output | What it holds |
| :--- | :--- |
| `results/ablation1_quant.csv` | per-layer QSNR (activation, weight, propagated output) for 7 modes × CNN and LLM layers, plus IF4 block statistics |
| `results/ablation1_summary.csv` | model-level metrics: CNN top-1; LLM logit cosine, MSE, top-1 agreement and perplexity |
| `results/ablation1_blockfmt.csv` | IF4 census: % INT4 / E2M1 / tie blocks, all-zero blocks, activation-weight format mismatch |
| `results/ablation2_ozaki.csv` | 1000-GEMM exactness verification and Tile 2/1/3 cycle costs of every Ozaki schedule |
| `results/ablation3_dualbank.csv` | Tile 2 cycle breakdowns, 1-slot vs 2-slot PE, for 4 workloads |
| `results/ablation4_system.csv` | end-to-end time split (silicon / bus / tt-mux / RP2040) at 18 and 34.7 MHz, for 2 tt-mux cases |
| `results/ablation4_assumptions.json` | every host-side parameter used by Ablation 4 |
| `results/rtl_check.csv` | RTL replay results (traces, output checks, cycles) |
| `results/ablation1_seeds.csv`, `ablation1_seeds_summary.csv`, `ablation1_seed_pairs.csv` | Ablation 1 per seed, mean ± SD per mode, and paired per-seed differences between modes |
| `results/run_meta.json` | seed, data source, self-check results, runtime |

---

## System architecture

```
          ┌──────────────────────────── RP2040 (Tiny Tapeout demo board) ─────────────────────────────┐
          │  flash (weights: E2M1 nibbles + E8M0)   host glue: INT8 staging, im2col, partial-sum      │
          │  scaling, RMSNorm, RoPE, attention, softmax, sampling      PIO bus driver @ 18 MHz        │
          └───────────────┬──────────────────────────────────────────────────────────────────────────┘
                          │  ui_in[7:0] control  ·  uio[7:0] bidirectional data (2 cycles / byte)
                    ┌─────┴─────┐  tt-mux: exactly one project is active at a time
          ┌─────────┴──┐  ┌─────┴──────────┐  ┌────────────┐
          │  Tile 1    │  │  Tile 2        │  │  Tile 3    │
          │  Quantizer │  │  4x4 Tensor    │  │  Vector    │
          │  INT8 →    │  │  Core, 5 fmts  │  │  SFU, 8 ops│
          │  E2M1/INT4 │  │  dual-bank W   │  │  OZAKI_ACC │
          └────────────┘  └────────────────┘  └────────────┘
```

The tiles do not talk to each other. Every tensor goes through the RP2040, and only one tile is
selected at a time through the Tiny Tapeout project mux (tt-mux).

A quantized linear layer therefore runs as follows:

1. Tile 1 converts INT8 activations into 4-bit codes plus E8M0 block scales.
2. Tile 2 computes the GEMM in 4×4 tiles and the host reads back 16-bit partial sums.
3. The host applies the block scales.
4. Tile 3 applies the activation function or recombines Ozaki limbs.

All transfers use one protocol: data on `uio[7:0]`, latched on the rising edge of a `bus_strobe` pin
(`ui_in[6]` on every tile). `bus_dir` (`ui_in[5]`) turns the bus around.

---

## Tile reference

### Tile 1: `tt_um_mxfp4_quant`, two-pass streaming quantizer

| Pin | Function |
| :--- | :--- |
| `ui_in[1:0]` | `op_mode`: `00` CLEAR, `01` PASS1 (absmax), `10` PASS2 (quantize), `11` META readback |
| `ui_in[2]` | `cfg_midmax`: 0 = OCP shift `floor(log2 absmax) - 2`; 1 = Midmax (+1 when the two bits below the leading one are `11`) |
| `ui_in[3]` | `cfg_fmt`: 0 = E2M1 nibbles, 1 = symmetric INT4 `[-7, 7]` (Ozaki mode: 0 = high limb, 1 = low limb) |
| `ui_in[4]` | `cfg_ozaki`: output the raw limb `x[7:4]` (signed INT4) or `x[3:0]` (UINT4) |
| `ui_in[5]` / `ui_in[6]` / `ui_in[7]` | `bus_dir` / `bus_strobe` / `blk_commit` (latches the E8M0 scale) |
| `uo_out[3:0]` | quantized nibble · `uo_out[4]` `q_valid` · `uo_out[5]` `best_fmt` (1 = INT4 had lower L1 error) · `uo_out[6]` all-zero block · `uo_out[7]` `scale_ready` |
| `uio` in / out | INT8 samples / META bytes: `E8M0`, `absmax`, `sat_count`, `{7'b0, best_fmt}` |

The quantizer works in two passes over each block:
- **Pass 1** streams the block (any length; K = 32 in this work) and tracks `absmax`.
- **Pass 2** streams the same block again. It evaluates E2M1 (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, round-to-nearest-even with a sticky bit) and INT4 in parallel, and accumulates both L1 errors in saturating 12-bit counters.

On an error tie, `best_fmt` selects E2M1.

### Tile 2: `tt_um_mxfp4_tensor_core`, 4×4 multi-format tensor core

| Pin | Function |
| :--- | :--- |
| `ui_in[2:0]` | `fmt_mode`: `000` E2M1×E2M1 · `001` INT4×INT4 · `010` UINT4×UINT4 · `011` INT4(W)×UINT4(A) · `100` UINT4(W)×INT4(A) |
| `ui_in[3]` | `bank_sel`: compute reads bank `bank_sel`; `LOAD_WEIGHTS` writes the **other** bank |
| `ui_in[4]` | `scale_en` for the shared barrel shifter |
| `ui_in[5]` / `ui_in[6]` / `ui_in[7]` | `bus_dir` / `bus_strobe` / `scale_commit` |
| `uo_out` | `[2:0]` perf counter · `[3]` result valid · `[4]` busy · `[5]` overflow · `[7:6]` FSM state |
| `uio` out | 8-byte little-endian readback of the four signed 16-bit accumulators (rotating, non-destructive) |

| Command byte | Payload | Action |
| :--- | :--- | :--- |
| `0x00` PING | – | accumulator 0 := `0xA55A` |
| `0x40` LOAD_WEIGHTS | 8 bytes (16 nibbles, row-major W[r][c]) | fill one 4×4 bank (2 nibbles per byte; each PE holds one weight per bank) |
| `0x80 \| (n-1)` LOAD_ACT_RUN | 2n bytes (n ≤ 8 vectors of 4 nibbles) | fill the 16-byte activation buffer, then run 4n cycles: `acc[r] += Σ_v Σ_c W[r][c]·a_v[c]` |
| `0xC0` CLEAR | – | zero the accumulators and flags |
| `0xC1` RERUN_ACT_BUF | – | re-run the buffered activations against the selected bank/format |
| `0xC2` SET_SCALE | 1 byte (signed 4-bit shift) | barrel-shift amount applied on `scale_commit` (4 cycles, saturating) |

### Tile 3: `tt_um_vector_sfu`, vector special-function unit

| Pin | Function |
| :--- | :--- |
| `ui_in[2:0]` | `sfu_op`: `0` RELU · `1` LEAKY_RELU (x/8) · `2` SILU (PWL sigmoid × x, 8-cycle shift-add) · `3` MAXPOOL/ARGMAX · `4` AVGPOOL (sum) · `5` EW_ADD · `6` EW_MUL (16-cycle shift-add) · `7` OZAKI_ACC |
| `ui_in[4:3]` | `shift_cfg`: INT8 output shift `>> {4, 6, 8, 10}`; for OZAKI_ACC: `×1`, `×16`, `×256`, or `3` = clear |
| `ui_in[5]` / `ui_in[6]` / `ui_in[7]` | `bus_dir` / `bus_strobe` / `sfu_start` |
| `uo_out` | `[3:0]` argmax index (or multiply counter) · `[4]` busy · `[5]` valid · `[6]` saturation |
| `uio` | writes: `op_a` lo, hi, `op_b` lo, hi · reads: saturated INT8 result, or the 24-bit OZAKI_ACC (3 bytes) |

---

## How the golden model is verified

Three checks tie the golden model to the hardware:

1. **Against each repo's cocotb golden model** (`golden_model.self_check()`, which runs at the start of every ablation run):
   - The check loads `test/golden.py` from the three tile repositories, cloned next to `Mini-Tensor/`. A tile whose repository is missing is skipped, and `results/run_meta.json` records it as `*_SKIPPED`.
   - Tile 1 is checked exhaustively over all 256 INT8 inputs × 6 shifts and all 128 `absmax` values × both Midmax settings, plus 2,000 random blocks, each run under every `cfg_fmt` × `cfg_midmax` combination and both Ozaki limbs.
   - Tile 2: 3,000 random tiles, each with 1–8 vectors in one of the 5 formats (chosen at random per tile).
   - Tile 3: 3,000 random operand pairs, each run through SILU and EW_MUL at one of the 4 shifts (chosen at random per pair).
2. **Against the RTL itself** (`rtl_check/run_rtl_check.py`):
   - The transaction-level `Tile1`, `Tile2` and `Tile3` classes emit per-cycle stimulus traces with expected outputs. These are replayed in Icarus Verilog on the vendored RTL, applying inputs and sampling outputs on the falling edge.
   - A pass means every output byte matches *and* the replay took exactly the number of cycles the model charges. The cycle costs used in Ablations 2–4 are therefore achievable on the real design, not estimates.
   - The 9 traces cover every schedule used in the ablations: raw non-destructive readback, `RERUN_ACT_BUF`, the opposite-bank weight write, the barrel shifter, OZAKI_ACC, fused ReLU+maxpool with argmax, and every SFU op except AVGPOOL, which no ablation uses. All 9 traces pass (`results/rtl_check.csv`).
   - A negative control runs with them: the same Tile 2 trace with one expected output byte flipped. It must fail, and it does, which shows the harness detects a wrong output. `results/rtl_check.csv` records it with `expect=FAIL`.
   - The traces use small GEMMs (8×16 by 1–3 columns). Ablations 2–4 apply the same per-transaction cycle costs to larger GEMMs.
3. **Fast paths against the transaction model** (inside `run_ablations.py`):
   - The vectorized NumPy paths used for large runs are cross-checked against the transaction-level simulators on 12 full-size 64×64 Ozaki GEMMs.
   - The CNN's GEMMs, run through Tile 2 as integer partials and rescaled by the host, equal the float path bit-exactly on 16 GEMMs.

---

## The four ablations

All numbers below are at the 18 MHz operating point unless stated otherwise. Every value is in `results/`.

### Ablation 1: quantization format and scaling (K = 32)

IF4 per-block format selection was proposed by Cook et al., [*Adaptive Block-Scaled Data Types*](https://arxiv.org/abs/2603.28765) (FP4 vs INT4 per 16-value group by MSE, NVFP4 scale). Tile 1 implements a variant: per 32-value MX block, by L1 error, under an E8M0 exponent.

The host stages activations to INT8: per tensor for the CNN, per token for the LLM, and per output row for weights. Tile 1 then produces 4-bit codes bit-exactly.

The two workloads are:
- An 8×8 digits CNN trained here in NumPy: conv3×3 (1→8), ReLU, maxpool, conv3×3 (8→16), ReLU, maxpool, FC (64→10). The test set is 539 images, so one image is 0.19 percentage points.
- **stories260K** with the real trained weights (dim 64, hidden 172, 5 layers, 8 heads / 4 KV heads). It is evaluated on 6 × 128 tokens sampled from the FP32 model itself.

Mean ± sample SD over seeds 42–46. The seed sets the CNN train/test split, initialization and batch order, and the sampled LLM text; the quantizers and the stories260K weights are fixed. Seed-42 values for every metric, including LLM QSNR, are in `results/ablation1_summary.csv`.

| Mode | CNN top-1 (%) | CNN QSNR (dB) | LLM logit cos | LLM PPL |
| :--- | ---: | ---: | ---: | ---: |
| FP32 reference | 97.8 ± 0.4 | – | 1.000 ± 0.000 | 3.58 ± 0.45 |
| MXFP4, OCP (`cfg_midmax=0`) | 90.0 ± 3.3 | 9.4 ± 0.7 | 0.982 ± 0.001 | 6.62 ± 0.60 |
| MXFP4 + Midmax | 95.1 ± 1.0 | 16.1 ± 0.9 | 0.984 ± 0.001 | 6.05 ± 0.52 |
| INT4 | 95.3 ± 1.0 | 15.3 ± 0.9 | 0.985 ± 0.001 | 5.83 ± 0.63 |
| IF4 + Midmax (Tile 1 `best_fmt`) | 95.4 ± 0.9 | 16.4 ± 1.0 | 0.982 ± 0.002 | 5.76 ± 0.62 |
| IF4, no Midmax | 95.7 ± 0.8 | 14.8 ± 0.9 | 0.985 ± 0.001 | 5.72 ± 0.51 |
| *INT8 staging only (ceiling)* | 97.7 ± 0.4 | 42.4 ± 0.6 | 1.000 ± 0.000 | 3.58 ± 0.44 |

QSNR is the mean layer-output QSNR against the FP32 network, with quantization error propagated through the network.

Paired differences within each seed (`results/ablation1_seed_pairs.csv`) show which comparisons are consistent:
- Every alternative beats OCP MXFP4 in all five seeds, on CNN top-1 (+5.1 to +5.6 points on average) and on LLM perplexity (−0.58 to −0.90).
- On the CNN, MXFP4+Midmax, INT4, IF4 and IF4+Midmax are tied: no paired difference among them has the same sign in all five seeds.
- On the LLM, IF4 beats MXFP4+Midmax in all five seeds (−0.33 ± 0.21 PPL). Adding Midmax to IF4 changes perplexity by −0.03 ± 0.15.
- Logit cosine cannot rank the modes: within a seed, all five 4-bit modes lie within 0.003–0.005 of each other.
- QSNR and accuracy rank the modes differently. IF4 without Midmax has the lowest CNN QSNR of the four repaired modes in every seed (14.8 dB mean) yet ties them on top-1, so treat QSNR as a rough proxy. One possible factor: Tile 1 selects by L1 error, while QSNR measures squared error.

At seed 42, IF4+Midmax picks INT4 for 14.3% of CNN activation blocks and 10.5% of CNN weight blocks, against 3.1% / 6.5% for the LLM. Exact error ties make up 44.5% of CNN activation blocks and go to E2M1. In 16.1% (CNN) and 9.3% (LLM) of activation/weight block pairs the two formats disagree; without Midmax this rises to about 46–49%.

### Ablation 2: exact INT8×INT8 via Ozaki 4-bit limbs

The INT8×INT8 product is split into 4-bit limbs, x = 16·x<sub>hi</sub> + x<sub>lo</sub>:
- Tile 1 slices each operand into a signed high limb and an unsigned low limb.
- Tile 2 runs the HH, HL, LH and LL partial products. HL and LH share one accumulator, which is safe because |HL+LH| ≤ 15,360 for K = 64.
- Tile 3 recombines them with ×256, ×16 and ×1 in the 24-bit OZAKI_ACC.

The test set is 1000 64×64×64 GEMMs: 12 corner cases (all −128, all +127, mixed extremes, checkerboards, alternating-sign rows and columns, limb-boundary values, a zero matrix, a scaled identity, all −1) and 988 random cases (uniform, heavy-tailed, sparse, extremes). Every GEMM was run in all 4 partial-sum orderings and compared with `numpy` integer matmul.

All 1000 GEMMs match in every ordering: max |error| = 0, with 0 OZAKI_ACC saturation events.

| Schedule (Tile 2) | PE | Tile 2 cycles | vs INT4, same PE | Partials per output |
| :--- | :---: | ---: | ---: | ---: |
| INT4 single pass (4-bit, not exact) | 1-slot | 478,208 | 1.00× | 1 |
| Ozaki naive 4-pass | 1-slot | 1,912,832 | 4.00× | 4 |
| Ozaki HL+LH merged | 1-slot | 1,893,376 | 3.96× | 3 |
| Ozaki dual-bank 2-chunk slab | 2-slot | 1,296,384 | 4.00× (2.71× vs 1-slot INT4) | 32 |
| Ozaki W<sub>hi</sub>/W<sub>lo</sub> + RERUN_ACT_BUF | 2-slot | 1,467,392 | 4.53× | 48 |

### Ablation 3: dual-bank PE payoff (1-slot vs 2-slot)

For each GEMM, the host schedule with the fewest legal Tile 2 cycles is chosen. The candidates are output-stationary (reload weights per chunk) and weight-stationary slabs (keep 1 or 2 chunk tiles resident and drain once per column).

| Workload | 1-slot cycles | 2-slot cycles | Speedup |
| :--- | ---: | ---: | ---: |
| stories260K B=1 decode (per token) | 493,268 | 493,268 | **1.00×** |
| stories260K B=8 prefill (per 8 tokens) | 3,946,144 | 2,826,272 | **1.40×** |
| CNN 3×3 im2col (per image) | 49,362 | 36,082 | **1.37×** |
| Ozaki 64×64 INT8×INT8 | 1,893,376 | 1,296,384 | **1.46×** |

Decode gets nothing from the dual bank, because no weight tile is reused at batch 1. With the 2-slot PE, compute takes 13–20% of Tile 2's own cycles; the rest is loads and drains. (This is a share of Tile 2 cycles, not of end-to-end time; see the system breakdown below.)

B=8 prefill and im2col issue one vector per `LOAD_ACT_RUN` and read back every column, so their speedup comes only from reusing the resident weights across the 8 columns of a slab. The 1.46× Ozaki figure is the 2-chunk slab, the best Tile 2 schedule found. Forcing the W<sub>hi</sub>/W<sub>lo</sub> + `RERUN_ACT_BUF` schedule gives only 1.29×: with one accumulator set, it drains three times per chunk and column (HH, HL+LH, LL), against two for the slab.

### Ablation 4: disaggregated system overhead

Time is split into active silicon compute, `uio[7:0]` transfers, tt-mux project switches, and RP2040 glue plus flash.
- tt-mux is a 1 ms switch by default and 20 µs as the sensitivity case.
- stories260K needs 47 switches per forward pass; the CNN needs 9.

| Workload @ 18 MHz | tt-mux 1 ms | tt-mux 20 µs | Split at 1 ms (silicon / bus / mux / RP2040) |
| :--- | ---: | ---: | :--- |
| 8×8 CNN | 12.2 ms/img | 3.4 ms/img | 2.9% / 20.1% / 73.8% / 3.2% |
| stories260K B=1 decode | 85.9 ms/tok (11.6 tok/s) | 39.9 ms/tok (25.1 tok/s) | 5.4% / 29.3% / 54.7% / 10.6% |
| stories260K B=8 prefill | 31.0 ms/tok (32.3 tok/s) | 25.2 ms/tok (39.6 tok/s) | 15.0% / 56.2% / 19.0% / 9.8% |
| Ozaki 64×64 GEMM (Tile 3 recombination) | 116.6 ms | 113.7 ms | 12.5% / 84.5% / 2.6% / 0.4% |
| Ozaki 64×64 GEMM (RP2040 recombination) | 82.4 ms | 80.4 ms | 17.7% / 71.9% / 2.4% / 8.0% |

At the 34.7 MHz typical corner, B=1 decode takes 71.6 ms/token and the CNN 10.8 ms/image (1 ms mux). The silicon and bus terms scale with the clock; the mux and host terms do not.

---

## RTL behaviours that shape the results

These come from reading and simulating the RTL. They are the main caveats for any claim about the architecture.

- **Multi-vector runs sum.** `LOAD_ACT_RUN` with n vectors computes **W·Σ<sub>v</sub> a<sub>v</sub>** into one set of four accumulators; it does not produce n separate outputs. Batched work (B=8, im2col patches) needs one run and one drain per column.
- **One accumulator set.** Reusing a resident weight tile for another column needs a drain (a 17-cycle, 8-byte readback), while reloading a tile costs 18 cycles. The dual bank pays off only when two resident chunks are swept across many columns. For the same reason, `RERUN_ACT_BUF` cannot avoid draining between differently weighted Ozaki passes.
- **Readback needs no commit and is non-destructive.** With `scale_en=0`, the accumulators can be read raw from IDLE, and the 8-byte rotation leaves them intact.
- **`LOAD_WEIGHTS` writes the bank opposite to `bank_sel`.**
- **IF4 can produce mismatched pairs.** Tile 1 picks a format per block, but Tile 2 has no mixed E2M1×INT4 mode, so mismatched activation/weight block pairs (see Ablation 1) cannot be issued as one native pass.
- **Tile 3 recombination sees one scalar at a time.** Each partial needs a 6-cycle write-and-start. With many partials per output, the dual-bank gain on Tile 2 is lost in Tile 3; recombining on the RP2040 is faster (Ablation 4).

## Assumptions of the system model (Ablation 4)

Tile cycle counts are RTL-validated. The host side is a **parameterized model, not a measurement**, and every value is in `HOST` in `run_ablations.py` and in `results/ablation4_assumptions.json`:

- RP2040 core at 125 MHz. The bus is driven by PIO at the tile clock: 2 cycles per byte, plus 1 turnaround cycle per read burst.
- Fixed-point host kernels: integer op 2 cycles, multiply-accumulate 3, divide 12, LUT exp 20, rsqrt 60.
- Weights are streamed from XIP flash at 20 MB/s (4-bit E2M1 plus one E8M0 byte per 32 values).
- tt-mux switch: 1 ms (MicroPython-SDK class) or 20 µs (C/PIO driver). This parameter dominates the CNN and B=1 results, so both cases are always reported.
- Tile state is retained while a tile is deselected. Glue, flash and bus are serialized, with no overlap.
- Attention, softmax, RMSNorm and RoPE run on the RP2040; for B=1, attention covers 64 cached tokens.

This data will be updated once silicon arrives.

---

## Acknowledgements

This work builds on:
- Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) and the `stories260K` checkpoint from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas), trained on TinyStories.
