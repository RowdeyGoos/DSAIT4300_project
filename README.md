# Broccoli 🥦

<p align="center">
  <img src="broccoli-3d.png" width="200px" alt="Broccoli Logo"/>
</p>

**Decision-Tree Policy Synthesis for Black-Box Systems via Search**

This repository contains code for the paper _In Search of Trees: Decision-Tree Policy Synthesis for Black-Box Systems via Search_ by Emir Demirović, Christian Schilling, and Anna Lukina, with **extended functionality** for advanced enumeration strategies.

---

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [New Functionality](#-new-functionality)
  - [HTL (High-to-Low) Mode](#htl-high-to-low-mode)
  - [Parallel Bidirectional Mode](#parallel-bidirectional-mode)
- [Usage](#-usage)
- [Experiments](#-experiments)
- [Analysis Tools](#-analysis-tools)
- [Contributors](#-contributors)

---

## ✨ Features

- **Multiple Enumeration Strategies**: Choose from low-to-high (LTH), high-to-low (HTL), alternating, or parallel bidirectional search
- **Threshold Reasoning**: Intelligent threshold optimization that reduces search space
- **Parallel Processing**: Utilize multiple cores with synchronized bidirectional search
- **Three Classic Control Benchmarks**: Mountain Car, Cart-Pole, and Pendulum environments from [Gymnasium](https://gymnasium.farama.org/environments/classic_control/)
- **Comprehensive Analysis Scripts**: Automated experiment analysis and CSV export

---

## 🚀 Installation

This codebase is written in **Rust 1.77.0** (or later).

1. **Install Rust** following [the official guide](https://doc.rust-lang.org/book/ch01-01-installation.html)

2. **Build the project:**
   ```bash
   cargo build --release
   ```

3. **Run your first experiment:**
   ```bash
   cargo run --release -- --env mc --depth 2 --num-iters 1000
   ```

---

## 🆕 New Functionality

This version of Broccoli extends the original implementation with two powerful enumeration modes:

### HTL (High-to-Low) Mode

**What is it?**  
HTL mode explores the threshold space in reverse order, starting from the **maximum** possible threshold values and working toward the **minimum**. This is the complement to the original LTH (Low-to-High) approach.

**When to use it?**
- When you suspect optimal thresholds lie in the upper range of feature values
- For problems where maximization benefits from testing extreme values first
- To compare against LTH results and verify solution quality

**How it works:**
```
Traditional LTH:  [-1.0] → [-0.5] → [0.0] → [0.5] → [1.0]  (min to max)
HTL Mode:         [1.0] → [0.5] → [0.0] → [-0.5] → [-1.0]  (max to min)
```

**Key Features:**
- ✅ Maintains the same threshold reasoning optimizations as LTH
- ✅ Explores the solution space from a different direction
- ✅ Can find different (but equally valid) optimal solutions
- ✅ Useful for sensitivity analysis and robustness testing

**Usage:**
```bash
# Run with HTL enumeration
cargo run --release -- --env mc --depth 2 --enum-direction high-to-low

# Shorthand
cargo run --release -- --env mc --depth 2 --enum-direction htl
```

**Example Results:**
```
Environment: MountainCar
Depth: 1
Mode: HTL
Trees Evaluated: 14
Best Score: 165.00
Thresholds: [0.3, 0.01]  (starting from high values)
```

---

### Parallel Bidirectional Mode

**What is it?**  
Parallel mode runs **both LTH and HTL simultaneously** on separate CPU cores, with intelligent communication and bounds sharing between the two search directions.

**Architecture:**

```
┌─────────────────────────────────────────────┐
│     Bidirectional Enumerator                │
│                                             │
│  ┌──────────────┐      ┌──────────────┐   │
│  │  LTH Worker  │      │  HTL Worker  │   │
│  │  (min→max)   │◄────►│  (max→min)   │   │
│  └──────────────┘      └──────────────┘   │
│         │                      │           │
│         └──── Shared Bounds ───┘           │
│         └──── Best Scores ─────┘           │
└─────────────────────────────────────────────┘
```

**How it works:**

1. **Synchronized Tree Pairs**: Both workers generate identical tree structures but with different threshold directions
2. **Parallel Evaluation**: Uses `rayon::join` to evaluate both trees simultaneously on different cores
3. **Bounds Narrowing**: When LTH finds a minimum threshold, it narrows HTL's lower bound (and vice versa)
4. **Natural Convergence**: Workers converge toward the middle of the search space and stop when bounds meet

**Bounds Narrowing Example:**

```
Feature 0 (Position: range [-1.2, 0.6])

Initial State:
  LTH range: [increment 1, increment 10]  → explores -1.2, -1.0, -0.8...
  HTL range: [increment 1, increment 10]  → explores 0.6, 0.4, 0.2...

After LTH finds min threshold at -0.6 (increment 3):
  LTH range: [increment 1, increment 10]  (unchanged)
  HTL range: [increment 3, increment 10]  (lower bound raised! ↑)
  ➜ HTL won't waste time testing increments 1-2

After HTL finds max threshold at 0.2 (increment 8):
  LTH range: [increment 1, increment 8]   (upper bound lowered! ↓)
  HTL range: [increment 3, increment 10]  (unchanged)
  ➜ LTH won't waste time testing increments 9-10

Convergence:
  When ranges overlap/meet → both workers exhausted → DONE
```

**Performance Characteristics:**

✅ **Best for:**
- Large search spaces (depth ≥ 3)
- Problems with many features/predicates
- Multi-core systems (2+ cores)
- Problems where enumeration time >> evaluation time

⚠️ **Not optimal for:**
- Small problems (overhead > benefit)
- Single-core systems
- Very fast evaluations (< 1ms per tree)

**Usage:**
```bash
# Run with parallel bidirectional search
cargo run --release -- --env mc --depth 3 --enum-direction parallel

# Shorthand
cargo run --release -- --env mc --depth 3 --enum-direction par
```

**Example Results:**
```
Environment: MountainCar
Depth: 1
Mode: Parallel Bidirectional
Tree Pairs Evaluated: 9
  LTH Trees: 9
  HTL Trees: 9
Total Trees: 18
Best Score: 165.00
Convergence: Bounds met at increment 3 (47% reduction vs sequential)
```

**Implementation Highlights:**

1. **BidirectionalEnumerator** (`src/broccoli/trees/bidirectional_enumerator.rs`)
   - Manages two `SimpleTreeEnumerator` instances
   - Returns synchronized tree pairs
   - Converts simple nodes to decision trees with proper threshold modes

2. **Bidirectional Worker** (`src/broccoli/bidirectional_worker.rs`)
   - Main evaluation loop with parallel processing
   - Threshold reasoning with cross-direction bounds updates
   - Per-pair logging for debugging and verification

3. **Bounds Narrowing System** (`src/broccoli/trees/simple_tree_from_template_enumerator.rs`)
   - `convergence_lower_bounds` and `convergence_upper_bounds`
   - Dynamic range narrowing based on findings
   - Never loosens bounds (monotonic tightening)

---

## 📖 Usage

### Basic Command Structure

```bash
cargo run --release -- [OPTIONS]
```

### Common Options

| Option | Description | Default | Example |
|--------|-------------|---------|---------|
| `--env <ENV>` | Environment: `mc`, `cp`, or `pen` | Required | `--env mc` |
| `--depth <N>` | Maximum tree depth | Required | `--depth 2` |
| `--num-iters <N>` | Maximum iterations per evaluation | Required | `--num-iters 1000` |
| `--enum-direction <DIR>` | Enumeration strategy | `low-to-high` | `--enum-direction htl` |
| `--predicate-reasoning <0\|1>` | Enable threshold reasoning | `1` | `--predicate-reasoning 1` |
| `--predicate-increment <VALS...>` | Threshold increments per feature | Auto | `--predicate-increment 0.1 0.014` |
| `--initial-state-values <VALS...>` | Starting state | Auto | `--initial-state-values -0.5 0.0` |
| `--num-nodes <N>` | Maximum tree nodes | Auto | `--num-nodes 7` |

### Enumeration Direction Options

| Value | Mode | Description |
|-------|------|-------------|
| `low-to-high`, `lth`, `low` | Low-to-High | Original mode (min→max) |
| `high-to-low`, `htl`, `high` | High-to-Low | Reverse mode (max→min) |
| `alternating`, `alt` | Alternating | Switches between LTH/HTL |
| `parallel`, `par` | Parallel Bidirectional | Both directions simultaneously |

### Example Commands

**Mountain Car - Standard LTH:**
```bash
cargo run --release -- \
  --env mc \
  --depth 2 \
  --num-iters 1000 \
  --predicate-increment 0.1 0.014 \
  --initial-state-values -0.5 0.0 \
  --predicate-reasoning 1
```

**Mountain Car - HTL Mode:**
```bash
cargo run --release -- \
  --env mc \
  --depth 2 \
  --num-iters 1000 \
  --predicate-increment 0.1 0.014 \
  --initial-state-values -0.5 0.0 \
  --enum-direction high-to-low \
  --predicate-reasoning 1
```

**Mountain Car - Parallel Bidirectional:**
```bash
cargo run --release -- \
  --env mc \
  --depth 3 \
  --num-iters 1000 \
  --predicate-increment 0.1 0.014 \
  --initial-state-values -0.5 0.0 \
  --enum-direction parallel \
  --predicate-reasoning 1
```

**Cart-Pole - HTL with Multiple Starting States:**
```bash
cargo run --release -- \
  --env cp \
  --depth 2 \
  --num-iters 100000 \
  --predicate-increment 0.1 0.1 0.05 0.1 \
  --initial-state-values -0.05 0.05 0.05 0.05 \
  --enum-direction htl
```

**Pendulum - Parallel Search:**
```bash
cargo run --release -- \
  --env pen \
  --depth 2 \
  --num-iters 100000 \
  --predicate-increment 0.1 0.1 \
  --initial-state-values 0.5 0.0 \
  --enum-direction parallel
```

---

## 🧪 Experiments

### Running Experiment Scripts

The repository includes shell scripts for batch experiments:

```bash
# HTL experiments scaling predicates
bash experiments_scale_predicates_htl.sh

# Parallel experiments scaling predicates
bash experiments_scale_predicates_parallel.sh

# Standard experiments
bash experiments_scale_predicates.sh
```

### Environment-Specific Configurations

#### Mountain Car
- **Initial States:** Position ∈ [-0.6, -0.4], Velocity = 0
- **Feature Ranges:** 
  - Position: [-0.6, 1.2], increment 0.1
  - Velocity: [-0.07, 0.07], increment 0.014
- **Example:**
  ```bash
  cargo run --release -- --env mc --depth 2 --num-iters 1000 \
    --predicate-increment 0.1 0.014 --initial-state-values -0.5 0.0
  ```

#### Cart-Pole
- **Initial States:** All four features ∈ [-0.05, 0.05]
- **Termination:** Cart outside [-2.4, 2.4] OR angle outside [-0.2, 0.2]
- **Example:**
  ```bash
  cargo run --release -- --env cp --depth 2 --num-iters 100000 \
    --predicate-increment 0.1 0.1 0.05 0.1 --initial-state-values -0.05 0.05 0.05 0.05
  ```

#### Pendulum
- **Initial States:** Angle ∈ [-1.0, 1.0], Angular Velocity ∈ [-1.0, 1.0]
- **Goal:** Both angle and velocity ∈ [-0.1, 0.1]
- **Example:**
  ```bash
  cargo run --release -- --env pen --depth 2 --num-iters 100000 \
    --predicate-increment 0.1 0.1 --initial-state-values 0.5 0.0
  ```

---

## 📊 Analysis Tools

The repository includes Python scripts for analyzing experimental results.

### 1. Standard HTL Experiments

**Analyze HTL mode results:**
```bash
python analyze_experiments.py exp_cp_htl --csv exp_cp_htl_stats.csv
python analyze_experiments.py exp_mc_htl --csv exp_mc_htl_stats.csv
python analyze_experiments.py exp_pen_htl --csv exp_pen_htl_stats.csv
```

**Metrics tracked:**
- Runtime (seconds)
- Trees with unused nodes
- Explicitly considered trees
- Environment calls
- Score

### 2. Parallel Bidirectional Experiments

**Analyze parallel mode results:**
```bash
python analyze_parallel_experiments.py exp_cp_parallel --csv exp_cp_parallel_stats.csv
python analyze_parallel_experiments.py exp_mc_parallel --csv exp_mc_parallel_stats.csv
python analyze_parallel_experiments.py exp_pen_parallel --csv exp_pen_parallel_stats.csv
```

**Metrics tracked:**
- Runtime (seconds)
- Tree pairs evaluated
- LTH trees (Low-to-High)
- HTL trees (High-to-Low)
- Total trees evaluated
- Explicitly considered trees
- Environment calls
- Score

### Output Format

Both scripts provide:
- **Console:** Formatted statistics grouped by predicate granularity and depth
- **CSV:** Detailed statistics (mean, median, std dev, min, max) for further analysis

**Requirements:** Python 3.6+ (no external dependencies)

For detailed documentation, see [`documentation/ANALYZE_SCRIPTS_README.md`](documentation/ANALYZE_SCRIPTS_README.md)

---

## 👥 Contributors

<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="33.33%">
        <a href="https://github.com/emirde">
          <img src="https://avatars.githubusercontent.com/u/18117380?v=4?s=100" width="100px;" alt="Emir Demirović"/>
          <br />
          <b>Emir Demirović</b>
        </a>
      </td>
      <td align="center" valign="top" width="33.33%">
        <a href="https://github.com/schillic">
          <img src="https://avatars.githubusercontent.com/u/9656686?v=4?s=100" width="100px;" alt="Christian Schilling"/>
          <br />
          <b>Christian Schilling</b>
        </a>
      </td>
      <td align="center" valign="top" width="33.33%">
        <a href="https://github.com/AnnaLukina">
          <img src="https://avatars.githubusercontent.com/u/17516017?v=4?s=100" width="100px;" alt="Anna Lukina"/>
          <br />
          <b>Anna Lukina</b>
        </a>
      </td>
    </tr>
  </tbody>
</table>

---

## 📄 License

See [`LICENSE`](LICENSE) file for details.

---

## 🔬 Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{demirovic2024broccoli,
  title={In Search of Trees: Decision-Tree Policy Synthesis for Black-Box Systems via Search},
  author={Demirović, Emir and Schilling, Christian and Lukina, Anna},
  booktitle={Proceedings of NeurIPS},
  year={2024}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

---

## 📞 Contact

For questions or support, please open an issue on GitHub.

---

**Made with 🥦 by the SUMI Lab**
