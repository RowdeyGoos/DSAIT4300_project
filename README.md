# Broccoli: Two-Sided Pruning and Parallel Exploration

<p align="center">
  <img src="broccoli-3d.png" width="200px" alt="Broccoli logo"/>
</p>

This repository is a derivative project based on the original Broccoli implementation for
_In Search of Trees: Decision-Tree Policy Synthesis for Black-Box Systems via Search_ by
Emir Demirovic, Christian Schilling, and Anna Lukina.

The extension explored here adds high-to-low threshold enumeration and bidirectional
parallel exploration for decision-tree policy synthesis in deterministic black-box control
environments. The work was developed for the seminar _Formal Methods for Learned Systems_
and is described in the accompanying project report.

## Project Report

The report is available at
[`Formal_Methods_for_Learned_Systems_report.pdf`](Formal_Methods_for_Learned_Systems_report.pdf).
It gives the motivation, method, and experimental discussion for the two-sided pruning and
parallel exploration extension.

## What Changed From The Original Broccoli Code

- Added `high-to-low` enumeration, which explores discretized predicate thresholds from
  the upper end of each feature range.
- Added `alternating` enumeration, which switches between low-to-high and high-to-low
  search directions.
- Added `parallel` bidirectional enumeration, which evaluates low-to-high and high-to-low
  candidates together and shares pruning information.
- Added analysis support for parallel experiment outputs in
  [`analyze_parallel_experiments.py`](analyze_parallel_experiments.py).
- Added experiment scripts for high-to-low and parallel predicate-scaling experiments.

The original low-to-high enumeration remains the default behavior.

## New Functionality

This version of Broccoli extends the original implementation with two main enumeration modes:
high-to-low threshold enumeration and parallel bidirectional search. It also includes an
`alternating` mode for switching between the two threshold directions during sequential
enumeration.

### HTL (High-To-Low) Mode

**What is it?**

HTL mode explores the threshold space in reverse order, starting from the maximum possible
threshold values and working toward the minimum. This is the complement to the original LTH
(low-to-high) approach.

**When to use it?**

- When you suspect good thresholds lie in the upper range of feature values
- For problems where it is useful to test the opposite end of the threshold space first
- To compare against LTH results and check whether enumeration direction affects search effort

**How it works:**

```text
Traditional LTH:  [-1.0] -> [-0.5] -> [0.0] -> [0.5] -> [1.0]  (min to max)
HTL Mode:         [1.0] -> [0.5] -> [0.0] -> [-0.5] -> [-1.0]  (max to min)
```

**Key features:**

- Maintains the same threshold-reasoning optimizations as LTH
- Explores the solution space from the opposite direction
- Can find different but equally valid optimal solutions
- Useful for sensitivity analysis and robustness checks

**Usage:**

```bash
# Run with HTL enumeration
cargo run --release -- --env mc --depth 2 --num-nodes 7 --num-iters 1000 --enum-direction high-to-low

# Shorthand
cargo run --release -- --env mc --depth 2 --num-nodes 7 --num-iters 1000 --enum-direction htl
```

**Example output shape:**

```text
Environment: MountainCar
Depth: 1
Mode: HTL
Trees Evaluated: 14
Best Score: 165.00
Thresholds: [0.3, 0.01]
```

### Alternating Mode

**What is it?**

Alternating mode keeps the search sequential but switches between low-to-high and high-to-low
directions across successive candidates. It is a smaller extension than the parallel worker,
but it makes it possible to compare both directions inside a single run.

**Usage:**

```bash
cargo run --release -- --env mc --depth 2 --num-nodes 7 --num-iters 1000 --enum-direction alternating

# Shorthand
cargo run --release -- --env mc --depth 2 --num-nodes 7 --num-iters 1000 --enum-direction alt
```

### Parallel Bidirectional Mode

**What is it?**

Parallel mode runs both LTH and HTL search simultaneously, with communication and bounds
sharing between the two search directions.

**Architecture:**

```text
Bidirectional Enumerator

  LTH worker (min -> max)  <->  HTL worker (max -> min)
             \                    /
              \                  /
               shared bounds and best scores
```

**How it works:**

1. **Synchronized tree pairs:** Both workers generate matching tree structures but enumerate
   thresholds in different directions.
2. **Parallel evaluation:** The implementation uses `rayon::join` to evaluate both trees
   in parallel.
3. **Bounds narrowing:** When one direction finds useful threshold information, it can
   tighten the range explored by the other direction.
4. **Natural convergence:** The two directions move toward each other and stop once their
   remaining ranges are exhausted.

**Bounds narrowing example:**

```text
Feature 0 (Position: range [-1.2, 0.6])

Initial state:
  LTH range: [increment 1, increment 10]  -> explores -1.2, -1.0, -0.8...
  HTL range: [increment 1, increment 10]  -> explores 0.6, 0.4, 0.2...

After LTH finds a useful lower threshold at -0.6 (increment 3):
  LTH range: [increment 1, increment 10]
  HTL range: [increment 3, increment 10]
  HTL no longer needs to test increments 1-2.

After HTL finds a useful upper threshold at 0.2 (increment 8):
  LTH range: [increment 1, increment 8]
  HTL range: [increment 3, increment 10]
  LTH no longer needs to test increments 9-10.
```

**Performance characteristics:**

Best for:

- Larger search spaces, especially depth 3 and above
- Problems with many predicates or fine threshold granularities
- Multi-core systems
- Cases where enumeration and evaluation dominate overhead

Less useful for:

- Very small search spaces
- Single-core systems
- Very fast evaluations where synchronization overhead dominates

**Usage:**

```bash
# Run with parallel bidirectional search
cargo run --release -- --env mc --depth 3 --num-nodes 7 --num-iters 10000 --enum-direction parallel

# Shorthand
cargo run --release -- --env mc --depth 3 --num-nodes 7 --num-iters 10000 --enum-direction par
```

**Example output shape:**

```text
Environment: MountainCar
Depth: 1
Mode: Parallel Bidirectional
Tree Pairs Evaluated: 9
  LTH Trees: 9
  HTL Trees: 9
Total Trees: 18
Best Score: 165.00
```

**Implementation highlights:**

1. **BidirectionalEnumerator** (`src/broccoli/trees/bidirectional_enumerator.rs`)
   - Manages the LTH and HTL enumerators
   - Returns synchronized tree pairs
   - Converts simple nodes to decision trees with the correct threshold direction

2. **Bidirectional worker** (`src/broccoli/bidirectional_worker.rs`)
   - Runs the main parallel evaluation loop
   - Applies threshold reasoning with cross-direction bound updates
   - Tracks per-direction evaluation counts

3. **Bounds narrowing system** (`src/broccoli/trees/simple_tree_from_template_enumerator.rs`)
   - Maintains convergence lower and upper bounds
   - Dynamically narrows the range based on findings
   - Tightens bounds monotonically during the search

## Repository Layout

- [`src/`](src/) contains the Rust implementation.
- [`src/broccoli/enumeration_direction.rs`](src/broccoli/enumeration_direction.rs) defines
  the available enumeration modes.
- [`src/broccoli/trees/`](src/broccoli/trees/) contains the decision-tree and enumerator
  implementations.
- [`src/broccoli/bidirectional_worker.rs`](src/broccoli/bidirectional_worker.rs) contains
  the parallel bidirectional evaluation loop.
- [`analyze_experiments.py`](analyze_experiments.py) analyzes standard experiment outputs.
- [`analyze_parallel_experiments.py`](analyze_parallel_experiments.py) analyzes parallel
  experiment outputs.
- `experiments_scale_*.sh` scripts generate batches of experiment runs.

Generated experiment outputs, plots, executables, and Rust build artifacts are intentionally
ignored by Git and may remain in a local working directory.

## Installation

This project is written in Rust and was developed from a Rust 1.77.0 codebase.

Install Rust using the official guide:

```bash
https://doc.rust-lang.org/book/ch01-01-installation.html
```

Build the project:

```bash
cargo build --release
```

The batch experiment scripts call `./broccoli.exe`, so on Windows or WSL you may want to
copy or build the release binary under that name before running those scripts.

## Usage

Basic command shape:

```bash
cargo run --release -- \
  --env <mc|cp|pen> \
  --depth <N> \
  --num-nodes <N> \
  --num-iters <N> \
  --predicate-increment <VALUES...> \
  --initial-state-values <VALUES...> \
  --enum-direction <MODE>
```

Common options:

| Option | Description |
| --- | --- |
| `--env` | Environment: `mc`, `cp`, or `pen` |
| `--depth` | Maximum decision-tree depth |
| `--num-nodes` | Maximum number of tree nodes |
| `--num-iters` | Maximum simulation iterations per evaluation |
| `--predicate-increment` | Threshold increments per state feature |
| `--initial-state-values` | Explicit initial state values |
| `--predicate-reasoning` | Enable or disable pruning with `1`/`0` or `true`/`false` |
| `--NeurIPS` | Pair `[seed] [num_initial_states]` for the original experiment setup |
| `--enum-direction` | Enumeration strategy, defaulting to `low-to-high` |

Enumeration modes:

| Mode | Aliases | Description |
| --- | --- | --- |
| `low-to-high` | `lth`, `low` | Original ascending threshold enumeration |
| `high-to-low` | `htl`, `high` | Descending threshold enumeration |
| `alternating` | `alt` | Alternates between ascending and descending enumeration |
| `parallel` | `par` | Runs bidirectional low-to-high/high-to-low exploration |

Mountain Car example with the original low-to-high mode:

```bash
cargo run --release -- \
  --env mc \
  --depth 2 \
  --num-nodes 7 \
  --num-iters 1000 \
  --predicate-increment 0.1 0.014 \
  --initial-state-values -0.5 0.0 \
  --predicate-reasoning 1 \
  --enum-direction low-to-high
```

The same setup with high-to-low enumeration:

```bash
cargo run --release -- \
  --env mc \
  --depth 2 \
  --num-nodes 7 \
  --num-iters 1000 \
  --predicate-increment 0.1 0.014 \
  --initial-state-values -0.5 0.0 \
  --predicate-reasoning 1 \
  --enum-direction high-to-low
```

Parallel bidirectional search:

```bash
cargo run --release -- \
  --env mc \
  --depth 3 \
  --num-nodes 7 \
  --num-iters 10000 \
  --predicate-increment 0.18 0.014 \
  --initial-state-values -0.5 0.0 \
  --predicate-reasoning 1 \
  --enum-direction parallel
```

## Experiments

The repository includes scripts for the original and extended experiment batches:

```bash
bash experiments_scale_predicates.sh
bash experiments_scale_num_nodes.sh
bash experiments_scale_predicates_htl.sh
bash experiments_scale_predicates_parallel.sh
```

These scripts write generated result files to the working directory. Result directories and
statistics CSV files are ignored so they do not become part of the source repository.

## Analysis Tools

Analyze standard experiment output:

```bash
python analyze_experiments.py exp_mc_htl --csv exp_mc_htl_stats.csv
```

Analyze parallel experiment output:

```bash
python analyze_parallel_experiments.py exp_mc_parallel --csv exp_mc_parallel_stats.csv
```

Both scripts use only the Python standard library and print grouped summary statistics to
the console. With `--csv`, they also write a CSV file containing aggregate metrics.

## Attribution

This extension was developed by Rowdey Goos and Maciej Lodzinski for the seminar
_Formal Methods for Learned Systems_, supervised by Anna Lukina.

The original Broccoli repository and method are by Emir Demirovic, Christian Schilling,
and Anna Lukina. This repository keeps the original MIT license and should be understood
as an extension of their work, not a replacement for it.

## Citation

If you use the original Broccoli implementation or method, please cite:

```bibtex
@inproceedings{demirovic2024broccoli,
  title={In Search of Trees: Decision-Tree Policy Synthesis for Black-Box Systems via Search},
  author={Demirovic, Emir and Schilling, Christian and Lukina, Anna},
  booktitle={Proceedings of NeurIPS},
  year={2024}
}
```

For license details, see [`LICENSE`](LICENSE).
