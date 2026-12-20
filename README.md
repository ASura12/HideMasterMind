# HideMasterMind

Motif-based, latency-aware concealment of a "mastermind" node in a network, evaluated against SIR epidemic spreading and a Node2Vec + GCN attacker.

B.Tech CSE project (CS 793 Major Project-I), JIS College of Engineering, Kalyani. Team T4-2026-031.

**Team:** Ashish Pathak, Ashvini Bhagat, Arpan Das, Arijit Mondal
**Guide:** Prof. Amrita Namritha

## What it does

Given an undirected network, the code finds a hidden community (largest Louvain community) and picks its most suspicious node as the mastermind. It then edits at most 45 edges (15 per iteration, 3 iterations) so that the mastermind looks less suspicious, while keeping the network's behaviour close to the original.

- **Suspicion signal:** counts of triangles, open wedges and 4-cycles per node, computed with sparse matrix products (no degree, closeness or betweenness needed).
- **HMOTIF:** scores every edge of the mastermind by the motifs its removal destroys, cuts the most revealing ones, and reroutes the cut neighbours to decoy nodes.
- **HMOTIF-LAT:** the same, but rolls back any edit that raises the average shortest path length (ASPL) above `tau` times its original value (default 1.05).
- **Baselines:** `HMIC` (earlier implementation) and `RANDOM`.
- **Evaluation:** motif drop and motif rank, ASPL change, SIR epidemic (100 paired runs), and a Node2Vec + 2-layer GCN attacker (static and adaptive), written in NumPy/SciPy only.

## Repository layout

```
HideMasterMind/
├── HideMasterMind_motif.py   # motif-based version (main)
├── HideMasterMind.py         # centrality-based version
├── legacy/                   # first baseline code and Colab notebook
├── results/                  # JSON / TXT outputs of the experiments
├── requirements.txt
└── README.md
```

## Install

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
networkx
numpy
scipy
```

## Datasets

Download the edge lists from [SNAP](https://snap.stanford.edu/data/) and put them in a `datasets/` folder (not tracked by git):

| Network | Nodes | Edges (undirected) |
|---|---|---|
| p2p-Gnutella04 | 10,876 | 39,994 |
| Oregon-1 (010331) | 10,670 | 22,002 |
| Wiki-Vote | 7,115 | 100,762 |
| ego-Facebook (facebook_combined) | 4,039 | 88,234 |

Files are read as undirected graphs with comments and self-loops removed. Wiki-Vote has fewer edges than the 103,689 listed on SNAP because reciprocal directed edges collapse into one.

## Usage

Check that the motif counting is correct (runs 6 tests):

```bash
python HideMasterMind_motif.py --selftest
```

Run all strategies on one network (Windows paths work too, e.g. `datasets\Wiki-Vote.txt`):

```bash
python HideMasterMind_motif.py --graph datasets/Wiki-Vote.txt --tau 1.05 --gnn --out results/wikivote_motif.json
```

Sweep latency limits and budgets (Pareto):

```bash
python HideMasterMind_motif.py --graph datasets/Wiki-Vote.txt --pareto --taus 1.02 1.05 1.10 --budgets 5 10 15
```

Every run prints a comparison table and saves `<out>.json` (all numbers) and `<out>.txt` (copy of the terminal output).

Main options:

| Option | Default | Meaning |
|---|---|---|
| `--graph` | required | Edge-list file |
| `--budget`, `--iterations` | 15, 3 | Edits per iteration, number of iterations |
| `--tau`, `--aspl-k` | 1.05, 20 | ASPL limit factor, BFS sources for ASPL |
| `--keep-frac` | 0.3 | Share of the mastermind's neighbours that must be kept |
| `--sir-runs` | 100 | Paired SIR runs |
| `--gnn`, `--gnn-seeds`, `--gnn-q` | off, 3, 0.05 | Run the attacker, seeds, flagged fraction |
| `--workers` | 0 (auto) | Parallel processes (1 = off) |
| `--directed` | off | Read a directed graph and report the directed triad profile |
| `--seed` | 42 | Random seed |

## Results

Settings: budget 15 x 3 iterations, tau 1.05, seed 42, one attacker seed. MotifDrop is the average percentage drop in the mastermind's triangles, wedges and 4-cycles.

| Network | HMOTIF MotifDrop | HMIC | RANDOM | Motif rank (before to after, HMOTIF) | ASPL change |
|---|---|---|---|---|---|
| p2p-Gnutella04 | 97.2% | 91.7% | 75.1% | 31 to 5,409 | -0.01% |
| Oregon-1 | 37.3% | 9.9% | 2.4% | 1 to 8 | +0.84% |
| Wiki-Vote | 16.5% | 5.7% | 5.9% | 1 to 1 | +0.00% |
| ego-Facebook | 26.1% | 2.2% | 9.6% | 286 to 386 | +0.08% |

Motif counting took 0.08 to 3.16 s on these graphs, against 11.5 to 46.2 s for sampled betweenness (k = 300), which is 5 to 138 times faster.

HMOTIF-LAT gave the same numbers as HMOTIF because the ASPL limit was never reached.

## Limitations

- The hidden community and mastermind are defined by Louvain and the motif score. The datasets have no labelled covert group, so results do not describe real covert networks.
- The GNN attacker still flagged the mastermind after the edits on Oregon-1 and Wiki-Vote. On Gnutella and Facebook it did not flag the mastermind even before the edits, so its evasion numbers there are not meaningful. Evasion of learned detectors is not demonstrated.
- On Wiki-Vote the mastermind is a hub (degree 1,065) and only 30 edges can be removed, so its motif rank stays 1.
- SIR results on Gnutella are unstable because the baseline outbreak is tiny.
- One random seed and one attacker seed were used, so there are no confidence intervals.

## Citation of key ideas

Network motifs (Milo et al., Science 2002), hiding individuals and communities in social networks (Waniek et al., Nature Human Behaviour 2018), node2vec (Grover and Leskovec, KDD 2016), graph convolutional networks (Kipf and Welling, ICLR 2017), Louvain method (Blondel et al., J. Stat. Mech. 2008). Full list in the project report.
