"""
HideMasterMind (MOTIF version) - mastermind ko DC/CC/BC se nahi, MOTIF patterns se dhoondna aur chhupana.

Motifs (3-4 node chhote patterns) jo hum ginte hain:
  triangle   : 3 log aapas mein sab dost            (tight cell)
  open wedge : A-v-B jahan A aur B dost nahi hain   (v "bridge / structural hole" hai)
  4-cycle    : 4 log ka chakkar A-B-C-D-A           (redundant covert cell)
Motif score = teeno counts ke percentile ka average. Rank = score ke hisaab se position (1 = sabse suspicious).

Chalane ka tareeka (Windows PowerShell):
  python HideMasterMind_motif.py --graph datasets\\Wiki-Vote.txt --tau 1.05 --gnn --out results\\wikivote_motif.json
  python HideMasterMind_motif.py --graph datasets\\Wiki-Vote.txt --pareto --taus 1.02 1.05 1.10 --budgets 5 10 15

Strategies: HMOTIF-LAT (motif + latency limit), HMOTIF, HMIC (baseline), RANDOM (baseline).

Result files (--out results\\x.json): x.json (poora data) + x.txt (terminal ka copy, apne aap) [+ x_pareto.csv].
Test: python HideMasterMind_motif.py --selftest     (motif counts ko networkx / brute force se check karta hai)

Optimizations (v2):
  1. --aspl-k default 20 (pehle 40)            -> latency check ~2x sasta
  2. Node2Vec walks numpy mein vectorized      -> pure-Python loop hata
  3. --workers: strategies parallel chalti hain (multiprocessing)
  4. Attacker validity check: edits se PEHLE ka rank bhi dikhta hai + warning (--gnn-q default 0.05; 0.01 par
     attacker original mastermind ko bhi nahi pakad paata, to evasion khokhla ho jaata)
  5. Motif counts incremental                  -> edits ke baad sirf affected nodes dobara gine jaate hain
  6. --directed: dataset directed padho; mastermind ka directed triad profile (030T feed-forward, 030C cycle, ...)
"""
import argparse, csv, json, math, os, random, statistics as st, sys, time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.linalg import orthogonal_procrustes
from scipy.stats import rankdata

# ===================== Part 1: core helpers =====================
# Dataset file padhta hai, comments, header aur self-loops hata deta hai, aur undirected graph banata
# hai.
def load_graph(path):
    """Edge list; whitespace or comma separated; '#' / '%' comment lines."""
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.replace(",", " ").split()
            try:
                u, v = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                continue                      # header row
            if u != v:
                G.add_edge(u, v)
    return G
# ===================== Part 1 & 2: core helpers aur baseline strategies =====================
# Pure graph ko groups (communities) mein todta hai. Sabse bada group "hidden community" maan lete
# hain, yaani wahi covert group.
def detect_hidden_community(G, seed):
    comms = [set(c) for c in nx.community.louvain_communities(G, seed=seed)]
    return max(comms, key=len)
# Hidden group ke woh log jinke kuch dost group ke bahar bhi hain. Yeh bahar ki duniya se "bridge"
# hote hain.
def intermediates(G, hidden, m):
    return {n for n in hidden if n != m and any(v not in hidden for v in G[n])}
# Budget ko 2 hisson mein baantta hai. Budget 15 ho to 10 edges remove aur 5 add. Sab strategies ko
# same budget milta hai.
def split_budget(budget):
    r = max(1, (budget * 2) // 3)      # removals
    return r, budget - r               # additions


# Motif counts nikalta hai. rows=None to sabhi nodes, warna sirf di hui rows (incremental update ke liye).
# P = A @ A mein P[v,u] = v aur u ke common neighbours.
#   triangles(v) = (sum_u A[v,u] * P[v,u]) / 2
#   4-cycles(v)  = sum_(u != v) C(P[v,u], 2)      (u = cycle mein v ke saamne wala node)
#   open wedges(v) = C(deg,2) - triangles(v)
# Memory bachane ke liye rows ko chunks mein process karte hain. Cost lagbhag O(m^1.5).
def motif_counts(G, nodes, chunk=200, rows=None):
    n = len(nodes)
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.float64))
    deg = np.asarray(A.sum(1)).ravel()
    ridx = np.arange(n) if rows is None else np.asarray(rows, dtype=np.int64)
    tri = np.zeros(n); c4 = np.zeros(n)
    for s in range(0, len(ridx), chunk):
        sel = ridx[s:s + chunk]
        Ac = A[sel]
        P = (Ac @ A).tocsr()
        tri[sel] = np.asarray(P.multiply(Ac).sum(1)).ravel() / 2
        Pd = P.copy(); Pd.data = Pd.data * (Pd.data - 1) / 2
        c4[sel] = np.asarray(Pd.sum(1)).ravel() - deg[sel] * (deg[sel] - 1) / 2
    return _finish_counts(tri, c4, deg)


# tri, 4-cycle aur degree se open wedges aur clustering coefficient banata hai.
def _finish_counts(tri, c4, deg):
    wedge_all = deg * (deg - 1) / 2
    clus = np.divide(tri, wedge_all, out=np.zeros(len(deg)), where=wedge_all > 0)
    return {"tri": tri, "wo": wedge_all - tri, "c4": c4, "deg": deg, "clus": clus}


# INCREMENTAL: edits ke baad poora graph dobara nahi ginte. Jis edge (a,b) ko badla, uske asar mein sirf
# a, b aur unke neighbours (purane + naye graph dono ke) aate hain (triangle aur 4-cycle dono ke liye).
# Sirf unhi rows ko dobara gino, baaki base counts se copy karo. Agar affected nodes bahut zyada hon to poora recompute.
def motif_counts_update(base, G0, G1, nodes, max_frac=0.3):
    idx = {n: i for i, n in enumerate(nodes)}
    changed = {frozenset(e) for e in G0.edges()} ^ {frozenset(e) for e in G1.edges()}
    ends = set().union(*changed) if changed else set()
    aff = set()
    for v in ends:
        aff.add(idx[v]); aff.update(idx[u] for u in G0[v]); aff.update(idx[u] for u in G1[v])
    if len(aff) > max_frac * len(nodes):
        return motif_counts(G1, nodes)
    a = np.array(sorted(aff), dtype=np.int64)
    new = motif_counts(G1, nodes, rows=a)
    tri = base["tri"].copy(); c4 = base["c4"].copy()
    tri[a] = new["tri"][a]; c4[a] = new["c4"][a]
    deg = np.array([G1.degree(n) for n in nodes], dtype=float)
    return _finish_counts(tri, c4, deg)


# Motif score: har motif count ka percentile, teeno ka average (0 se 1). Bada = zyada suspicious.
def motif_score(cnt):
    n = len(cnt["tri"])
    return (rankdata(cnt["tri"]) + rankdata(cnt["wo"]) + rankdata(cnt["c4"])) / (3.0 * n)


# Mastermind ki "report card" motif mein (counts se): counts, clustering, score aur rank (1 = sabse suspicious).
def motif_metrics_from(cnt, mi):
    sc = motif_score(cnt)
    return {"tri": cnt["tri"][mi], "wo": cnt["wo"][mi], "c4": cnt["c4"][mi], "clus": cnt["clus"][mi],
            "deg": cnt["deg"][mi], "score": sc[mi], "rank": 1 + int((sc > sc[mi]).sum())}


def motif_metrics(G, nodes, mi):
    return motif_metrics_from(motif_counts(G, nodes), mi)


# Hidden group mein jiska motif score sabse zyada ho (barabar ho to jiski degree zyada), wahi mastermind.
def pick_mastermind_motif(G, hidden, nodes):
    cnt = motif_counts(G, nodes); sc = motif_score(cnt)
    idx = {n: i for i, n in enumerate(nodes)}
    return max(sorted(hidden), key=lambda n: (sc[idx[n]], cnt["deg"][idx[n]]))


# Labels ke liye: motif score ke top 5% nodes "suspicious" (1), baaki 0. GNN attacker isi se seekhta hai.
# (Features mein motif counts nahi daale, warna attacker label seedha copy kar leta.)
def centrality_labels(G, nodes, q, k, seed):
    sc = motif_score(motif_counts(G, nodes))
    npos = max(5, int(math.ceil(q * len(nodes))))
    top = set(np.argsort(-sc)[:npos].tolist())
    return np.array([1.0 if i in top else 0.0 for i in range(len(nodes))]), npos


# ===================== Part 3: MOTIF-based strategy (HMOTIF) =====================
# Mastermind ki har edge (m,v) ko motif ke hisaab se score karta hai. Agar yeh edge hataye to:
#   triangles kam hote hain  = common neighbours c(m,v)
#   open wedges kam hote hain = (d-1) - c
#   4-cycles kam hote hain    = sum_(y in N(v), y != m) (k[y]-1), jahan k[y] = y ke kitne dost m ke dost hain
# Teeno ko mastermind ke total se normalise karke average = edge score. Cost O(sum of neighbour degrees).
def mastermind_edge_stats(G, m):
    Nm = list(G[m]); d = len(Nm)
    k = Counter()
    for x in Nm:
        k.update(list(G[x]))
    stats = {}
    for v in Nm:
        c = k[v]
        stats[v] = (c, d - 1 - c, sum(k[y] - 1 for y in G[v] if y != m))
    t = sum(s[0] for s in stats.values()) / 2
    q = sum(s[2] for s in stats.values()) / 2
    wo = d * (d - 1) / 2 - t
    return stats, max(t, 1), max(wo, 1), max(q, 1)


def _edge_scores(G, m, hidden):
    stats, t, wo, q = mastermind_edge_stats(G, m)
    return {v: (c / t + w / wo + qe / q) / 3 for v, (c, w, qe) in stats.items()}


# Kate hue neighbours (v) ko decoy (d) se jodta hai. Decoy = hidden group ka woh node jiske triangles sabse zyada.
# Jis jodi (v,d) ke common neighbours zyada hon use pehle jodte hain, taaki decoy ke triangles badhein.
def _reroute(G, m, hidden, cut, a, check=None):
    tri: dict = dict(nx.triangles(G, sorted(hidden - {m})))  # type: ignore  (list dene par yeh dict hi hota hai)
    decoys = sorted(tri, key=lambda n: (tri[n], int(G.degree(n))), reverse=True)[:max(a, 1)]  # type: ignore
    pairs = [(len(set(G[v]) & set(G[d])), v, d) for v in cut for d in decoys if v != d and not G.has_edge(v, d)]
    pairs.sort(reverse=True)
    added = 0
    for _, v, d in pairs:
        if added >= a:
            break
        G.add_edge(v, d)
        if check is None or check(G):
            added += 1
        else:
            G.remove_edge(v, d)
    return added


# HMOTIF: sabse zyada motif-revealing r edges kaato, phir decoy se jodo.
def _hmotif(G, m, hidden, r, a, k, seed, rng):
    sc = _edge_scores(G, m, hidden)
    cut = sorted(sc, key=lambda x: sc[x], reverse=True)[:r]
    G.remove_edges_from([(m, v) for v in cut])
    return len(cut), _reroute(G, m, hidden, cut, a)


# HMOTIF-LAT: wahi, lekin har edit ke baad latency (ASPL) check; limit toote to edit wapas (rollback).
def _hmotif_lat(G, m, hidden, r, a, k, seed, rng, meter, tau):
    sc = _edge_scores(G, m, hidden)
    cut = []
    for v in sorted(sc, key=lambda x: sc[x], reverse=True):
        if len(cut) >= r:
            break
        G.remove_edge(m, v)
        if meter.ok(G, tau):
            cut.append(v)
        else:
            G.add_edge(m, v)
    if not cut:
        return 0, 0
    return len(cut), _reroute(G, m, hidden, cut, a, check=lambda g: meter.ok(g, tau))


# ===================== Part 4: baselines =====================
# HMIC (purana method): mastermind ke kuch intermediate neighbours se edges hata deta hai. Phir ek
# prominent intermediate se kam-central hidden nodes tak nayi edges jodta hai.
def _hmic(G, m, hidden, r, a, k, seed, rng):
    inter = intermediates(G, hidden, m)
    nbrs = [v for v in G[m] if v in inter]
    rng.shuffle(nbrs)
    cut = nbrs[:r]
    G.remove_edges_from([(m, v) for v in cut])
    if not inter:
        return len(cut), 0
    sub = G.subgraph(inter)
    prominent = max(sorted(inter), key=lambda n: sub.degree(n))
    dcs = nx.degree_centrality(G.subgraph(hidden))
    low = sorted((n for n in sorted(hidden) if n not in (m, prominent)), key=lambda n: dcs[n])
    added = 0
    for n in low:
        if added >= a:
            break
        if not G.has_edge(prominent, n):
            G.add_edge(prominent, n); added += 1
    return len(cut), added
# RANDOM baseline: bina soche random edges hatata aur jodta hai. Hamara method isse behtar hona
# chahiye.
def _random(G, m, hidden, r, a, k, seed, rng):
    cut = rng.sample(list(G[m]), min(r, G.degree(m)))
    G.remove_edges_from([(m, v) for v in cut])
    pool = [n for n in sorted(hidden) if n != m]
    added = 0
    while added < a:
        u, v = rng.sample(pool, 2)
        if not G.has_edge(u, v):
            G.add_edge(u, v); added += 1
    return len(cut), added

STRATEGIES = {"HMOTIF": _hmotif, "HMIC": _hmic, "RANDOM": _random}

# ===================== Part 5: latency meter, SIR, GNN (centrality version se same) =====================
# ------------------------------------------------------------------ ASPL (latency) meter
# Latency meter: network kitna slow hua (average shortest path length, ASPL) yeh naapta hai.
class AsplMeter:
    """Sampled ASPL from fixed BFS sources (same sources before/after -> comparable)."""
    # Kuch fixed sample nodes chunta hai aur original average path length (ASPL0) save karta hai.
    def __init__(self, G0, k, seed):
        comp = max(nx.connected_components(G0), key=len)
        rng = random.Random(seed)
        self.src = rng.sample(sorted(comp), min(k, len(comp)))
        self.denom = len(self.src) * (len(comp) - 1)
        self.base_aspl, self.base_reach = self.measure(G0)

    # Un hi sample nodes se BFS chalata hai aur ASPL bataata hai. Same sample use hota hai, isliye
    # comparison sahi hai.
    def measure(self, G):
        tot = cnt = 0
        for s in self.src:
            d = nx.single_source_shortest_path_length(G, s)
            tot += sum(d.values()); cnt += len(d) - 1
        return tot / max(cnt, 1), cnt / max(self.denom, 1)

    # Check karta hai ki network zyada slow ya disconnected to nahi hua. Rule hai ASPL <= tau x ASPL0
    # aur 99% reachability bachi ho.
    def ok(self, G, tau):
        if math.isinf(tau):
            return True
        a, r = self.measure(G)
        return a <= tau * self.base_aspl and r >= 0.99 * self.base_reach
# ------------------------------------------------------------------ SIR with time-to-peak
# Mastermind se ek epidemic (SIR) simulate karta hai. Har step mein log infected hote hain
# (probability beta=0.1) ya recover hote hain (gamma=0.05). Peak, final size aur peak ka time return
# karta hai.
def sir_t(G, src, beta, gamma, steps, rng):
    infected, recovered, hist = {src}, set(), [1]
    for _ in range(steps):
        new = set()
        for u in infected:
            for v in G[u]:
                if v not in infected and v not in recovered and v not in new and rng.random() < beta:
                    new.add(v)
        rec = {u for u in infected if rng.random() < gamma}
        infected = (infected | new) - rec
        recovered |= rec
        hist.append(len(infected))
        if not infected:
            break
    peak = max(hist)
    return peak, len(recovered) + len(infected), hist.index(peak)
# Original aur edited graph par 100 baar same random seed se epidemic chalata hai. Isse farak sirf
# edits ki wajah se aata hai, luck se nahi. Chhota farak = network ka kaam nahi bigda.
def sir_compare(G0, G1, src, runs, seed, beta=0.1, gamma=0.05, steps=50):
    pk, sz, dt = [], [], []
    for i in range(runs):
        a = sir_t(G0, src, beta, gamma, steps, random.Random(seed + i))
        b = sir_t(G1, src, beta, gamma, steps, random.Random(seed + i))
        pk.append(100 * (a[0] - b[0]) / max(a[0], 1))
        sz.append(100 * (a[1] - b[1]) / max(a[1], 1))
        dt.append(b[2] - a[2])
    f = lambda x: {"mean": st.mean(x), "std": st.pstdev(x)}
    return {"peak_reduction_pct": f(pk), "size_reduction_pct": f(sz), "peak_time_delay_steps": f(dt)}
# Node2Vec (numpy mein vectorized): sab walkers ek saath ek kadam chalte hain (pure-Python loop nahi).
# Biased step (p, q) rejection sampling se; "x, prev ka dost hai?" binary search se check hota hai.
# Phir paas-paas aaye nodes ka count -> PPMI -> SVD se har node ke `dim` numbers (embedding).
def node2vec_embed(G, nodes, dim, nw, wl, p, q, window, seed):
    rng = np.random.default_rng(seed)
    n = len(nodes)
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=np.int8))
    A.sort_indices()
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    deg = np.diff(indptr)
    keys = np.repeat(np.arange(n, dtype=np.int64), deg) * n + indices        # sorted edge keys u*n+v
    maxw = max(1 / p, 1.0, 1 / q)
    walks = np.full((n * nw, wl), -1, dtype=np.int64)
    walks[:, 0] = np.tile(np.arange(n, dtype=np.int64), nw)
    for t in range(1, wl):
        cur = walks[:, t - 1]
        idx = np.nonzero((cur >= 0) & (deg[np.maximum(cur, 0)] > 0))[0]
        if idx.size == 0:
            break
        c = cur[idx]
        if t == 1:
            nxt = indices[indptr[c] + (rng.random(idx.size) * deg[c]).astype(np.int64)]
        else:
            prev = walks[idx, t - 2]
            nxt = np.empty(idx.size, dtype=np.int64); todo = np.arange(idx.size)
            for it in range(30):
                cc = c[todo]
                x = indices[indptr[cc] + (rng.random(todo.size) * deg[cc]).astype(np.int64)]
                pv = prev[todo]
                key = pv * n + x
                pos = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
                w = np.where(x == pv, 1 / p, np.where(keys[pos] == key, 1.0, 1 / q))
                ok = (rng.random(todo.size) * maxw <= w) | (it == 29)
                nxt[todo[ok]] = x[ok]
                todo = todo[~ok]
                if todo.size == 0:
                    break
        walks[idx, t] = nxt
    C = sp.csr_matrix((n, n), dtype=np.float64)
    for off in range(1, window + 1):
        a, b = walks[:, :-off].ravel(), walks[:, off:].ravel()
        mk = (a >= 0) & (b >= 0)
        Co = sp.coo_matrix((np.ones(mk.sum()), (a[mk], b[mk])), shape=(n, n)).tocsr()
        C = C + Co + Co.T
    tot = C.sum(); rs = np.asarray(C.sum(1)).ravel() + 1e-9; cs = np.asarray(C.sum(0)).ravel() + 1e-9
    C = C.tocoo()
    pmi = np.log(C.data * tot / (rs[C.row] * cs[C.col]))
    keep = pmi > 0
    M = sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(n, n))
    k = max(1, min(dim, n - 2))
    U, S, _ = svds(M, k=k, random_state=seed)  # type: ignore
    return U * np.sqrt(S)
# GCN ke liye normalised adjacency matrix banata hai, jisse neighbours ki information mix hoti hai.
def norm_adj(G, nodes):
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=float) + sp.eye(len(nodes))
    d = np.asarray(A.sum(1)).ravel()
    D = sp.diags(1 / np.sqrt(d))
    return (D @ A @ D).tocsr()
# Embedding aur log(degree) ko jodkar standardise karta hai.
def features(G, nodes, emb, mu=None, sd=None):
    deg = np.log1p(np.array([G.degree(n) for n in nodes], float))[:, None]
    X = np.hstack([emb, deg])
    if mu is None or sd is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd
# Chhota neural network jo neighbours se information leta hai (2 layers). Hamne torch ki jagah numpy
# use kiya hai.
class GCN:
    """2-layer GCN, binary node classification: sigmoid(A relu(A X W1) W2). Manual backprop + Adam."""
    def __init__(self, din, hid, seed):
        r = np.random.RandomState(seed)
        self.W1 = r.randn(din, hid) * math.sqrt(2 / din); self.W2 = r.randn(hid, 1) * math.sqrt(1 / hid)

    # Prediction nikalta hai: har node ka suspicion score.
    def forward(self, A, X):
        Z0 = A @ X; H1p = Z0 @ self.W1; H1 = np.maximum(H1p, 0); Z1 = A @ H1
        return Z0, H1p, Z1, (Z1 @ self.W2).ravel()

    # Training: gradients haath se likhe hain, Adam optimiser use hota hai.
    def fit(self, A, X, y, mask, epochs=150, lr=0.02, wd=5e-4):
        pw = (mask & (y == 0)).sum() / max((mask & (y == 1)).sum(), 1)
        m1 = [np.zeros_like(self.W1), np.zeros_like(self.W2)]; m2 = [np.zeros_like(self.W1), np.zeros_like(self.W2)]
        for t in range(1, epochs + 1):
            Z0, H1p, Z1, lg = self.forward(A, X)
            p = 1 / (1 + np.exp(-np.clip(lg, -30, 30)))
            w = np.where(y == 1, pw, 1.0) * mask / max(mask.sum(), 1)
            dl = ((p - y) * w)[:, None]
            gW2 = Z1.T @ dl + wd * self.W2
            dH1p = (A @ (dl @ self.W2.T)) * (H1p > 0)
            gW1 = Z0.T @ dH1p + wd * self.W1
            for i, (W, g) in enumerate(((self.W1, gW1), (self.W2, gW2))):
                m1[i] = 0.9 * m1[i] + 0.1 * g; m2[i] = 0.999 * m2[i] + 0.001 * g * g
                W -= lr * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)

    # Har node ka suspicion score return karta hai.
    def score(self, A, X):
        return self.forward(A, X)[3]
# Batata hai ki attacker ki list mein mastermind kis number par hai. 1 matlab sabse pehle pakda gaya.
def suspicion_rank(scores, i):
    return 1 + int((scores > scores[i]).sum())
_G0_CACHE = {}
# Original graph ke embeddings aur static attacker ek hi baar banakar cache karta hai, taaki har
# strategy ke liye dobara train na karna pade (time bachta hai).
def _g0_state(G0, nodes, mi, args):
    """Embeddings + trained static attacker depend only on the original graph: compute once, reuse for every strategy."""
    key = (id(G0), mi, args.seed, args.gnn_seeds, args.emb_dim, args.walks, args.walk_len, args.epochs,
           args.hidden, args.gnn_q, args.bc_k)
    if key in _G0_CACHE:
        return _G0_CACHE[key]
    n = len(nodes)
    A0 = norm_adj(G0, nodes)
    y0, npos = centrality_labels(G0, nodes, args.gnn_q, args.bc_k, args.seed)
    per = []
    for s_ in range(args.gnn_seeds):
        sd_ = args.seed + 100 * s_
        E0 = node2vec_embed(G0, nodes, args.emb_dim, args.walks, args.walk_len, args.n2v_p, args.n2v_q, 4, sd_)
        X0, mu, sdv = features(G0, nodes, E0)
        train = np.random.RandomState(sd_).rand(n) < 0.7
        train[mi] = False                                           # mastermind never seen in training
        g = GCN(X0.shape[1], args.hidden, sd_); g.fit(A0, X0, y0, train, args.epochs)
        per.append((sd_, E0, mu, sdv, train, g, suspicion_rank(g.score(A0, X0), mi)))
    _G0_CACHE[key] = (A0, y0, npos, per)
    return _G0_CACHE[key]
# Poora GNN attack chalata hai. Mastermind ko training se door rakhta hai. Static attacker purane
# graph par train hota hai; adaptive attacker naye (edited) graph par dobara train hota hai. Aakhir
# mein rank aur evasion rate nikalta hai.
def gnn_evasion(G0, G1, m, args):
    """Mastermind's rank in the GCN's suspicion ranking (1 = most suspicious). Averaged over seeds."""
    nodes = sorted(G0.nodes()); mi = nodes.index(m)
    A0, y0, npos, per = _g0_state(G0, nodes, mi, args)
    A1 = norm_adj(G1, nodes)
    y1, _ = centrality_labels(G1, nodes, args.gnn_q, args.bc_k, args.seed)
    out = {"before": [], "static": [], "adaptive": []}
    for sd_, E0, mu, sdv, train, g, rank0 in per:
        E1 = node2vec_embed(G1, nodes, args.emb_dim, args.walks, args.walk_len, args.n2v_p, args.n2v_q, 4, sd_)
        R, _ = orthogonal_procrustes(E1, E0); E1 = E1 @ R          # align embedding spaces
        X1s, _, _ = features(G1, nodes, E1, mu, sdv)
        X1a, _, _ = features(G1, nodes, E1)
        out["before"].append(rank0)
        out["static"].append(suspicion_rank(g.score(A1, X1s), mi))
        g2 = GCN(X1a.shape[1], args.hidden, sd_); g2.fit(A1, X1a, y1, train, args.epochs)
        out["adaptive"].append(suspicion_rank(g2.score(A1, X1a), mi))
    res: dict = {"flag_threshold_rank": npos}
    for k_, v in out.items():
        res[k_ + "_rank_mean"] = st.mean(v)
        res[k_ + "_flagged_rate"] = sum(1 for r_ in v if r_ <= npos) / len(v)
    res["evasion_static"] = 1 - res["static_flagged_rate"]
    res["evasion_adaptive"] = 1 - res["adaptive_flagged_rate"]
    return res


# ===================== Part 7: DIRECTED motifs (--directed) =====================
# Directed dataset (arcs) padhta hai. Strategies undirected version (D.to_undirected()) par chalti hain.
def load_digraph(path):
    D = nx.DiGraph()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.replace(",", " ").split()
            try:
                u, v = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                continue
            if u != v:
                D.add_edge(u, v)
    return D


# Mastermind ke har triangle (3 log jo undirected mein jude hain) ka directed type (networkx triad code):
#   030T = feed-forward loop (A->B, B->C, A->C)   030C = cycle (A->B->C->A)   300 = teeno taraf mutual, ...
def triad_profile(D, m):
    nb = set(D.predecessors(m)) | set(D.successors(m))
    cnt = Counter()
    for x in nb:
        nx_ = (set(D.predecessors(x)) | set(D.successors(x))) & nb
        for y in nx_:
            if y > x:
                cnt[nx.triad_type(D.subgraph((m, x, y)))] += 1
    return cnt


# Directed summary: in/out degree, mutual dyads (A<->B), triad profile (feed-forward, cycle, total closed triads).
def directed_summary(D, m):
    prof = triad_profile(D, m)
    return {"in_deg": D.in_degree(m), "out_deg": D.out_degree(m),
            "mutual": len(set(D.predecessors(m)) & set(D.successors(m))),
            "ffl_030T": prof.get("030T", 0), "cycle_030C": prof.get("030C", 0),
            "closed_triads": sum(prof.values()), "profile": dict(prof)}


# Undirected edits ko directed graph par laga deta hai: hataayi edge = dono arcs hatao, jodi edge = dono arcs jodo
# (assumption: nayi dosti reciprocal maani gayi).
def apply_edits_to_digraph(D0, G0, G1):
    D1 = D0.copy()
    for u, v in G0.edges():
        if not G1.has_edge(u, v):
            D1.remove_edges_from([(u, v), (v, u)])
    for u, v in G1.edges():
        if not G0.has_edge(u, v):
            D1.add_edge(u, v); D1.add_edge(v, u)
    return D1


# ===================== Part 6: runner =====================
# Naam se strategy function deta hai; HMOTIF-LAT ko latency settings ke saath lapet deta hai.
def make_strategy(name, meter, tau):
    if name == "HMOTIF-LAT":
        return lambda G, m, h, r, a, k, seed, rng: _hmotif_lat(G, m, h, r, a, k, seed, rng, meter, tau)
    return STRATEGIES[name]


_M0 = {}


# Graph ki copy par strategy chalata hai, budget aur keep-frac rule maanta hai, phir motif/ASPL/SIR/GNN naapta hai.
# Motif "after" counts INCREMENTAL nikalte hain (base G0 counts + sirf affected rows).
def run_strategy(name, G0, nodes, mi, m, hidden, meter, args, tau=None, budget=None, do_gnn=None, do_sir=True, D0=None):
    tau = args.tau if tau is None else tau
    budget = args.budget if budget is None else budget
    G = G0.copy(); rng = random.Random(args.seed)
    r, a = split_budget(budget); fn = make_strategy(name, meter, tau)
    t0 = time.time()
    if id(G0) not in _M0:
        base = motif_counts(G0, nodes)
        _M0[id(G0)] = (base, motif_metrics_from(base, mi))
    base, b = _M0[id(G0)]
    keep = max(1, math.ceil(args.keep_frac * G0.degree(m)))   # mastermind network se alag na ho jaye
    for _ in range(args.iterations):
        r_eff = min(r, G.degree(m) - keep)
        if r_eff <= 0:
            break
        rem, add = fn(G, m, hidden, r_eff, a, args.edge_k, args.seed, rng)
        assert rem <= r and add <= a, "budget violated"
    f = motif_metrics_from(motif_counts_update(base, G0, G, nodes), mi)
    asp, reach = meter.measure(G)
    res = {
        "before": b, "after": f,
        "reduction_pct": {x: (100 * (b[x] - f[x]) / b[x] if b[x] else 0.0) for x in ("tri", "wo", "c4", "score")},
        "rank_motif": (b["rank"], f["rank"]),
        "aspl_before": meter.base_aspl, "aspl_after": asp,
        "aspl_inflation_pct": 100 * (asp - meter.base_aspl) / meter.base_aspl,
        "reach_ratio": reach / meter.base_reach,
        "edges_changed": sum(1 for e in G0.edges() if not G.has_edge(*e)) + sum(1 for e in G.edges() if not G0.has_edge(*e)),
    }
    # headline: teeno raw motif counts (triangle, wedge, 4-cycle) ke % drop ka average ("MotifDrop%")
    res["reduction_pct"]["motif"] = (res["reduction_pct"]["tri"] + res["reduction_pct"]["wo"] + res["reduction_pct"]["c4"]) / 3
    if D0 is not None:
        res["directed"] = {"before": directed_summary(D0, m), "after": directed_summary(apply_edits_to_digraph(D0, G0, G), m)}
    if do_sir:
        res["sir"] = sir_compare(G0, G, m, args.sir_runs, args.seed)
    if args.gnn if do_gnn is None else do_gnn:
        res["gnn"] = gnn_evasion(G0, G, m, args)
    res["seconds"] = time.time() - t0
    return res


# ===================== Self-test: motif result sahi hai ya nahi =====================
# Chhote random graph par check karta hai: (1) triangles = networkx, (2) 4-cycles = brute force,
# (3) wedges formula, (4) edge-hatane ka asar formula = asli removal, (5) incremental counts = full recompute.
def selftest():
    import itertools
    ok = True
    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"); ok = ok and bool(cond)
    G = nx.gnp_random_graph(40, 0.18, seed=3); nodes = sorted(G); c = motif_counts(G, nodes)
    t_nx = nx.triangles(G)
    check("triangles == networkx.triangles (sab 40 nodes)", all(abs(c["tri"][i] - [v]) < 1e-9 for i, v in enumerate(nodes)))
    def c4_bf(v):
        cnt = 0
        for x, y, u in itertools.permutations([n for n in G if n != v], 3):
            if G.has_edge(v, x) and G.has_edge(x, u) and G.has_edge(u, y) and G.has_edge(y, v):
                cnt += 1
        return cnt / 2
    check("4-cycles == brute force (12 nodes)", all(abs(c["c4"][i] - c4_bf(v)) < 1e-9 for i, v in enumerate(nodes[:12])))
    check("open wedges == C(deg,2) - triangles", np.allclose(c["wo"], c["deg"] * (c["deg"] - 1) / 2 - c["tri"]))
    m = max(G, key=G.degree); i = nodes.index(m); stats, *_ = mastermind_edge_stats(G, m); good = True
    for v in list(G[m]):
        H = G.copy(); H.remove_edge(m, v); ch = motif_counts(H, nodes); cc, ww, qq = stats[v]
        good &= (abs(c["tri"][i] - ch["tri"][i] - cc) < 1e-9 and abs(c["wo"][i] - ch["wo"][i] - ww) < 1e-9
                 and abs(c["c4"][i] - ch["c4"][i] - qq) < 1e-9)
    check(f"edge-removal effect formula == real removal (all {G.degree(m)} edges of mastermind)", good)
    rng = random.Random(1); G1 = G.copy()
    for _ in range(10):
        u, v = rng.sample(nodes, 2)
        G1.remove_edge(u, v) if G1.has_edge(u, v) else G1.add_edge(u, v)
    inc = motif_counts_update(c, G, G1, nodes, max_frac=1.0); full = motif_counts(G1, nodes)
    check("incremental counts == full recompute", all(np.allclose(inc[k], full[k]) for k in ("tri", "wo", "c4", "deg", "clus")))
    D = nx.gnp_random_graph(40, 0.15, seed=2, directed=True); md = max(D, key=lambda n: D.in_degree(n) + D.out_degree(n))
    U = D.to_undirected(); bf = Counter()
    for x, y in itertools.combinations([n for n in D if n != md], 2):
        if U.has_edge(md, x) and U.has_edge(md, y) and U.has_edge(x, y):
            bf[nx.triad_type(D.subgraph((md, x, y)))] += 1
    check("directed triad profile == brute force", triad_profile(D, md) == bf)
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


# Print ko terminal aur file dono mein bhejta hai (taaki terminal ka result .txt mein bhi save ho).
class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for s_ in self.streams:
            s_.write(text)
    def flush(self):
        for s_ in self.streams:
            s_.flush()


# Parallel workers ke liye: ek (strategy) ya (tau, budget) ka kaam. Top-level function chahiye (Windows spawn ke liye).
def _job(job):
    kind, key, G, nodes, mi, m, hidden, meter, args, D0 = job
    if kind == "strategy":
        return run_strategy(key, G, nodes, mi, m, hidden, meter, args, D0=D0)
    tau, b = key
    return run_strategy("HMOTIF-LAT", G, nodes, mi, m, hidden, meter, args, tau=tau, budget=b, do_gnn=True, do_sir=False)


# jobs ko --workers processes mein parallel chalata hai (workers=1 to ek-ek karke). Order wahi rehta hai.
def run_jobs(jobs, workers):
    w = workers if workers > 0 else min(len(jobs), os.cpu_count() or 1)
    if w <= 1 or len(jobs) == 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=w) as ex:
        return list(ex.map(_job, jobs))


# Woh settings chunta hai jinse behtar koi aur nahi hai: zyada BC drop, kam ASPL badhna aur zyada
# evasion, teeno saath mein.
def pareto_front(points):
    """points: dicts with bc_red (max), aspl (min), evasion (max). Returns non-dominated indices."""
    def dom(p, q):
        ge = p["bc_red"] >= q["bc_red"] and p["aspl"] <= q["aspl"] and p["evasion"] >= q["evasion"]
        gt = p["bc_red"] > q["bc_red"] or p["aspl"] < q["aspl"] or p["evasion"] > q["evasion"]
        return ge and gt
    return [i for i, p in enumerate(points) if not any(dom(q, p) for j, q in enumerate(points) if j != i)]


# Terminal mein comparison table print karta hai.
def report(results):
    W = 154
    print("\n" + "=" * W)
    print(f"{'Strategy':<11}{'Tri%':>7}{'Wedge%':>8}{'C4%':>7}{'MotifDrop%':>11}{'Motif rank':>12}{'Clus b->a':>14}"
          f"{'ASPL+%':>8}{'edits':>6}{'SIR size% (mean±std)':>24}{'GCN rank bef/st/ad':>20}{'evade st/ad':>13}{'sec':>7}")
    print("-" * W)
    for n, r in results.items():
        s = r.get("sir"); g = r.get("gnn"); red = r["reduction_pct"]
        gr = f"{g['before_rank_mean']:.0f}/{g['static_rank_mean']:.0f}/{g['adaptive_rank_mean']:.0f}" if g else "-"
        ge = f"{g['evasion_static']:.2f}/{g['evasion_adaptive']:.2f}" if g else "-"
        sr = f"{s['size_reduction_pct']['mean']:>15.2f} ± {s['size_reduction_pct']['std']:<5.2f}" if s else f"{'-':>24}"
        print(f"{n:<11}{red['tri']:>7.1f}{red['wo']:>8.1f}{red['c4']:>7.1f}{red['motif']:>11.1f}"
              f"{str(r['rank_motif'][0]) + '->' + str(r['rank_motif'][1]):>12}"
              f"{r['before']['clus']:>8.3f}->{r['after']['clus']:<5.3f}"
              f"{r['aspl_inflation_pct']:>8.2f}{r['edges_changed']:>6}{sr}{gr:>20}{ge:>13}{r['seconds']:>7.1f}")
    print("=" * W)
    print("Motif rank: bada number = chhupa hua (1 = sabse suspicious). GCN rank: 1 = attacker ne sabse pehle pakda. "
          "evade = mastermind attacker ki flagged list se bahar raha.")
    weak = [n for n, r in results.items() if r.get("gnn") and r["gnn"]["before_flagged_rate"] < 1.0]
    if weak:
        print("WARNING: attacker edits se PEHLE bhi mastermind ko (poori tarah) nahi pakad paaya -> evade numbers bharosemand nahi. "
              "--gnn-q badhao (jaise 0.05) ya --epochs/--walks badhao.")
    if any("directed" in r for r in results.values()):
        print("\nDIRECTED motifs of mastermind (before -> after):")
        print(f"{'Strategy':<11}{'out-deg':>12}{'in-deg':>12}{'mutual':>12}{'FFL 030T':>12}{'cycle 030C':>13}{'closed triads':>16}")
        for n, r in results.items():
            d = r["directed"]; b_, a_ = d["before"], d["after"]
            f2 = lambda k: f"{b_[k]}->{a_[k]}"
            print(f"{n:<11}{f2('out_deg'):>12}{f2('in_deg'):>12}{f2('mutual'):>12}{f2('ffl_030T'):>12}"
                  f"{f2('cycle_030C'):>13}{f2('closed_triads'):>16}")


# Command-line options padhta hai, graph load karta hai, hidden community aur mastermind (motif se) dhoondta hai,
# motif aur betweenness ka time naapta hai, phir strategies ya Pareto sweep chalata hai, aur JSON/CSV save karta hai.
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", help="edge-list file (--selftest ke liye zaroori nahi)")
    p.add_argument("--budget", type=int, default=15)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--tau", type=float, default=1.05, help="max ASPL inflation factor for HMOTIF-LAT (inf = off)")
    p.add_argument("--aspl-k", type=int, default=20)
    p.add_argument("--sir-runs", type=int, default=100)
    p.add_argument("--bc-k", type=int, default=300, help="sirf timing comparison aur label seed ke liye")
    p.add_argument("--edge-k", type=int, default=100, help="unused (compatibility)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gnn", action="store_true", help="run Node2Vec+GCN evasion test")
    p.add_argument("--gnn-seeds", type=int, default=3)
    p.add_argument("--gnn-q", type=float, default=0.05, help="motif score ke top fraction jo attacker ko flag karna hai")
    p.add_argument("--emb-dim", type=int, default=16)
    p.add_argument("--walks", type=int, default=5)
    p.add_argument("--walk-len", type=int, default=20)
    p.add_argument("--n2v-p", type=float, default=1.0)
    p.add_argument("--n2v-q", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--keep-frac", type=float, default=0.3,
                   help="mastermind kam se kam itni fraction original degree rakhe (isolate na ho)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--workers", type=int, default=0, help="parallel processes (0 = auto, 1 = parallel off)")
    p.add_argument("--directed", action="store_true", help="dataset directed padho; directed triad profile bhi do")
    p.add_argument("--selftest", action="store_true", help="motif counts ka sanity test chalao aur ruk jao")
    p.add_argument("--no-txt", action="store_true", help="terminal output ko .txt mein save mat karo")
    p.add_argument("--no-timing", action="store_true", help="motif vs betweenness timing skip karo")
    p.add_argument("--pareto", action="store_true")
    p.add_argument("--taus", type=float, nargs="+", default=[1.02, 1.05, 1.10, float("inf")])
    p.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--out", default="results_motif.json")
    args = p.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.graph:
        p.error("--graph chahiye (ya --selftest chalao)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)        # results folder na ho to bana do
    txt_path = os.path.splitext(args.out)[0] + ".txt"
    txt_f = None
    if not args.no_txt:
        txt_f = open(txt_path, "w", encoding="utf-8"); sys.stdout = _Tee(sys.__stdout__, txt_f)

    D0 = None
    if args.directed:
        D0 = load_digraph(args.graph); G = D0.to_undirected()
    else:
        G = load_graph(args.graph)
    nodes = sorted(G.nodes())
    hidden = detect_hidden_community(G, args.seed)
    m = pick_mastermind_motif(G, hidden, nodes); mi = nodes.index(m)
    meter = AsplMeter(G, args.aspl_k, args.seed)
    print(f"Graph: {len(G)} nodes, {G.number_of_edges()} edges | hidden community: {len(hidden)} | mastermind: {m} "
          f"| ASPL0 ~ {meter.base_aspl:.3f} | tau = {args.tau}")

    out = {"graph": args.graph, "mastermind": m, "args": {k: (None if isinstance(v, float) and math.isinf(v) else v)
                                                          for k, v in vars(args).items()}}
    if not args.no_timing:       # teacher ko dikhane ke liye: motif counting vs sampled betweenness ka asli time
        t0 = time.time(); motif_counts(G, nodes); t_motif = time.time() - t0
        t0 = time.time(); nx.betweenness_centrality(G, k=min(args.bc_k, len(G)), seed=args.seed); t_bc = time.time() - t0
        t0 = time.time(); nx.triangles(G); t_nx = time.time() - t0
        print(f"TIMING (ek baar, poore graph par): motif counts (tri+wedge+4cycle, scipy) = {t_motif:.2f}s | "
              f"networkx triangles = {t_nx:.2f}s | sampled betweenness (k={args.bc_k}) = {t_bc:.2f}s")
        out["timing_seconds"] = {"motif_counts": t_motif, "nx_triangles": t_nx, "sampled_bc": t_bc}
    if args.pareto:
        combos = [(tau, b) for tau in args.taus for b in args.budgets]
        outs = run_jobs([("pareto", c, G, nodes, mi, m, hidden, meter, args, None) for c in combos], args.workers)
        pts, rows = [], []
        for (tau, b), r in zip(combos, outs):
            ev = r["gnn"]["evasion_adaptive"]
            pts.append({"bc_red": r["reduction_pct"]["motif"], "aspl": r["aspl_inflation_pct"], "evasion": ev})
            rows.append({"tau": tau, "budget": b, "motif_drop_pct": pts[-1]["bc_red"],
                         "aspl_infl_pct": pts[-1]["aspl"], "motif_rank_after": r["rank_motif"][1],
                         "gcn_rank_static": r["gnn"]["static_rank_mean"],
                         "gcn_rank_adaptive": r["gnn"]["adaptive_rank_mean"], "evasion_adaptive": ev})
            print(f"tau={tau} b={b}: motif drop -{pts[-1]['bc_red']:.1f}%  ASPL+{pts[-1]['aspl']:.2f}%  evasion(adaptive)={ev:.2f}")
        front = set(pareto_front(pts))
        for i, row in enumerate(rows):
            row["pareto_optimal"] = i in front
        with open(args.out.replace(".json", "_pareto.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        out["pareto"] = rows
        print("Pareto-optimal:", [(rows[i]["tau"], rows[i]["budget"]) for i in sorted(front)])
    else:
        names = ("HMOTIF-LAT", "HMOTIF", "HMIC", "RANDOM")
        outs = run_jobs([("strategy", n, G, nodes, mi, m, hidden, meter, args, D0) for n in names], args.workers)
        results = dict(zip(names, outs))
        report(results)
        out["results"] = results
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Saved {args.out}" + ("" if args.no_txt else f" and {txt_path}"))
    if txt_f:
        sys.stdout = sys.__stdout__; txt_f.close()


if __name__ == "__main__":
    main()