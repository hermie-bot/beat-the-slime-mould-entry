"""Railway design entry: a 2-edge-connected low-detour backbone over the
population peaks, then greedy coverage growth through the populated cells.

Usage: python entry.py city.json network.json
Reads only city.json's "people" (x, y, population) and "peaks" (x, y). Writes
{"nodes": [[x,y],...], "links": [[a,b],...], "peaks": [node of peak 0, ...]}.
Deterministic: fixed arithmetic, no randomness that is not seeded.
"""
import json, sys, math, heapq
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import networkx as nx

TAU = 1.30          # max mean detour over the peak pairs (real railways: 1.42-1.60)
TARGET = 0.82       # share of people within 1 km of track to reach
RAD = 1.5           # candidate edge radius among populated cells (km)


def _matrix(n, edges, D):
    a = np.asarray(sorted(edges), dtype=int).reshape(-1, 2)
    r = np.r_[a[:, 0], a[:, 1]]
    c = np.r_[a[:, 1], a[:, 0]]
    w = D[r, c]
    return csr_matrix((w, (r, c)), shape=(n, n))


def _allpairs(n, edges, D):
    return shortest_path(_matrix(n, edges, D), directed=False, unweighted=False)


def _detour(M, D):
    n = M.shape[0]
    i, j = np.triu_indices(n, 1)
    return float(np.mean(M[i, j] / D[i, j]))


def _is_2ec(n, edges):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    if n > 1 and not nx.is_connected(G):
        return False
    return len(list(nx.bridges(G))) == 0


def _delaunay(P):
    tri = Delaunay(P)
    ee = set()
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            ee.add((int(min(a, b)), int(max(a, b))))
    return ee


def _two_opt(tour, D):
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                if i == 0 and j == n - 1:
                    continue
                a, b = tour[i], tour[(i + 1) % n]
                c, d = tour[j], tour[(j + 1) % n]
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
    return tour


def tsp_tour(P, D):
    """Deterministic multi-start nearest neighbour + 2-opt."""
    n = len(P)
    best = None
    bestL = 1e18
    starts = [0, n // 2, n - 1] + list(range(0, n, 7))[:8]
    for s in starts:
        tour = [s]
        un = set(range(n)) - {s}
        while un:
            i = min(un, key=lambda j: D[tour[-1], j])
            tour.append(i); un.remove(i)
        tour = _two_opt(tour, D)
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < bestL:
            bestL = L; best = tour
    return best


def chord_greedy(P, tour, tau, D, maxeval=300):
    n = len(P)
    E = set((min(tour[i], tour[(i + 1) % n]), max(tour[i], tour[(i + 1) % n])) for i in range(n))
    missing = sorted((D[u, v], int(u), int(v)) for u in range(n) for v in range(u + 1, n)
                     if (u, v) not in E)
    cand = [(u, v) for _, u, v in missing[:maxeval]]
    cur = _detour(_allpairs(n, E, D), D)
    while cur > tau:
        best = None
        for u, v in cand:
            if (u, v) in E:
                continue
            E2 = E | {(u, v)}
            d2 = _detour(_allpairs(n, E2, D), D)
            gain = cur - d2
            sc = gain / D[u, v]
            if best is None or sc > best[0]:
                best = (sc, u, v, d2)
        if best is None or best[0] <= 1e-12:
            break
        E.add((best[1], best[2])); cur = best[3]
    return E


def prune(P, tau, E0, D):
    n = len(P)
    E = set(E0)
    improved = True
    while improved:
        improved = False
        for e in sorted(E, key=lambda e: -D[e[0], e[1]]):
            E2 = E - {e}
            if not _is_2ec(n, E2):
                continue
            if _detour(_allpairs(n, E2, D), D) <= tau:
                E = E2; improved = True
    return E


def prune_restarts(P, tau, E0, D, restarts=8, seed=12345):
    """A few shuffled removal orders; keep the shortest 2EC result within tau."""
    n = len(P)
    rng = np.random.default_rng(seed)
    best = set(E0)
    bestL = sum(D[a, b] for a, b in best)
    for _ in range(restarts):
        E = set(E0)
        improved = True
        while improved:
            improved = False
            order = sorted(E)
            rng.shuffle(order)
            for e in order:
                if e not in E:
                    continue
                E2 = E - {e}
                if not _is_2ec(n, E2):
                    continue
                if _detour(_allpairs(n, E2, D), D) <= tau:
                    E = E2; improved = True
        L = sum(D[a, b] for a, b in E)
        if L < bestL:
            bestL = L; best = E
    return best


def _seg_pts(a, b, step=0.1):
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    m = max(2, int(L / step) + 1)
    t = np.linspace(0.0, 1.0, m)[:, None]
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t


def coverage(xy, pop, S, edges, covered, tree, target, rad=RAD):
    """Greedy connected coverage growth on the cell-neighbour graph."""
    n = len(xy)
    pairs = tree.query_pairs(rad, output_type='ndarray')
    pairs = np.array([(min(a, b), max(a, b)) for a, b in pairs], dtype=int)
    lens = np.hypot(xy[pairs[:, 0], 0] - xy[pairs[:, 1], 0], xy[pairs[:, 0], 1] - xy[pairs[:, 1], 1])
    covsets = []
    for a, b in pairs:
        idx = tree.query_ball_point(_seg_pts(xy[a], xy[b], 0.25), 1.0)
        s = set()
        for l in idx:
            s.update(l)
        covsets.append(s)
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(pairs):
        adj[a].append(i); adj[b].append(i)
    total = pop.sum()
    share = pop[covered].sum() / total
    hn = []

    def gain(i):
        return sum(pop[c] for c in covsets[i] if not covered[c])

    def push(i):
        g = gain(i)
        if g > 0:
            heapq.heappush(hn, (-g / lens[i], i))

    for c in S:
        for i in adj[c]:
            a, b = pairs[i]
            if (a in S) != (b in S):
                push(i)
    while share < target:
        found = False
        while hn:
            negr, i = heapq.heappop(hn)
            a, b = pairs[i]
            if (a in S) != (b in S):
                g = gain(i)
                if g <= 0:
                    continue
                r = g / lens[i]
                if (not hn) or r >= -hn[0][0] - 1e-12:
                    found = True
                    break
                heapq.heappush(hn, (-r, i))
        if not found:
            break
        new = b if a in S else a
        S.add(int(new))
        edges.add((int(a), int(b)))
        for c in covsets[i]:
            covered[c] = True
        share = pop[covered].sum() / total
        for j in adj[new]:
            aa, bb = pairs[j]
            if (aa in S) != (bb in S):
                push(j)
    return share


def build(city):
    P = np.array(city["people"], float)
    xy = P[:, :2]
    pop = P[:, 2]
    pk = np.array(city["peaks"], float)
    n = len(pk)
    tree = cKDTree(xy)
    dd, pk_cell = tree.query(pk)
    D = cdist(pk, pk)
    tour = tsp_tour(pk, D)
    E = chord_greedy(pk, tour, TAU, D)
    E = prune(pk, TAU, E, D)
    E = prune_restarts(pk, TAU, E, D)
    edges = set((min(int(pk_cell[a]), int(pk_cell[b])), max(int(pk_cell[a]), int(pk_cell[b])))
                for a, b in E)
    covered = np.zeros(len(P), bool)
    for a, b in edges:
        idx = tree.query_ball_point(_seg_pts(xy[a], xy[b], 0.1), 1.0)
        for l in idx:
            covered[l] = True
    S = set(int(q) for q in pk_cell)
    coverage(xy, pop, S, edges, covered, tree, TARGET)
    nodes = [[float(x), float(y)] for x, y in xy]
    links = [[int(a), int(b)] for a, b in sorted(edges)]
    return {"nodes": nodes, "links": links, "peaks": [int(q) for q in pk_cell]}


def main():
    city = json.load(open(sys.argv[1]))
    net = build(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
