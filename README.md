# HNSW from scratch in C++

An implementation of Hierarchical Navigable Small World (HNSW) graphs for approximate nearest neighbour search, written to understand how the algorithm works.

## Why I built this

I wanted to implement a vector database from scratch. I had a reasonable idea of what vectors and embeddings (of images or text) are, but the database itself was the interesting part: how do you search a vector space for approximate nearest neighbours without comparing against everything?

That led me to HNSW. The videos I found didn't give me a proper picture, so I read the research paper (Malkov and Yashunin, [*Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*](https://arxiv.org/abs/1603.09320)) and some of its citations, then implemented and tested it.

## What I learned

- **Small world:** a graph where any two nodes are connected by a short path, even though each node has few links,the max degree is limited and hence datastructres while searching using bfs/greedy dont get too large.They usually have short links and some long links wiht some probability.
- **Navigable:** a decentralised algorithm,where we dont have information about whole grpah and for a node neighbours of its long neighbours are unknown,so following some form of greedy/local heuristic based approach we can read closest neighbour,it was also proven that for specific distribution the average time complexity is poly logarithmic.I specifically tried to prove a case of this for a grid of nxn points with random link to farther points with probabiltiy k*(1/r^alpha) r is manhattan distance and derive the coefficient of N in time complexity and set it to zero to get required alpha.This proof was done in a research paper cited by the above paper and I did it myself.
- **Layers:** Each node has  max layer l ,we can think of it belonging to all layers from 0 to l,and it has edges to other nodes,the edges or the neighborhoods as the paper calls it belong to layers,essentially higher layers have fewer nodes and are sparse,lesser max degree and less edges in these layers,as we go lower nodes and edges increases,two nodes can be neighbours to each other in different layers,we can think of it as zooming in and zooming out.
- **Searching** The searching also essentially takes advantage of the zoom in zoom out,it finds nearest neighbour in higher layer,and then looks at its neighbourhood in lower layer and searches for nearest neighbour in lower layer,and so on till level 0 and finds set of entry points to do one final search in layer 0 where all are present,the construction ensures grredy search in layer gives closest neighbour in that layer,and entering the lower layer form that point ensures greedy finds closest in the lower layer.
- **Why exponential:** each node's top layer is `floor(-ln(u) * mL)` with `u ~ Uniform(0,1)`, so the chance of reaching layer `l` is `exp(-l / mL)`. With `mL = 1/ln(M)`, each layer holds about `1/M` of the one below, much like a skip list.
- **Parameters:** `M` limits links per node (`2M` on layer 0), trading memory for recall. `efConstruction` is the candidate list size while building. `efSearch` is the same at query time, trading speed for recall.

**Still open for me:** a deeper understanding of *why* greedy routing on these graphs works so well, especially in high dimensions.

## Files

| File | Contents |
|---|---|
| `HNSW.h` | `Node` and `HNSW` structs, binary save/load, declarations |
| `HNSW.cpp` | Layer search, neighbour selection, insertion, KNN query |
| `testmain.cpp` | Five-cluster classification experiment |
| `ClusterAnalysis.ipynb` | Parameter sweeps and plots against the theoretical curve |

Vectors are stored as columns of an Eigen matrix, distances are Euclidean, and `M = 20`, `efConstruction = 40` in the tests.

## Build and run

Needs a C++17 compiler and Eigen 3 (`libeigen3-dev` on Ubuntu). On GCC, first replace `std::expf` with `std::exp` in `testmain.cpp`.

```bash
mkdir -p build Store
g++ -O2 -std=c++17 testmain.cpp HNSW.cpp -o build/DB
./build/DB <n_per_cluster> <cluster_distance> <construction_noise> <test_noise> <K> [T]
./build/DB 100 10 1 1 5 T
```

`T` prints details. Without it the output is `accuracy average_confidence`.

## Experiment: five clusters

Cluster centres are at `(0,0)`, `(±d,0)` and `(0,±d)`. Points are `centre + a * (x1, x2)` with `x1, x2 ~ Uniform(-1,1)`, so each cluster fills a square of half-width `a`. During querying  a different noise can be used from construction noise.

A query is drawn from a random cluster and classified by a vote among its `K` neighbours. "Confidence" is the softmax of the vote counts, which is not a calibrated probability.

### Theoretical limit

When construction and test noise are both `a`, and there are very many points:

- If `a ≤ d/2`, the squares don't overlap, so accuracy is 1.
- If `a ≥ d/2`, a point covered by `m` squares can be classified correctly with probability `1/m`. Averaging this gives the area of the union divided by the total area of the five squares:

$$\text{accuracy} = \frac{4a^2 + 8ad}{20a^2} = 0.2 + 0.4\,\frac{d}{a}$$

When the stored clusters are tight and only the test noise `t ≥ d/2` is large, the classifier behaves like "nearest centre". A Monte Carlo simulation of that rule agrees with `0.2 + 0.4 d/t`.

The notebook plots measured accuracy against these curves.

## Recall against brute force

Cluster accuracy only needs *some* neighbour from the right cluster, so it can look good even when search is poor. Recall@10 checks whether the true 10 nearest neighbours are returned.

Setup: uniform random vectors in `[-1,1]^dim`, 200 queries, `M = 20`, `efConstruction = 40`.

| dim | N | Current code | `efSearch=10` | `efSearch=200` |
|---|---|---|---|---|
| 2 | 1,000 | 0.237 | 1.000 | 1.000 |
| 2 | 10,000 | 0.206 | 1.000 | 1.000 |
| 16 | 1,000 | 0.117 | 0.981 | 1.000 |
| 16 | 10,000 | 0.051 | 0.927 | 1.000 |
| 64 | 1,000 | 0.044 | 0.857 | 0.999 |
| 64 | 10,000 | 0.029 | 0.539 | 0.985 |


## Known issues

**Design and robustness**

- `KNN` has no separate `efSearch`; it should search with `max(efSearch, K)` and return the best `K`.
- Neighbour selection is the simple "closest M" version, not the paper's diversity heuristic.
- Node indices start at 1, so the caller must create a dummy column 0 in `vectors`.
- `testmain.cpp` checks `argc < 4` but reads `argv[5]`; the check should be `argc < 6`.
- If `Store/` is missing, save and load fail silently and the query then segfaults.
- Nodes are never freed (there is no destructor), and `load` does not validate the file.

## Next steps
- [ ] add a recall test
- [ ] Build an actual database with a text/image embedder and search it
- [ ] Optimise (contiguous neighbour storage, faster visited set, SIMD distances)
- [ ] Measure recall against latency on real embeddings
- [ ] Study navigable small worlds further