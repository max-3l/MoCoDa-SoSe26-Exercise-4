# Apartment Viewer: Spatial & High-Dimensional Search Engine

Welcome to the course project for **Management of Complex Data Types (SoSe 2026)**. In this project, you will build the core algorithmic components of a spatial, semantic and time series search engine for apartment listings in Berlin.

## Project Overview

You are provided with a full-stack web application (frontend and backend) designed to visualize and filter synthetically generated apartment offers. Each apartment listing features structured metadata, semantic descriptions, and complex spatial geometries.

The spatial objects fall into three categories:

1. **Points**: Concrete addresses, represented by a point at the center of the associated building.
2. **(Multi)LineStrings**: Street-level addresses where the exact house number is unknown.
3. **(Multi)Polygons**: District-level approximations when only the postal code (PLZ) is provided.

Additionally, the dataset includes complex isochrone polygons that describe areas reachable within a 2-minute walk from various train stations in Berlin. Because of the complexity of these shapes, a concave hull approximation has been applied to decrease vertex count and improve rendering performance.

Through a lightweight vanilla JavaScript frontend and a Python based backend, the system allows users to view, filter, and query these apartments. In the base state, naive brute-force algorithms execute these queries, which scales poorly. Over the course of four main exercises, you will systematically replace these naive implementations with efficient, scalable index structures. moving from traditional spatial indices, over advanced high-dimensional vector search, to time series index structures.

## Initial Setup

This project was tested to work with `uv` and `Python 3.13`. However, you can use any package manager or virtual environment as long as you install all dependencies stated in `pyproject.toml`.

For ease of use, we strongly recommend `uv`. If you have not done so, first set up `uv` as described in the [official documentation](https://docs.astral.sh/uv/getting-started/installation/).

Create a virtual environment and synchronize the dependencies:

```bash
uv venv
uv sync
```

Unzip the provided `data.zip` into a directory called `data/`.

```bash
unzip data.zip
```

You can now run the application with:

```bash
uv run python -m backend.app.main
```

The backend starts at [`http://127.0.0.1:5001`](http://127.0.0.1:5001). Visit the home page and click on _View Map_ to look at the apartments, or directly navigate to [`http://127.0.0.1:5001/map`](http://127.0.0.1:5001/map).

### Running the Tests

To verify your implementations, a suite of unit tests is provided in the `tests/` directory.

You can run all tests at once using the built-in `unittest` module:

```bash
uv run python -m unittest discover tests
```

Alternatively, you can run the tests for a specific exercise by executing its corresponding test file. For example, to run the tests for Exercise 1:

```bash
uv run python tests/test_ex1_rtree.py
```

---

## Exercise 1: Efficient Apartment Access

The functionality of filtering apartments by selecting train stations is rather slow without specialized indices. Currently, activating the spatial index switch in the frontend has no effect. Your first task is to implement a working R-Tree to optimize spatial intersections.

A skeletal class for your R-Tree implementation is provided in `backend/indices/spatial/rtree.py`. Your implementation should follow the structural principles described in [the original R-Tree paper by Guttman (1984)](https://doi.org/10.1145/971697.602266). Additionally, for efficient initial construction of the R-Tree, implement the Sort-Tile-Recursive (STR) bulk loading algorithm as described in your [reading material](https://moodle.hpi.de/mod/resource/view.php?id=38322).

### Required Methods

- `RTree.insert(self, point: IndexableSpatialObject)`: Insert a geometry into the tree.
- `RTree.delete(self, point: IndexableSpatialObject)`: Delete a geometry from the tree.
- `RTree.bulk_load(self, points: List[IndexableSpatialObject])`: Use the STR algorithm to construct a well-formed R-Tree from a batch of objects.

For a streamlined implementation, strongly adhere to the pre-defined method signatures for internal tree adjustments:

- `RTree._choose_leaf` - Select appropriate leaf node for insertion
- `RTree._split_node` - Split an overflowing node
- `RTree._adjust_tree` - Update nodes to fulfill requirements and update MBRs
- `RTree._find_leaf` - Locate the leaf containing a geometry
- `RTree._condense_tree` - Handle underflowing nodes after deletion

**Technical Specifications:**

- **Minimum Fill Rate:** Ensure nodes maintain a minimum fill rate of `node_capacity // 2`, as is standard for R-Trees.
- **Geometries:** Inspect `backend/data/ndShapes.py` for geometric models. The `IndexableSpatialObject` base class is crucial. The most important method is `IndexableSpatialObject.intersects()`, and each object exposes its Minimum Bounding Rectangle via the `IndexableSpatialObject.mbr` property.
- **Heuristics:** Utilize `MBR.enlarged_area_with()` to compute insertion penalties when traversing the tree.

_Note: Only modify `backend/indices/spatial/rtree.py`. Correctness will be verified via `uv run python tests/test_ex1_rtree.py` and checking your code by hand._

**Submission:** Upload `backend/indices/spatial/rtree.py` to Moodle.

---

## Exercise 2: Efficient Spatial Join

With a functional R-Tree from Exercise 1, you will now utilize it to perform advanced multi-tree operations. The goal is to efficiently generate intersection statistics between `Streets` (LineStrings) and `Concrete Addresses` (Points).

A new switch is available in the frontend that draws street lines with a thickness corresponding to the number of individual apartments located on that street.

Your task is to implement the **synchronized tree traversal algorithm** (also known as tree-matching) to perform an efficient spatial join across two independently constructed R-Trees. Use the intersects predicate as the join condition.

You can run the tests of the join only with:

```bash
uv run python -m unittest tests.test_ex2_join_nn.TestExercise2Join
```

### Required Implementation

- `indexed_spatial_join_synchronized_tree_traversal` located in `backend/filter/spatial/join.py`.

### Additional Implementation

for the next exercise, the R-Trees will need to be extended with a nearest neighbor search operator. This exercise should not take too long to implement. It is advised to use spare time to start implementing the nearest neighbor search.

Use **single pass algorithm** to find the nearest neighbor. You do **not** need to implement a **k**-Nearest Neighbor search. It is enough to implement k=1 and to implement the distance between **MBR** of objects stored in the index a N-Dimensional **point**. 

The MBR also implements min and max distance to an `NDPoint` now.

**Submission:** Upload `backend/filter/spatial/join.py` to Moodle.

---

## Exercise 3: High-Dimensional Index Structures

Modern real estate search relies heavily on semantic descriptions rather than pure spatial coordinates. By transforming apartment descriptions into dense vector embeddings, we can measure textual similarity using spatial proximity in a high-dimensional space. However, standard k-NN computations scale linearly, making brute-force search prohibitively slow for large datasets.

In this exercise, you will implement index structures tailored for Approximate Nearest Neighbor (ANN) search over these high-dimensional embeddings (for this exercise, we only retrieve `k=1`).

### Required Implementations

You will implement three distinguished index structures. Two of them are wrappers for your R-Tree implementation, while one is a specialized ANN index structure. All indices need to implement the same interface.

**Index.bulk_load(<np.ndarray>)**: load a `k*d` matrix of `k` vectors with dimensionality `d`. Overwrite all currently saved vectors.  
**Index.query(<np.ndarray>) -> int**: Run query and return the index of the nearest neighbor in the bulk loaded array matrix.

Implement the following indexes:

1. **R-Tree with Full Dimensionality**
   - Extend your Exercise 1 R-Tree to support Nearest Neighbor queries.
   - Use the `NDPoint` class from `backend/data/models.py` to handle high-dimensional vectors as spatial points.
   - Implement `RTreeVectorIndexFullDimensionality` in `backend/indices/multidim/rtreeMultiDim.py`.
   - Instantiate an R-Tree in the index.

2. **R-Tree with Dimensionality Reduction**
   - R-Trees notoriously suffer from the _Curse of Dimensionality_ creating bad partitions of the high dimensional space. As a naive way to mitigate this, implement a dimensionality reduction technique during the `bulk_load` phase before placing points in the tree.
   - Apply the exact same reduction transformation to incoming query vectors.
   - Implement `RTreeVectorIndexReducedDimensionality` in `backend/indices/multidim/rtreeMultiDim.py`.
   - Instantiate an R-Tree in the index and use PCA as dimensionality reduction technique.

3. **Locality-Sensitive Hashing (LSH)**
   - Implement an LSH-based indexing scheme, one of the foundational techniques for ANN.
   - Use random hyperplanes for hash functions and use cosine similarity as a measure of "distance".
   - During retrieval, map the query vector into its corresponding buckets and perform a localized dense search on the collision candidates.
   - Implement this in `backend/indices/multidim/lsh.py`.

### Testing

As usual, you can run the tests to help you debug. Remember, that the tests for the nearest neighbor search is located in the test suite for exercise 2.

**Submission:** Upload `backend/indices/multidim/lsh.py`, `backend/indices/multidim/rtreeMultiDim.py`, and `backend/indices/spatial/rtree.py` to Moodle.

---

## Exercise 4: Spatiotemporal Indices

We now want to analyze which apartments are contaminated with high airplane noise levels. For that, you are provided with an additional datasource which is automatically loaded when starting the application. The datasource are timed airplane positions, and approximated noise level in dB at an approximated extend. The noise level and extend are anti-proportional and related to the flight height of the airplane. The airplane traces are filtered to only include points that are laying within the Berlin area. The data collection is from the first week of November 2025 (01.11.2025 - 07.11.2025).

Each airplane position only exists for a limited window of time. It is inserted at some timestamp and removed again once a newer position for the same aircraft arrives (or shortly after, if it was the aircraft's last recorded position). To reduce the number of timestamps, the data has been quantized to 1 minute bins. Only the most central data point per flight and bin is kept.

The exercise is split into two parts. First, you will implement an historical R-Tree. In the next session, you will implement queries and also compare against libraries.

### Part 1: The Historical R-Tree (HR-Tree)

An HR-Tree ("Historical R-Tree") is an R-Tree that keeps every past version of itself around: instead of one tree that is mutated in place, every insert/delete at a new timestep produces a new *version* of the tree, while old versions remain fully queryable exactly as they were. Naively, that would mean copying the whole tree on every single change. Instead, the HR-Tree uses **copy-on-write**. A version only copies the handful of nodes that actually change (the path from the root to the modified leaf), and shares every other node by reference with the previous version. This keeps both the memory footprint and the update cost proportional to the size of the *change*, not the size of the whole tree.

You are given a starting point in `backend/indices/spatiotemporal/hrtree.py`. It is your Exercise 1 R-Tree with `Node`/`RTree` renamed to `HRNode`/`HRTree`, plus one structural addition. Every `HRNode` carries an `insertion_time` marking which version created it, and `HRTree` is constructed with a `current_timestep`. Everything you already built in Exercise 1 (STR bulk loading, splitting, condensing, intersection queries, nearest-neighbor search, ...) is given to you again, unchanged, and does not need to be touched. What's missing is the historical part: making `HRTree` version-aware, and building the `HRTreeIndex` wrapper that manages a whole family of versions.

One minor change is that condense tree is not the simplified version where all spatial objects of a subtree are reinserted. Now, the reinsertion of subtrees via deletion of intermediate nodes is level aware.

#### Required Methods

**`HRTree`**
- `HRTree._choose_leaf`: in addition to the Exercise 1 enlargement-based leaf selection (already given), **copy-on-write** any node on the path, including the root, whose `insertion_time` is older than `self.current_timestep`. Rewire whatever pointed at it (`self.root`, or the parent's `children` list) to the fresh copy before descending further.
- `HRTree.delete`: apply the same **copy-on-write** rule along the entire path returned by `_find_leaf` (given) before removing the point and condensing, so that deleting from the current version never mutates a node an older version still references.

**`HRTreeIndex`**
- `HRTreeIndex.bulk_load(self, points: List[IndexableSpatioTemporalObject])`: group the points by `insertion_time` and `deletion_time`, and build one `HRTree` version per distinct timestamp, in increasing order. Each new version should start from the *previous* version's `.root` (not a deep copy) and then call `HRTree.insert`/`HRTree.delete` for whatever happens at that timestep. It's exactly this insert/delete that triggers the copy-on-write behavior above.
- `HRTreeIndex.temporal_query`, `HRTreeIndex.temporal_interval_query`, `HRTreeIndex.spatio_temporal_query`, `HRTreeIndex.spatio_temporal_interval_query`, `HRTreeIndex.spatial_query`: look up the relevant version(s) in `self.trees` and delegate to that version's `intersection_query`/`all_points`.

**Technical Specifications:**

- A node whose `insertion_time` already equals `self.current_timestep` was already copied earlier in the same operation (or created fresh this step) and can be mutated directly. Only nodes from *older* versions need copying.
- Copying a node only requires a shallow copy of its `children` list. The child subtrees themselves must remain the exact same objects, shared across versions. The test suite checks this directly (by node identity/hash), not just that the query results are correct.
- A point's `insertion_time` is inclusive (it exists starting at that timestep) and its `deletion_time` is exclusive (it no longer exists from that timestep on). `deletion_time` may be `None`, meaning the point is never deleted.

`tests/test_ex4_hrtree.py` is split the same way: `TestHRTreeCore` exercises a single `HRTree` version and should already pass against the given starting point; `TestHRTreeIndex` exercises the versioning behavior above and is what you need to make pass.

```bash
uv run python tests/test_ex4_hrtree.py
```

**Submission:** Upload `backend/indices/spatiotemporal/hrtree.py` to Moodle.

---

### Part 2: Querying the Spatiotemporal Indices

With a working HR-Tree, plus two more spatiotemporal indices described below, you will implement the actual noise analysis. 

All spatiotemporal indices in this exercise (`HRTreeIndex`, `MVRTreeIndex`, `RTree3DIndex`) implement the same small interface, `SpatioTemporalIndex` in `backend/indices/spatiotemporal/interface.py`. Read it first, it defines exactly the five methods `temporal_query`, `temporal_interval_query`, `spatio_temporal_query`, `spatio_temporal_interval_query`, and `spatial_query` that every index below exposes, and is given to you unchanged. Your query code in `backend/queries/spatiotemporal/queries.py` should only ever talk to an index through this interface, never to a concrete implementation, so the exact same query functions run against all three.

#### Accessing the metadata

Every object returned by any of these queries is an `IndexableSpatioTemporalObject` (see `backend/data/ndShapes.py`). Besides its geometry, it carries:

- `.insertion_time` / `.deletion_time`: the validity window described above: $[\text{insertion time}, \text{deletion time})$
- `.extras`: a plain `dict` of domain metadata. For the flight dataset, `.extras['peak_noise_db']` holds the approximate peak noise level **in dB** for that airplane position (set in `load_spatio_temporal_data()` in `backend/data/data.py`, have a look there if you want to see exactly what's attached to each point). dB is a logarithmic scale, so averaging several `peak_noise_db` readings is **not** a plain arithmetic mean of the dB values: convert each reading to a linear power scale (`10 ** (db / 10)`), average that, and convert the result back to dB (`10 * log10(...)`). See the `avg_noise` docstring in `queries.py` for the exact formula. The result of `avg_noise` must still be reported in **dB**.

To find out what time range is actually loaded (so you can pick sensible timesteps/intervals while testing), check the `/status` endpoint. Tt reports `flight_data_min_time`, `flight_data_max_time`, `flight_bin_seconds`, and a `flight_default_timestep` (the bin-aligned midpoint of the range). The same values are available in-memory as `data.flight_data_min_time`/`data.flight_data_max_time` (see `backend/data/data.py`). Timestamps throughout are Unix epoch seconds, binned to 60-second buckets (`BIN_SECONDS` in `queries.py`).

#### Required Implementations

You will implement three pieces:

1. **The noise queries** in `backend/queries/spatiotemporal/queries.py`:
  - `avg_noise(points)`: average the `peak_noise_db` metadata across a list of points, ignoring points that don't carryit,  returning `None` if none do.
  - `noise_at_apartment_timestep` / `noise_at_apartment_interval` (Q1/Q2): average noise overlapping a given apartment geometry, at a timestep orover  an interval, these are spatio-temporal queries.
  - `noise_city_timestep` / `noise_city_interval` (Q3/Q4): average noise across *all* active aircraft, at a timestep or over an interval, these are purely temporal queries, no geometry involved.

  Each of the four should be a thin wrapper: call the appropriate `SpatioTemporalIndex` method to retrieve the relevant points, then reduce them with `avg_noise`.

2. **The 3D-R-Tree**, `RTree3DIndex` in `backend/indices/spatiotemporal/rtree3d.py`, is given to you **complete**. You don't implement it, but you should understand how it works, since it reuses your own Exercise 1 R-Tree: each spatiotemporal object is wrapped (`Wrapped3DObject`) into a 3-dimensional box, where the third dimension is time, `[insertion_time, deletion_time)`, instead of building a dedicated time-aware tree, time just becomes a third spatial axis your existing R-Tree already knows how to index and intersect against. A "point in time" query becomes a query box that is infinitely thin in time. A "for all time" query (`spatial_query`) becomes a query box that is infinite in time. Reading this file is a good way to build intuition before tackling the MVR-Tree below.

3. **The MVR-Tree caller**, `MVRTreeIndex` in `backend/indices/spatiotemporal/mvrtree.py`: a from-scratch wrapper around a *native* multi-version R-tree implementation, described in detail next.

#### How **libspatialindex** is used

Unlike the HR-Tree and the 3D-R-Tree, the MVR-Tree is not something you build on top of your own R-Tree. It's a genuinely different data structure (a true multi-version R-tree with its own on-disk/in-memory node format), and here we use the reference implementation from [libspatialindex](https://libspatialindex.org/) rather than asking you to build one from scratch.

The library's C++ source is vendored as a git submodule at `native/mvrtree/vendor/libspatialindex` (see `.gitmodules`). Make sure it's checked out before syncing with `git submodule update --init --recursive`. Otherwise, the build below has no sources to compile.

It's wrapped by a small, purpose-built pybind11 extension in `native/mvrtree/src/bindings.cc`, which exposes only what this exercise needs.

`native/mvrtree` is registered as a `uv` workspace member (`pyproject.toml`), so `uv sync` builds it automatically into an importable module named `_mvrtree`. Expect the first sync to take noticeably longer than a pure-Python one while it compiles `libspatialindex` and the bindings.

`_mvrtree` exposes a single class, `_mvrtree.MVRTreeHandle(dimension, capacity)`, with three methods: `.insert(id, low, high, t)`, `.remove(id, low, high, t)`, and `.intersects(low, high, t_start, t_end) -> list[int]`. **Read their exact docstrings before implementing `mvrtree.py`**, e.g. `help(_mvrtree.MVRTreeHandle.insert)` at a Python prompt (or see the `.def(...)` calls in `bindings.cc`). Pay particular attention to:

- For each of `insert` and `remove`, work out whether the `t` you pass in is itself included in the resulting validity window, and compare that to this exercise's insertion-inclusive / deletion-exclusive convention (see above). They are not symmetric in the same way our convention is. One of the two already lines up with what we want, the other doesn't, and you'll need to compensate for the mismatch when computing the `t` you actually pass to that one.
- The tree requires every `insert`/`remove` call, across *every* object, to be applied in non-decreasing time order. Building one flattened, globally time-sorted list of events across all points (rather than looping insert-then-delete per object) is the way to satisfy this.
- You'll need to keep your own mapping from the integer `id`s `_mvrtree` deals in back to the actual point objects, since `.intersects()` only returns ids.

```bash
uv run python tests/test_ex4_mvrtree_rtree3d.py
```

**Submission:** Upload `backend/queries/spatiotemporal/queries.py` and `backend/indices/spatiotemporal/mvrtree.py` to Moodle.

#### What you'll see in the frontend

Clicking an apartment on the map opens a **Noise Analysis** panel in the bottom-left corner. It has three sliders: a single timestep (for Q1/Q3) and an interval start/end (for Q2/Q4), pre-filled from the `/status` endpoint's flight data range, and a **Run Queries** button. Once your implementations are in place, pressing it calls `/apartments/<id>/noise-query` and renders a comparison table: one row per available index (**HR-Tree**, **MVR-Tree (libspatialindex)**, **R-Tree (time as 3rd dim)**, and a **Naive Brute Force** baseline for reference), with columns for each of Q1-Q4's resulting average noise level (dB) and the query's wall-clock time (ms). This is the same side-by-side index comparison style used for the R-Tree switch in Exercise 1 and the embedding indices in Exercise 3. It lets you sanity-check that all three spatiotemporal indices agree with each other (and with brute force) while being dramatically faster on the larger interval queries.
