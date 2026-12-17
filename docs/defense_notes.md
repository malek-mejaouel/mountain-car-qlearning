# What I must understand for the defense

## Phase 1 – Environment and random baseline

- **MDP view.** State = (position, velocity), continuous. Actions = {0 left, 1 none, 2 right}.
  Reward = -1 every step, so the return is minus the number of steps taken. Higher (closer to 0) is better.
- **Why it is hard.** The engine is too weak to drive straight up the right hill. The car must
  rock back and forth to build momentum. A random policy almost never does this, so the reward
  signal is *sparse*: every step looks the same (-1) until the flag is reached.
- **Episode end.** `terminated` = reached the flag (position >= 0.5). `truncated` = 200-step limit.
  Only `terminated` is success. A score of -200 means failure.
- **Solved threshold.** `reward_threshold = -110`, i.e. reaching the flag in about 110 steps on average.
- **Baseline.** The random policy gives the floor that any learning must beat (expected about -200, 0% success).
- **Reproducibility.** Episode i is reset with `seed + i`; actions come from `np.random.default_rng(seed)`.
  Same seed means the same numbers.

---

## Phase 2 – State discretization

### Concept (plain language)

Q-learning stores a table Q[s, a] — one row per state, one column per action.
That requires a **finite** set of states, but MountainCar's state is a continuous
pair (position, velocity).  Discretization solves this by dividing each dimension
into n_bins equal-width intervals and replacing any observation with the index of
the bin it falls into.  With n_bins = 20 we get 20 × 20 = 400 discrete states,
which is small enough for a lookup table but fine-grained enough to capture useful
structure.

### The formula (know this cold)

```
bin_width[dim]  = (high[dim] − low[dim]) / n_bins
bin_index[dim]  = clip( floor( (obs[dim] − low[dim]) / bin_width[dim] ),
                        0, n_bins − 1 )
```

The clip is essential: `floor` of the **upper bound** gives exactly `n_bins`
(out-of-range), so we clip it down to `n_bins − 1`.  Values slightly outside
`[low, high]` (numerical noise) are safely clamped rather than raising an error.

### Why read bounds from env.observation_space?

The bounds `[-1.2, 0.6]` and `[-0.07, 0.07]` are verified facts from Phase 1,
but hardcoding them couples the discretizer to this one environment.
Reading `env.observation_space.low / high` keeps the class reusable and testable
independently of hardcoded constants.

### What `bin_centers()` is for

Each bin has a center value in real units.  Phase 10 uses these to label the
x/y axes of the policy heatmap so the reader sees positions like `-0.75 m`
instead of bin indices.

### Code walkthrough (`src/discretize.py`)

| Element | Why it exists |
|---|---|
| `self._scale = n_bins / (high − low)` | Precomputed `1 / bin_width` per dimension; avoids a division on every call |
| `np.floor(...).astype(int)` | Converts the fractional position within the bin to the bin's integer index |
| `np.clip(..., 0, n_bins-1)` | Guards against the upper-bound edge case and any out-of-range noise |
| `int(clipped[0]), int(clipped[1])` | Returns plain Python `int`, not `numpy.int64`, so callers can use the tuple directly as a dict key or array index |
| `bin_centers()` | Returns shape `(2, n_bins)`: row 0 = position bin centers, row 1 = velocity bin centers |

### Commands to run

Install pytest first (once):
```
pip install pytest
```

Then from the repository root:
```
python -m pytest tests/test_discretize.py -v
```

### Expected output

```
tests/test_discretize.py::test_lower_bound_maps_to_zero PASSED
tests/test_discretize.py::test_upper_bound_maps_to_n_bins_minus_1 PASSED
tests/test_discretize.py::test_clip_below_lower_bound PASSED
tests/test_discretize.py::test_clip_above_upper_bound PASSED
tests/test_discretize.py::test_mid_range_hand_computed PASSED
tests/test_discretize.py::test_random_obs_indices_in_range[10] PASSED
tests/test_discretize.py::test_random_obs_indices_in_range[20] PASSED
tests/test_discretize.py::test_random_obs_indices_in_range[40] PASSED
tests/test_discretize.py::test_output_is_tuple_of_python_ints PASSED

9 passed in ~1 s
```

### What I must understand for the defense

- **Why discretize at all?** Q-learning cannot work on a continuous state space without it —
  you cannot index a lookup table with a float.
- **Why equal-width bins?** Simple, uniform coverage; no prior knowledge needed about which
  regions matter most.  The paper uses this; we will study whether more bins always help.
- **Upper-bound clip.** `floor(n_bins) = n_bins` is off by one — the most common bug in
  discretizers.  The clip turns it into `n_bins − 1`.
- **n_bins tradeoff.** Too few bins → many states look identical (aliasing); too many bins →
  the agent rarely visits each state, so Q-values stay near zero (sparse coverage).
  Studying this tradeoff is our original contribution (Phase 9).
