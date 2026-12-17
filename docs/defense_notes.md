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

---

## Phase 3 – Q-table and epsilon-greedy action selection

### Concept (plain language)

The Q-table is a 3-D numpy array `Q[pos_bin, vel_bin, action]` — one number per
(state, action) pair.  It stores the agent's current estimate of the expected
cumulative reward from that state if it takes that action and follows its policy
afterwards.  It is initialised to **zero**, which is *optimistic*: every true
return is negative (at least −200), so a fresh entry of 0 looks attractive and
encourages the agent to visit every (state, action) pair at least once.

**Epsilon-greedy selection**
- With probability ε → random action (**explore**)
- With probability 1−ε → `argmax Q[state]` (**exploit**)

As training proceeds ε is decayed so the agent gradually exploits rather than
explores.

### Why random tie-breaking matters

Before any update, every Q-row is `[0.0, 0.0, 0.0]`.  `numpy.argmax` always
resolves ties to the **lowest index** (action 0 = push left).  Without
tie-breaking the agent would never try actions 1 or 2 during the initial
exploration phase, heavily biasing learning.  `np.flatnonzero(values == max_val)`
collects all tied-maximum indices and `rng.choice(candidates)` picks one
uniformly.

### Q-table size

| n_bins | shape | entries |
|--------|-------|---------|
| 10 | 10×10×3 | 300 |
| 20 | 20×20×3 | 1 200 |
| 40 | 40×40×3 | 4 800 |

All fit in kilobytes — this is why tabular Q-learning trains in seconds.

### Code walkthrough (`src/agent.py`)

| Element | Why |
|---|---|
| `np.zeros((n, n, n_actions))` | Optimistic init — 0 > any real return, so unexplored states always look worth trying |
| `np.random.default_rng(seed)` | Isolated RNG — independent of numpy global state, deterministic per seed |
| `self.rng.random() < epsilon` | Single float draw decides explore vs exploit |
| `np.flatnonzero(values == np.max(values))` | Collects all tied-max indices |
| `self.rng.choice(candidates)` | Uniform draw among tied actions |

### Commands to run

```
python -m pytest tests/test_agent.py -v
```

To run the full suite (Phases 2 + 3 together):
```
python -m pytest tests/ -v
```

### Expected output

```
tests/test_agent.py::test_q_table_shape                    PASSED
tests/test_agent.py::test_q_table_initial_zeros            PASSED
tests/test_agent.py::test_epsilon_zero_returns_argmax      PASSED
tests/test_agent.py::test_epsilon_one_all_actions_seen     PASSED
tests/test_agent.py::test_tiebreak_greedy_all_zero         PASSED
tests/test_agent.py::test_same_seed_same_sequence          PASSED

6 passed in ~0.2 s   (15 passed total with Phase 2 tests)
```

### What I must understand for the defense

- **What Q(s,a) represents.** Expected total reward from state s, taking action a,
  then following the current policy.  At the start (all zeros) the agent has no
  knowledge.  Over training, entries converge toward true values.
- **Why epsilon-greedy and not pure greedy?** A purely greedy agent stops exploring
  the moment one action looks slightly better, potentially missing much better paths
  that need multiple steps to discover (like building momentum in MountainCar).
- **Why decay epsilon?** Early: explore freely to discover the flag.  Late: exploit
  the learned policy.  Too fast → agent never learns enough.  Too slow → agent keeps
  making random moves instead of converging.
- **The tie-breaking bug.** A very common mistake in tabular Q-learning implementations.
  The all-zero init plus a deterministic argmax silently breaks exploration — the agent
  perpetually tries only action 0.  Every Q-implementation must randomise ties.

---

## Phase 4 – Training loop and decay schedules

### What I must understand for the defense

- **Bellman update (know the formula).** `Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))`.
  The term in brackets is the TD error: how wrong the current estimate is relative to the
  bootstrapped target `r + gamma * max Q(s')`.
- **Why only `terminated` stops bootstrapping.**  When the episode ends by time-out
  (`truncated`), there is a true next state — the agent just ran out of budget.  Using
  `terminated=False` in that case keeps the Bellman target well-defined and avoids
  systematically underestimating terminal-adjacent Q-values.
- **The decay schedule (ASSUMPTION label required).** The paper mentions a decay rate
  but not the formula.  We use `max(floor, min(1.0, 1.0 - log10((ep+1)/decay)))`.
  With `decay=100` the value is 1.0 for episodes 0–98, then declines, reaching `eps_min`
  around episode 999.  This must be labelled as an assumption in the report.
- **Same decay for alpha and epsilon.** Both use the identical schedule. This simplifies
  the design and ties two hyperparameters to one `decay` knob.
- **Reproducibility via per-episode seed.** `env.reset(seed=config.seed + episode)` gives
  each episode the same initial condition regardless of run order, so results are exactly
  reproducible.

---

## Phase 5 – Evaluation

### What I must understand for the defense

- **Why a separate evaluation pass?**  Training rewards are noisy (high epsilon, changing
  Q-values).  A held-out greedy pass (epsilon=0, no Q-updates) measures the final policy
  without that noise.
- **Seed separation.** Training uses `seed + episode` (small integers); evaluation uses
  `seed_offset + i` (10 000+).  This ensures the 100 evaluation episodes never overlap
  with training episodes, so the agent cannot have "memorised" those initial positions.
- **success_rate = terminated / 100.**  Only a `terminated` flag (position >= 0.5) counts
  as a success.  `truncated` (200 steps) is failure.
- **mean_steps_on_success.**  Average episode length among successful episodes only.
  A well-trained agent reaches the flag in about 110 steps, hence the -110 threshold.

---

## Phase 6 – End-to-end pipeline

### What I must understand for the defense

- **What `run()` returns.** `train_rewards` (all training episodes), `eval` (the 100-episode
  greedy summary), `train_seconds`, `visited_fraction`, `q_checksum`.
- **visited_fraction.** `count_nonzero(Q) / Q.size`.  A cell stays zero only if that
  (state, action) pair was never updated.  Low fraction → the agent mostly stayed in a
  small region of state space.
- **q_checksum.** `sum(Q)`.  Used in reproducibility tests to verify that two runs with
  different seeds genuinely diverge (without shipping the whole Q-array).
- **Why env.close()?**  Gymnasium environments hold file handles and display resources.
  Closing after each pipeline run prevents leaks when running hundreds of seeds.

---

## Phase 7 – Multi-seed experiments and CSV persistence

### What I must understand for the defense

- **Why multiple seeds?**  Q-learning is stochastic; a single run could be unusually good
  or bad.  Running 5 seeds gives a mean ± std that shows how reliable the result is.
- **Resume-safety.**  `_load_done()` reads completed `(tag, seed)` pairs from the eval CSV
  before starting.  Any seed already present is skipped, so an interrupted run can be
  restarted without duplicating data.
- **TUNING_SEEDS vs FINAL_SEEDS.**  Seeds 0–4 are used throughout Phase 8 and 9 to pick
  the best config.  Seeds 100–109 are held out and only used in Phase 11.  Keeping them
  separate prevents the final evaluation from being contaminated by choices made while
  looking at TUNING_SEEDS results.
- **CSV schema.** Each row in `*_train.csv` is one (tag, seed, episode, reward) record.
  `*_eval.csv` has one row per seed with aggregated eval statistics.  Both include all
  Config fields so any row is self-describing.

---

## Phase 8 – Hyperparameter study

### What I must understand for the defense

- **OVAT design (one variable at a time).**  We vary one hyperparameter across its grid
  while holding all others at the Config() default.  Simple and cheap; not a full factorial
  search.  Limitation: cannot detect interactions between parameters.
- **Parameters and their roles.**
  - `alpha_min`: floor of the learning rate.  Too high → noisy updates, never converges.
    Too low → barely learns from later experience.
  - `gamma`: discount factor.  Close to 1 → values distant future rewards; close to 0 →
    myopic.  MountainCar needs high gamma because the reward is sparse and reaching the
    flag takes many steps.
  - `eps_min`: minimum exploration rate.  A small positive value keeps the policy slightly
    stochastic so the agent can recover from bad states.
  - `decay`: controls the episode at which epsilon/alpha start declining.  Too fast (small
    decay) → agent exploits before it has learned anything.
- **Baseline aliasing.**  The default Config() value for each parameter (e.g. alpha_min=0.1)
  is already run as the "baseline" experiment.  `_alias_baseline()` copies those CSV rows
  under the hyperparameter tag so we don't re-run 5 × 5 000 episodes needlessly.

---

## Phase 9 – Discretization study (original contribution)

### What I must understand for the defense

- **What we vary.**  `n_bins` ∈ {8, 10, 15, 20, 30, 40, 60}, holding all hyperparameters
  at defaults.  For 30/40/60 we also run 15 000 episodes to test whether more time
  compensates for the sparser coverage.
- **The aliasing vs sparse-coverage tradeoff.**
  - Too few bins (e.g. 8): many physically different states map to the same bin; the agent
    cannot distinguish them and cannot learn a precise policy.
  - Too many bins (e.g. 60): 60×60×3 = 10 800 entries, most never visited in 5 000 episodes.
    Q-values stay near zero for most of the table; `visited_fraction` drops sharply.
- **convergence_episode.**  First episode i where the 100-episode moving average of training
  reward reaches −110.  `convergence_seeds` ("3/5") shows how consistently the agent
  converges — a bin count where only 2/5 seeds converge is not reliably good.
- **Why this is the original contribution.**  The paper uses n_bins=12 without exploring
  alternatives.  Systematically scanning n_bins and reporting the aliasing/sparsity
  tradeoff is new analysis not found in the reference paper.

---

## Phase 10 – Plots

### What I must understand for the defense

- **100-episode moving average.**  Raw episode rewards are noisy.  A rolling mean of the
  last 100 episodes smooths out variance and shows the learning trend clearly.
- **policy_heatmap.**  X-axis = position bin centers, Y-axis = velocity bin centers.
  Color = greedy action (0=left, 1=none, 2=right).  A well-trained agent should show a
  clear pattern: push left when velocity is negative (build momentum left), push right
  when velocity is positive (commit to right hill).
- **visit_heatmap.**  Log-scale visit counts (log(1+visits)) because the agent spends
  orders-of-magnitude more time near the bottom of the valley than near the flag.
  Linear scale would render most cells invisibly small.
- **Matplotlib Agg backend.**  `matplotlib.use("Agg")` forces headless rendering — no
  display is needed or opened.  Required in headless environments (CI, servers).
- **Figures use BEST_CONFIG.**  After Phase 11, heatmaps use the BEST_CONFIG chosen from
  Phase 8/9, so the visualised policy matches the best-performing hyperparameters.

---

## Phase 11 – Final evaluation

### What I must understand for the defense

- **Why held-out seeds?**  Seeds 0–4 influenced our choice of hyperparameters and n_bins.
  Reporting numbers from those seeds would overfit to the tuning set.  Seeds 100–109 were
  never seen before, so their results are an honest estimate of generalisation.
- **What we compare.**
  - Our best config: chosen from Phase 8/9 results (10 seeds, mean ± std, convergence rate).
  - Paper-like config: alpha_min=0.008, n_bins=12, matching Section III of the reference.
  - Paper (single run): reported value of −108 from one run.
- **How to discuss the paper comparison.**  The paper reports a single run; we report a
  mean over 10 seeds with a standard deviation.  Our number may differ from −108 because:
  (1) the exact schedule formula is an assumption; (2) our n_bins and alpha may differ;
  (3) one run is not statistically representative.
- **Conv. seeds column.**  "7/10" means 7 of the 10 seeds reached the −110 moving average
  threshold during training.  Seeds that never converge pull the mean down — this column
  explains why a good eval_mean coexists with high variance.

## Convergence metric (added after Phase 9)

- **Two definitions are reported.** (1) First episode where the 100-episode moving average of training
  reward reaches -110. (2) "Reliable success": first episode where at least 90% of the last 100 training
  episodes reached the flag.
- **Why two.** No configuration reaches -110 *during training* (exploration and the decaying learning
  rate keep training scores below evaluation scores), so definition (1) gives "0/5" everywhere and
  says nothing. Definition (2) measures *when the agent learned to solve the task reliably*, and
  matches the success-rate metric. Both are reported, so nothing is hidden.
- **How success is read.** From training reward: > -200 means the episode terminated before the limit.
  Reaching the flag on exactly step 200 also scores -200 and counts as a failure, so the measure is
  slightly conservative.
- **Sanity check.** `bins_20` and `bins_20_long` give the same reliable-success episode: same seed, same
  schedule, so the first 5000 episodes are identical. The longer run only adds episodes after them.
- **Training vs evaluation gap.** `bins_8` reaches 90% training success on 1/5 seeds but scores 0% in
  greedy evaluation. With coarse bins, the greedy policy can loop forever inside an aliased state;
  during training, the small exploration rate randomly breaks those loops.
