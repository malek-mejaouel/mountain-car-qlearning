# Report outline — MountainCar Q-Learning

## 1. Introduction
- Problem statement: continuous-state control without a model
- Why MountainCar: classic benchmark, sparse reward, requires momentum
- Paper being reproduced and its claims
- Contributions: implementation, multi-seed evaluation, original bins study

## 2. Literature Review
- Reinforcement learning and MDPs (Sutton & Barto background)
- Q-learning (Watkins 1989): convergence guarantees, tabular setting
- MountainCar as a benchmark: prior work, known convergence behavior
- The reference paper (IEEE MysuruCon 2022): method and reported results
- Critical gaps in the paper: single run, no confidence intervals, no bins study,
  qualitative comparison table, unexplained training times

## 3. Environment Description
- State space: (position ∈ [−1.2, 0.6], velocity ∈ [−0.07, 0.07])
- Action space: {0 push left, 1 no push, 2 push right}
- Reward: −1 per step; threshold −110; max 200 steps
- Why it is hard: engine too weak to climb directly, requires momentum
- Supporting file: results/random_baseline.csv (Phase 1)

## 4. Methodology
- Tabular Q-learning with equal-width discretization
- Bellman update formula and terminal-state handling
- Logarithmic decay schedules (ASSUMPTION — paper does not give formula)
- Epsilon-greedy selection with random tie-breaking
- Evaluation protocol: greedy policy, 100 fixed episodes, seeds 10 000–10 099

## 5. Implementation
- Repository structure and module responsibilities
- Key design decisions: Discretizer class, Q-table init (zeros = optimistic),
  isolated RNG per agent, frozen Config dataclass
- Reproducibility: env.reset(seed=config.seed + episode)
- Testing: 26 unit tests, what each tests

## 6. Experiments
- Baseline (5 seeds, 5 000 eps): results/baseline_eval.csv
- Hyperparameter study (Phase 8): results/hyperparam_summary.csv
  - alpha_min, gamma, eps_min, decay each varied independently
- Discretization study (Phase 9, original): results/bins_summary.csv
  - n_bins ∈ {8, 10, 15, 20, 30, 40, 60} at 5 000 eps
  - {30, 40, 60} also at 15 000 eps
  - Metrics: eval mean, success rate, convergence episode, visited fraction

## 7. Results and Discussion
- Learning curves: figures/baseline_curve.png
- Hyperparameter effects: figures/compare_alpha_min.png, etc.
- Discretization tradeoff: figures/compare_bins.png, figures/bins_tradeoff.png
- Policy heatmap: figures/policy_heatmap.png
- Final comparison vs paper: results/final_table.md
- Critical discussion of paper weaknesses (see Rules in tasks/phases.txt)

## 8. Conclusion
- Best configuration and performance vs paper's −108
- Key finding from bins study: optimal n_bins and why
- Limitations: tabular, no function approximation, coarse discretization
- Future work: DQN, non-uniform bins, continuous policy

## 9. References
- Watkins & Dayan (1992) — Q-learning
- Sutton & Barto (2018) — Reinforcement Learning
- IEEE MysuruCon 2022 paper
- Gymnasium documentation
