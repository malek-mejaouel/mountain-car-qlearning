# Slides outline — MountainCar Q-Learning (~12 slides)

## Slide 1 — Title
- Project title, name, course, date
- One-line summary: "Tabular Q-learning with state discretization on MountainCar-v0"

## Slide 2 — Problem and objectives
- MountainCar: car stuck in valley, engine too weak to climb directly
- Must learn to rock back and forth to build momentum (non-obvious strategy)
- Objective: implement and study tabular Q-learning; replicate and critique the 2022 paper

## Slide 3 — Related work and paper
- Q-learning (Watkins 1989): convergence guarantee, off-policy, tabular
- Reference paper: IEEE MysuruCon 2022, tabular Q-learning on MountainCar
- Paper claims: −108 average reward with specific hyperparameters
- Paper weaknesses: 1 run only, no CI, no bins study, qualitative table

## Slide 4 — Environment
- Diagram: position × velocity space, goal at position ≥ 0.5
- Reward: −1 per step, max 200 steps → score in [−200, −1]
- Gymnasium API: step() returns (obs, reward, terminated, truncated, info)
- Why terminated ≠ truncated matters for learning

## Slide 5 — Methodology: discretization
- Continuous → discrete: equal-width bins formula
- Example: n_bins=20 → 400 states × 3 actions = 1 200 Q-entries
- Edge case: upper bound clip (key bug to avoid)
- Original contribution: systematic study of n_bins

## Slide 6 — Methodology: Q-learning
- Bellman update: Q(s,a) ← Q(s,a) + α(r + γ·max Q(s',a') − Q(s,a))
- Terminated: target = r (no bootstrapping)
- Epsilon-greedy + random tie-breaking: why both matter
- Logarithmic decay schedule (stated as assumption)

## Slide 7 — Implementation and architecture
- Module diagram: config → pipeline → train / evaluate
- Key design decisions: frozen Config, isolated RNG, optimistic Q-init
- 26 unit tests across 5 test files; what each module does

## Slide 8 — Baseline results
- Learning curve (baseline, 5 seeds): figure/baseline_curve.png
- Table: eval mean ± std, success rate
- Comparison with paper's −108

## Slide 9 — Hyperparameter study
- 4 bar charts (alpha, gamma, eps_min, decay): figures/hyperparam_*.png
- Key finding: which parameters matter most
- Best config selected from tuning seeds 0–4

## Slide 10 — Discretization study (original contribution)
- Score vs n_bins curve: figures/compare_bins.png
- Tradeoff plot: figures/bins_tradeoff.png
- Key finding: sweet spot and why (aliasing vs sparse coverage)
- Visited-fraction as a measure of exploration coverage

## Slide 11 — Policy heatmap
- Figure: figures/policy_heatmap.png
- Interpret the learned policy in physical terms
- Figure: figures/visit_heatmap.png — where the agent spends time

## Slide 12 — Final results and conclusion
- Table: our best config vs paper-like config vs paper's single run
- Main claim: we match/exceed paper with proper multi-seed evaluation
- Lessons: tie-breaking, n_bins tradeoff, schedule assumptions
- Future: DQN, non-uniform bins, model-based planning
