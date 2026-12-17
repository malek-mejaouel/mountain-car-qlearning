# Mountain Car – Tabular Q-Learning with State Discretization

University machine-learning project: a tabular Q-learning agent with state
discretization for Gymnasium `MountainCar-v0`, based on *"Modelling a
Reinforcement Learning Agent for Mountain Car Problem Using Q-Learning With
Tabular Discretization"* (IEEE MysuruCon 2022).

> Work in progress. Full install, test and reproduction instructions come in the final phase.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.explore_env --episodes 100 --seed 0
```

## Structure

```
src/        source code (agent, training, evaluation, experiments, plots)
results/    CSV outputs and figures (every reported number comes from here)
notebooks/  summary notebook
report/     report sources
docs/       defense notes
```
