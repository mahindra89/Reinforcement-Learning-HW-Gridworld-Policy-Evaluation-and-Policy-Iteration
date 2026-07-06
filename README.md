# Gridworld Planning Simulator

An interactive reinforcement learning planning app for exploring **policy
evaluation** and **policy iteration** in a stochastic Gridworld.

The project shows how an agent can reason about long-term outcomes when actions
are uncertain, movement can fail, and obstacles block parts of the state space.

## Live App

This repository is ready to deploy on **Streamlit Cloud**.

Use:

```text
Main file path: app.py
```

## Why This Project Matters

Gridworld planning is a compact but powerful way to understand Markov Decision
Processes. It makes the Bellman update visible: values propagate backward from
the goal, and policy improvement turns those values into a better decision rule.

The same concepts appear in:

- robotics path planning
- operations optimization
- autonomous navigation
- reinforcement learning foundations
- sequential decision systems

## Features

- Interactive Streamlit dashboard
- Configurable discount factor and stochastic transition reliability
- Policy iteration from a seeded initial policy
- Value-function grid
- Final greedy policy grid
- Planning convergence chart
- Learning tab with professional project explanation
- Preserved original notebook in `original/`

## Project Structure

```text
.
├── app.py              # Streamlit interface
├── gridworld_planner.py    # Gridworld and planning logic
├── original/           # Preserved original notebook and README
├── requirements.txt
├── TRANSFORMATION.md
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Original Version

The original notebook and coursework-style README are preserved in `original/`.
See `TRANSFORMATION.md` for a short before/after explanation.

## Next Improvements

- Add animated policy-iteration stages.
- Add side-by-side discount-factor comparison.
- Add custom fence placement.
- Add exportable planning results.
