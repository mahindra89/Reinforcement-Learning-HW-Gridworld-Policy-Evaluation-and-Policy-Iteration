import pandas as pd
import streamlit as st

from gridworld_planner import GridworldConfig, policy_grid, run_policy_iteration, value_grid


st.set_page_config(page_title="Gridworld Planning Simulator", layout="wide")

st.title("Gridworld Planning Simulator")
st.caption(
    "Explore policy evaluation and policy iteration in a stochastic navigation environment."
)

experiment_tab, learning_tab = st.tabs(["Experiment", "Learning"])

with st.sidebar:
    st.header("Planning Settings")
    gamma = st.slider("Discount factor", 0.5, 0.995, 0.975, step=0.005)
    intended_probability = st.slider("Intended move probability", 0.25, 1.0, 0.7, step=0.05)
    seed = st.number_input("Initial policy seed", min_value=0, max_value=100000, value=41)
    max_iterations = st.slider("Max policy-improvement rounds", 5, 60, 30, step=5)

config = GridworldConfig(intended_probability=float(intended_probability))
result = run_policy_iteration(
    config=config,
    gamma=gamma,
    seed=int(seed),
    max_policy_iterations=max_iterations,
)

with experiment_tab:
    st.subheader("Environment")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Grid", f"{config.rows} x {config.cols}")
    col2.metric("Start", str(config.start))
    col3.metric("Goal", str(config.goal))
    col4.metric("Fences", len(config.fences))

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Policy iterations", result["iterations"])
    metric_col2.metric("Start-state value", f"{result['start_value']:.2f}")
    metric_col3.metric("Final policy changes", result["policy_changes"][-1])

    left, right = st.columns(2)
    with left:
        st.subheader("Optimal Value Estimate")
        st.dataframe(pd.DataFrame(value_grid(result["values"], config)), use_container_width=True)
    with right:
        st.subheader("Greedy Policy")
        st.dataframe(pd.DataFrame(policy_grid(result["policy"], config)), use_container_width=True)

    convergence = pd.DataFrame(
        {
            "Policy changes": result["policy_changes"],
            "Evaluation residual": result["evaluation_deltas"],
        }
    )
    st.subheader("Planning Convergence")
    st.line_chart(convergence)

    st.markdown(
        """
### What to look for

As policy iteration progresses, fewer states change actions. When the policy
stabilizes, the value function reflects a consistent plan toward the goal while
accounting for stochastic movement and blocked cells.
"""
    )

with learning_tab:
    st.subheader("What This Program Demonstrates")
    st.markdown(
        """
This app demonstrates how an agent can plan in a stochastic Gridworld modeled
as a Markov Decision Process. The agent receives a small penalty at every step,
so good policies are the ones that reach the goal efficiently while handling
uncertain movement and blocked states.
"""
    )

    left, right = st.columns(2)
    with left:
        st.markdown(
            """
#### What is being learned

- How value functions estimate long-term return
- How stochastic transitions change planning decisions
- How policy evaluation scores a fixed behavior
- How policy improvement turns values into better actions
"""
        )
    with right:
        st.markdown(
            """
#### What the app measures

- Value at the start state
- Number of policy-improvement rounds
- How many states still change actions
- Final policy direction for each reachable state
"""
        )

    st.subheader("Why It Matters")
    st.markdown(
        """
Gridworld planning is a clean way to understand the mechanics behind larger
decision systems. The same Bellman-update idea appears in operations research,
robotics, autonomous navigation, and reinforcement learning systems that must
reason about future consequences.

This interactive version makes the planning process inspectable: change the
discount factor or transition reliability, then see how the value landscape and
policy structure respond.
"""
    )
