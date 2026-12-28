# Gradient Computation

How `RolloutSolver::automatic_gradient` (in `src/autodiff_rollout.cpp`) produces a
`RolloutGradient`. Every input gets one slot in a dense `Dual` derivative vector of
length `9·dof + steps·dof`; one rollout in `Dual` arithmetic yields the full gradient.

```mermaid
flowchart TD
    A["Inputs: q₀, q̇₀, controls u, masses m, inertias I"] --> B["variable_layout<br/>dims = 9·dof + steps·dof"]
    B --> C["objective_inputs<br/>seed each input as Dual::variable"]
    C --> D["Rollout over all steps<br/>rk4 with Scalar = Dual"]
    D --> E["scalar_objective"]

    subgraph OBJ["RolloutObjective terms"]
        E1["terminal error<br/>joint or Cartesian"]
        E2["trajectory tracking<br/>after each step"]
        E3["control effort penalty"]
    end
    E --> OBJ
    OBJ --> L["loss: Dual<br/>value + derivative vector"]

    L --> G["RolloutGradient<br/>∂L/∂q₀, ∂L/∂q̇₀, ∂L/∂u, ∂L/∂m, ∂L/∂I"]
    L -. "one-slot seed along a direction" .-> DD["automatic_directional_derivative"]
    G -. "checked against" .-> FD["central_difference_control_gradient<br/>(tests)"]
```
