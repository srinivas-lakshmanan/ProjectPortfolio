# One Simulation Step

The pipeline inside `simulation_core.hpp` for a single RK4 step. The control is held
constant across all four RK4 stages; each stage calls `forward_dynamics`.

```mermaid
flowchart TD
    IN["State q, q̇<br/>control τ held constant over dt"] --> RK4

    subgraph RK4["rk4: 4 stages k1..k4"]
        FWD["forward_dynamics(q, q̇, τ)"]
    end

    FWD --> K["kinematics<br/>link origins, orientations, velocities"]
    K --> BIAS["inverse_dynamics with q̈ = 0<br/>→ bias = gravity + Coriolis"]
    K --> MM["inverse_dynamics with unit q̈ per column<br/>→ mass matrix M"]
    K --> CON{"contacts<br/>defined?"}
    CON -- yes --> SP["smooth penalty on plane gap<br/>project_wrench → τ_contact"]
    CON -- no --> ZERO["τ_contact = 0"]

    BIAS --> KKT
    MM --> KKT
    SP --> KKT
    ZERO --> KKT

    KKT["Assemble saddle system<br/>[M −Aᵀ; A 0]·[q̈; λ] = [τ − bias + τ_c; −2ζω·A·q̇ − ω²(A·q − target)]"]
    KKT --> SOLVE["solve_linear_system<br/>scaled, pivoted dense solve"]
    SOLVE --> OUT["q̈ and constraint forces λ"]
    OUT --> RK4
    RK4 --> NEXT["Next state q, q̇"]
```
