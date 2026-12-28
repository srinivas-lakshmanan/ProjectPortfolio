# Overall Architecture

How the applications, tests, and the `arm_solver` library relate. All physics lives in
`simulation_core.hpp`, templated on `Scalar` so the same code runs with `double`
(simulation) and `Dual` (forward-mode automatic differentiation).

```mermaid
flowchart TD
    subgraph Apps["Applications (app/)"]
        DEMO["arm_demo"]
        PEND["pendulum_demo"]
        GUI["arm_gui<br/>ImGui + GLFW + OpenGL"]
    end

    subgraph Tests["Tests (CTest)"]
        T1["arm_solver_tests"]
        T2["eight_stage_tests"]
    end

    subgraph Lib["arm_solver library"]
        MODEL["ArmModel<br/>joints, masses, inertias, tree"]
        KIN["KinematicsSolver<br/>pose + Jacobian"]
        DYN["DynamicsSolver<br/>gravity + DynamicsOptions"]
        OPT["DynamicsOptions<br/>CoordinateConstraint<br/>SmoothPlaneContact"]
        ROLL["RolloutSolver<br/>step / rollout / loss"]
        AD["autodiff_rollout<br/>automatic_gradient<br/>directional_derivative"]
        FD["central_difference<br/>reference gradient"]
        CORE["simulation_core.hpp<br/>templated on Scalar"]
        DUAL["Dual<br/>forward-mode AD"]
        MATH["Vec3 / Mat3"]
    end

    Apps --> ROLL
    Apps --> KIN
    Tests --> ROLL
    Tests --> DYN

    MODEL --> KIN
    MODEL --> DYN
    OPT --> DYN
    DYN --> ROLL
    ROLL --> AD
    ROLL --> FD

    KIN --> CORE
    DYN -- "Scalar = double" --> CORE
    ROLL -- "Scalar = double" --> CORE
    AD -- "Scalar = Dual" --> CORE

    CORE --> DUAL
    CORE --> MATH
```
