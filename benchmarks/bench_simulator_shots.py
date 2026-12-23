"""Dynamic-shot and parallel-scaling simulator benchmarks."""

from __future__ import annotations

from inspect import signature

try:
    from ._harness import BenchmarkCase, PreparedCase, main
    from ._workloads import dynamic_program, grover_program
except ImportError:  # direct execution
    from _harness import BenchmarkCase, PreparedCase, main
    from _workloads import dynamic_program, grover_program

import fatqat as fq
import fatqat.operations as ops

_GROVER_SHOTS = 20_000
_GROVER_CONFIG = {
    "seed": 7,
    "shot_parallelism": "auto",
    "kernel_parallelism": "serial",
    "max_workers": 16,
    "fusion": False,
}


def _grover_setup() -> PreparedCase:
    # Many short noisy trajectories expose serial per-shot RNG preparation.
    program = grover_program()
    noise = fq.NoiseModel()
    noise.add(fq.noise.AmplitudeDamping(p=0.01), operation=ops.RY)
    backend = fq.simulator.Simulator(method="statevector", runtime="numba", noise=noise)
    # Compare revisions on either side of FatQat's execution_config rename.
    key = (
        "execution_config"
        if "execution_config" in signature(backend.run).parameters
        else "simulation_config"
    )
    options = {
        "shots": _GROVER_SHOTS,
        key: _GROVER_CONFIG,
        "result_config": {"counts": True, "final_state": False},
    }

    def run():
        return backend.run(program, **options).result().get_counts()

    def diagnostics(counts):
        total = sum(counts.values())
        if total != _GROVER_SHOTS:
            raise ValueError("Incorrect shot total")
        return {"shots_observed": total, "p101": counts.get("101", 0) / total}

    return PreparedCase(run, diagnostics)


def _dynamic_setup(width: int, rounds: int, shots: int) -> PreparedCase:
    program = dynamic_program(width, rounds)
    backend = fq.simulator.Simulator(method="statevector", runtime="numba")
    config = {
        "seed": 11,
        "shot_parallelism": "serial",
        "kernel_parallelism": "serial",
        "max_workers": 1,
    }
    return PreparedCase(
        lambda: backend.run(
            program,
            shots=shots,
            simulation_config=config,
            result_config={"counts": True, "final_state": False},
        ).result()
    )


def _parallel_setup(width: int, shots: int, strategy: str) -> PreparedCase:
    # Terminal-only measurement uses one evolution, so cannot shard trajectories.
    program = dynamic_program(width, 2)
    backend = fq.simulator.Simulator(method="statevector", runtime="numba")
    config = {
        "seed": 13,
        "shot_parallelism": strategy,
        "kernel_parallelism": "serial",
        "max_workers": 1 if strategy == "serial" else 2,
    }
    return PreparedCase(
        lambda: backend.run(
            program,
            shots=shots,
            simulation_config=config,
            result_config={"counts": True, "final_state": False},
        ).result()
    )


def _parallel_workers(strategy: str) -> int:
    return 1 if strategy == "serial" else 2


CASES = (
    BenchmarkCase(
        name="grover_damping_numba_3q_20000s",
        group="simulator.shots",
        profiles=frozenset({"full"}),
        setup=_grover_setup,
        parameters={
            "runtime": "numba",
            "method": "statevector",
            "qubits": 3,
            "shots": _GROVER_SHOTS,
            "noise": "amplitude_damping_0.01_on_RY",
            "counts": True,
            "final_state": False,
            **_GROVER_CONFIG,
        },
    ),
    BenchmarkCase(
        name="dynamic_numba_6q_4r_256s",
        group="simulator.shots",
        profiles=frozenset({"quick", "full"}),
        setup=lambda: _dynamic_setup(6, 4, 256),
        parameters={"qubits": 6, "rounds": 4, "shots": 256, "strategy": "serial"},
    ),
    BenchmarkCase(
        name="dynamic_numba_8q_8r_1024s",
        group="simulator.shots",
        profiles=frozenset({"full"}),
        setup=lambda: _dynamic_setup(8, 8, 1024),
        parameters={"qubits": 8, "rounds": 8, "shots": 1024, "strategy": "serial"},
    ),
    *tuple(
        BenchmarkCase(
            name=f"dynamic_numba_6q_2r_256s_{strategy}",
            group="simulator.parallel",
            profiles=frozenset({"full"}),
            setup=lambda strategy=strategy: _parallel_setup(6, 256, strategy),
            parameters={
                "qubits": 6,
                "rounds": 2,
                "shots": 256,
                "strategy": strategy,
                "workers": _parallel_workers(strategy),
            },
        )
        for strategy in ("serial", "threads", "processes")
    ),
)


if __name__ == "__main__":
    raise SystemExit(main(CASES, suite_name="simulator-shots"))
