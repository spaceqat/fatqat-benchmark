"""Noisy density-matrix sweeps with gate/channel fusion enabled."""

from __future__ import annotations

from functools import partial
from inspect import signature
from math import prod

import fatqat as fq
import fatqat.operations as ops
import numpy as np

if __package__:
    from ._circuit_catalog import qutrit_hea_fq
    from ._harness import BenchmarkCase, PreparedCase, main
else:
    from _circuit_catalog import qutrit_hea_fq
    from _harness import BenchmarkCase, PreparedCase, main


_CONFIG = {
    "seed": 7,
    "shot_parallelism": "serial",
    "kernel_parallelism": "serial",
    "max_workers": 1,
    "fusion": True,
}
_PROBABILITY = 0.015


def _program(dim, width, spectators, gate, angle):
    if dim == 3 and not spectators:
        if gate is ops.SubspaceRY:
            return qutrit_hea_fq(width, ry=angle)
        return qutrit_hea_fq(width, rz=angle)

    active = fq.QuantumRegister(width, dim=dim)
    registers = [active]
    if spectators:
        registers.append(fq.QuantumRegister(spectators))
    program = fq.Program(registers)
    for register in registers:
        for target in register:
            program.add(ops.Fourier, target)

    if gate is ops.CPhase:
        for start in (0, 1):
            for i in range(start, width - 1, 2):
                program.add(ops.CPhase(angle), (active[i], active[i + 1]))
        return program

    for layer in range(4):
        level = layer % (dim - 1)
        for target in active:
            program.add(gate(angle, (level, level + 1)), target)
        for i in range(layer % 2, width - 1, 2):
            program.add(ops.Sum, (active[i], active[i + 1]))
    return program


def _prepare(dim, width, spectators, gate, rows):
    theta = fq.Parameter("theta")
    program = _program(dim, width, spectators, gate, theta)
    noise = fq.NoiseModel()
    noise.add(fq.noise.Depolarizing(p=_PROBABILITY), operation=gate)
    backend = fq.simulator.Simulator("density_matrix", runtime="numba", noise=noise)
    bindings = {theta: np.linspace(0.17, 2.67, rows)}
    # Support comparisons across the execution_config rename.
    key = (
        "execution_config"
        if "execution_config" in signature(backend.run_sweep).parameters
        else "simulation_config"
    )
    options = {
        "shots": 0,
        key: dict(_CONFIG),
        "result_config": {"counts": False, "final_state": True},
    }
    size = dim**width * 2**spectators

    def run():
        return backend.run_sweep(program, bindings, **options).result()

    def diagnostics(results):
        if len(results) != rows:
            raise ValueError("Unexpected number of sweep results")
        for result in results:
            rho = result.get_density_matrix()
            if (
                rho.shape != (size, size)
                or not np.isfinite(rho).all()
                or not np.isclose(np.trace(rho), 1)
            ):
                raise ValueError("Invalid density matrix")
        return {"rows": rows, "dimension": size}

    return PreparedCase(run, diagnostics)


def _case(dim, width, gate, *, spectators=0, rows=16, guard=False):
    dimensions = (dim,) * width + (2,) * spectators
    register = f"{width}x{dim}" + (f"_{spectators}x2" if spectators else "")
    return BenchmarkCase(
        name=f"dm_numba_{gate.__name__.lower()}_{register}_{rows}rows",
        group="simulator.sweep",
        profiles=frozenset({"guard", "full"} if guard else {"full"}),
        setup=partial(_prepare, dim, width, spectators, gate, rows),
        parameters={
            **_CONFIG,
            "runtime": "numba",
            "method": "density_matrix",
            "dimensions": dimensions,
            "system_size": prod(dimensions),
            "gate": gate.__name__,
            "noise": "depolarizing",
            "probability": _PROBABILITY,
            "rows": rows,
            "shots": 0,
            "counts": False,
            "final_state": True,
        },
    )


CASES = (
    _case(2, 4, ops.CPhase, rows=64, guard=True),
    _case(2, 7, ops.CPhase),
    _case(2, 8, ops.CPhase),
    *(
        _case(
            3, width, gate, guard=width == 4 or (width == 3 and gate is ops.SubspaceRY)
        )
        for width in (3, 4, 5)
        for gate in (ops.SubspaceRY, ops.SubspaceRZ)
    ),
    *(
        _case(4, width, gate, guard=width == 2 and gate is ops.SubspaceRZ)
        for width in (2, 3, 4)
        for gate in (ops.SubspaceRY, ops.SubspaceRZ)
    ),
    *(
        _case(
            3,
            width,
            gate,
            spectators=qubits,
            guard=width == 2 and gate is ops.SubspaceRX,
        )
        for width, qubits in ((3, 1), (2, 3))
        for gate in (ops.SubspaceRX, ops.SubspaceRY, ops.SubspaceRZ)
    ),
)


if __name__ == "__main__":
    raise SystemExit(main(CASES, suite_name="dm-sweep"))
