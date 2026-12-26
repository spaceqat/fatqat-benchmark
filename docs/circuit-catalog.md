# Circuit catalog

List every exact case ID, including optional private microbenchmarks and QASM:

```sh
python runner.py --profile full --include-micro --list
python qasm_runner.py --profile full --list
```

The scalable circuit families below live in `benchmarks/bench_circuit_catalog.py`.

## Circuit families

| Section | Families | Output |
| --- | --- | --- |
| A | ghz_chain, graph_state_line, w_state | 1,024 terminal counts |
| B | efficient_su2_ring, vqe_brickwall, real_amplitudes | 1,024 terminal counts |
| C | qft, qft_entangled, qaoa_maxcut | 1,024 terminal counts |
| D | mid_measure_reset, teleport_feedforward, repetition_code, iterative_feedback | 32 dynamic counts |
| E | gate_coverage_random, micro_cx, micro_cp, micro_ccx, micro_rz, micro_swap | 1,024 terminal counts |
| F | qutrit_ghz, qutrit_hea | Statevector |
| G | small_unitary, small_superop (includes reset) | Full operator |
| H | initial_state_shallow, initial_state_deep | Statevector from fixed dense input |
| M | method_statevector, method_density_matrix, method_unitary, method_superop | Same four-layer RY/RZ/CX circuit in each representation |

Full includes static circuits up to 24
qubits, deep circuits up to 20, dynamic circuits up to 20 (odd repeater/code
layouts up to 17), qutrit circuits up to 12, unitaries up to 8 and superoperators
up to 5. Each point runs separately with NumPy and Numba. The quick profile
selects the smallest size of every family with Numba. Larger representations
can be expensive; each case has its own timeout.

## Catalog cases in guard

Guard reuses these existing circuits with Numba only. Each case requests 1,024
terminal counts and uses serial execution, so sizes can be compared without
also changing the threading mode.

| Family | Qubits | Circuit |
| --- | --- | --- |
| `ghz_chain` | 5, 15, 24 | H followed by a CX chain |
| `qft` | 5, 15, 24 | H, controlled phases and swap reversal |
| `qaoa_maxcut` | 5, 15, 24 | Ring ZZ cost and RX mixer |
| `efficient_su2_ring` | 5, 15, 20 | RY/RZ layers with a CX ring |
| `vqe_brickwall` | 5, 15, 20 | RX/RY/RZ layers with CX brickwork |
| `real_amplitudes` | 5, 15, 20 | RY layers with a CX ladder |

The variational layer count is `max(2, qubits // 4)`: 2, 3 and 5 layers at
these sizes. Guard's separate state-evolution cases provide 1/64-layer
coverage. Case IDs use `simulator.catalog.<family>_numba_<qubits>q`.

Guard also reuses these Numba cases:

| Case ID | Purpose |
| --- | --- |
| `simulator.shots.dynamic_numba_6q_4r_256s` | SV measurement, reset and conditional gates |
| `simulator.shots.grover_damping_numba_3q_20000s` | 20,000 short SV trajectories exposing per-shot random number generation. Grover with 1% amplitude damping after each RY, seed 7, up to 16 shot workers, fusion off. Timing includes `get_counts()`. |
| `simulator.state.dm_numba_noisy_6q_8l` | Noisy DM evolution with final-state output |
| `simulator.state.mixed_qudit_numba` | Mixed qubit/qutrit state evolution |
| `simulator.catalog.method_unitary_numba_8q` | 8-qubit unitary construction |
| `simulator.catalog.small_superop_numba_4q` | 4-qubit superoperator with reset |
| `simulator.sampling.fixed_state_statevector_numba_12q_65536s` | 65,536 samples from a fixed dense SV |
| `simulator.sampling.terminal_noise_density_matrix_numba_8q_32s` | Noisy DM evolution followed by terminal sampling |
| `simulator.sampling.dynamic_noise_density_matrix_numba_5q_32s` | Noisy DM with intermediate measurement and reset |

Guard also includes the 14 sweeps below and four state-evolution cases:
16 qubits at 1/64 layers with serial execution, 16 qubits at 64 layers with
automatic threading, and 20 qubits at 3 layers with four kernel workers.
Full adds process-shot cases and separate fusion-on and fusion-off controls.

## Parameter sweeps

Each row supplies a new parameter binding to the same circuit. The timed
operation is the complete `run_sweep(...).result()` call, including binding
and simulation. Full has 38 sweep cases. Guard selects 14 of them.

### Statevector sweeps

| Case ID or pattern | Circuit and parameters | Batch rows / shots per row | Profiles |
| --- | --- | --- | --- |
| `simulator.sweep.numba_8q_4l_16rows` | 8 qubits, 4 layers, 8 parameters | 16 / 0 | quick, full |
| `simulator.sweep.numba_10q_8l_64rows` | 10 qubits, 8 layers, 10 parameters | 64 / 0 | full |
| `simulator.guard.sweep_8q_3l_5p_*rows` | 8 qubits, 3 layers, 5 shared parameters | 1, 8, 64, 256 / 0 | full; 8/64/256 rows also in guard |
| `simulator.guard.sweep_8q_16l_5p_64rows` | 8 qubits, 16 layers, 5 parameters | 64 / 0 | guard, full |
| `simulator.guard.sweep_8q_16l_128p_64rows` | Same gate count with 128 parameters | 64 / 0 | full |
| `simulator.guard.sweep_*_8rows_2shots` | 8 qubits, 3 layers, 5 parameters; amplitude damping, phase damping or depolarizing noise | 8 / 2 | guard, full |
| `simulator.guard.sweep_amplitude_*rows_2shots` | Same circuit with amplitude damping | 8, 64, 256 / 2 | full; 8 rows also in guard |
| `simulator.guard.sweep_amplitude_*rows_128shots_threads2` | Same circuit; two shot workers | 8, 64 / 128 | full; 8 rows also in guard |
| `simulator.guard.sweep_13q_1l_5p_2049rows_auto4` | 13 qubits, 1 layer, 5 parameters; crosses the reviewed 2,048-row state-buffer boundary | 2,049 / 0 | full |
| `simulator.guard.sweep_structure_8q_64rows` | 8 qubits, one scalar parameter switching custom gates between diagonal, permutation and dense matrices on unordered targets | 64 / 0 | full |

Patterns overlap for the 8-row amplitude-damping case. All these cases use
Numba; zero shots requests final statevectors. Guard noise probabilities are
0.03. The 2,049-row case returns about 256 MiB of states plus working memory;
internal chunking depends on the FatQat revision.

List all sweep IDs, or run one example:

```sh
python runner.py --profile full --case "*sweep*" --list
python runner.py --profile guard --case "simulator.guard.sweep_8q_3l_5p_64rows"
```

Definitions are in `benchmarks/bench_sweep_estimator.py` and
`benchmarks/bench_guard.py`.

### Noisy density-matrix sweeps

Run `python runner.py --profile guard --case "simulator.sweep.dm_numba_*"`
for six representative circuits. Use `--profile full` for all 21. In the case
IDs, `4x3` means four qutrits and `2x3_3x2` means two qutrits plus three qubits.

| Circuit | Full sizes | Guard selection |
| --- | --- | --- |
| Weighted line graph with CPhase on alternating neighboring pairs | 4, 7, 8 qubits | 4 qubits |
| Qutrit hardware-efficient ansatz with a shared SubspaceRY or SubspaceRZ angle | 3, 4, 5 qutrits | RY on 3 and 4, RZ on 4 |
| Four layers of SubspaceRY or SubspaceRZ and alternating Sum gates | 2, 3, 4 four-level systems | RZ on 2 |
| Four layers of SubspaceRX, SubspaceRY or SubspaceRZ and alternating Sum gates on qutrits | 3 qutrits + 1 qubit, 2 qutrits + 3 qubits | RX on 2 qutrits + 3 qubits |

The mixed registers have dimensions 54 and 72. The extra qubits receive
Fourier initialization only. The four-qutrit pair compares a dense rotation
with a diagonal phase on the same circuit. Each occurrence of the swept
gate is followed by depolarizing noise with probability 0.015.

`benchmarks/bench_dm_sweep.py` uses serial Numba execution, seed 7, fusion
enabled and zero shots. A single angle spans 0.17 to 2.67 radians in 16
evenly spaced rows, or 64 rows for the four-qubit graph. Setup builds the
circuit, noise model and bindings. After timing, diagnostics check the row
count, matrix dimensions, finite entries and unit trace.

## Expectation values

Guard includes two existing estimator circuits and two fixed-state cases.
All use Numba and serial execution.

| Case ID suffix (`simulator.estimator.*`) | Workload | Profiles |
| --- | --- | --- |
| `exact_numba_8q_4terms` | 8 qubits, 4 layers; 4 separate Pauli observables | quick, full |
| `exact_numba_12q_16terms` | 12 qubits, 8 layers; 16 separate Pauli observables | guard, full |
| `sampled_numba_8q_4terms_256s` | 8 qubits, 4 layers; 4 observables, 256 shots per term | quick, guard, full |
| `fixed_pauli_numba_16q_32terms` | Fixed 16-qubit state; one sum of 32 distinct Pauli terms | guard, full |
| `fixed_mixed_local_numba_1t14q` | One qutrit plus 14 qubits; number operator on the qutrit times Z on one qubit | guard, full |
| `fixed_projector_numba_8q_256terms` | 8 qubits; 256 ZERO/ONE term occurrences, eight distinct pairs repeated 32 times | full |
| `fixed_mixed_global_numba_1t14q` | One qutrit plus 14 qubits; number operator times Z on every qubit | full |
| `fixed_mixed_projector_numba_1t19q` | One qutrit plus 19 qubits; one projector product naming every subsystem | full |

Fixed-state cases build a seeded complex state and observable during setup.
Their timed `Estimator.run(...).result()` calls have no circuit gates but still
include validation, state copying/layout conversion and result assembly.
The three full-only cases retain the projector and mixed-dimension regressions
investigated in FatQat PRs [#81](https://github.com/spaceqat/fatqat/pull/81) and
[#89](https://github.com/spaceqat/fatqat/pull/89). These are targeted stress cases,
not typical-workload claims. The largest input state occupies 24 MiB.

For computation alone, `micro.expectation.*` reuses the fixed Pauli sum,
projector sum and global mixed case. It prepares the native state layout once,
then times exact evaluation including term conversion and any table building.
These optional cases use private APIs; they exclude public request overhead
and may need updating when FatQat internals change.

```sh
python runner.py --profile guard --case "simulator.estimator.*"
python runner.py --profile full --case "simulator.estimator.*" --list
python runner.py --profile full --include-micro --case "micro.expectation.*"
```

Definitions are in `bench_sweep_estimator.py`, `bench_expectation.py` and
`micro/bench_expectation.py` under `benchmarks/`. No noisy or batched estimator
requests, density-matrix expectations or pulse-emulator operator costs are
covered yet.

## Additional sampling coverage

`fixed_state` allocates a seeded normalized dense statevector during setup and
reuses it with a measurement-only program. Widths are 5, 12 and 20 qubits, with
1,024 and 65,536 shots per width and runtime. Both shot counts at 5 qubits with
Numba are in quick. The timed `Simulator.run(...).result()` call includes input
validation, copying, sampling and result assembly, with no gate evolution.

`terminal_noise` applies amplitude damping after RY gates in an SU2 ring.
`dynamic_noise` adds depolarizing noise after CX gates to the mid-measure/reset
family. Both request 32 counts, use statevector and density-matrix methods, and
cover widths 5 and 8 with both runtimes. The 5-qubit Numba cases are in quick.
These cover trajectory sampling, mixed-state sampling, and measurement/reset
with channel noise. All counts cases set `final_state=False` explicitly.

## Other workload groups

| Case group | Coverage | Definitions |
| --- | --- | --- |
| `simulator.state` | NumPy/Numba statevectors, noisy density matrices, explicit DM fusion off/on, unitary/superoperator output, mixed qubits/qutrits | `bench_simulator_state.py` |
| `simulator.shots` | Dynamic circuits at 6 and 8 qubits and noisy three-qubit Grover | `bench_simulator_shots.py` |
| `simulator.parallel` | Same 6-qubit dynamic circuit with serial, thread and process shot execution | `bench_simulator_shots.py` |
| `simulator.guard` (non-sweep) | 16-qubit shallow/deep circuits, auto threading, 20-qubit threaded execution; local CCX with eight workers is full-only | `bench_guard.py` |
| `simulator.estimator` | Exact/sampled circuits and fixed-state qubit/mixed-dimension expectations, detailed above | `bench_sweep_estimator.py`, `bench_expectation.py` |
| `compiler.sc` | Local line and nonlocal grid routing at 12–32 qubits | `bench_compile_sc.py` |
| `compiler.na` | Round-robin interactions on 20/50 atoms | `bench_compile_na.py` |
| `micro.*` | Private expectation, gate, channel, SABRE routing and ZAP scheduling timings; opt in with `--include-micro` | `micro/bench_*.py` |
| `qasm.*` | QASM 2/3 import, import plus simulation, and SC/NA compilation; 16 cases, 8 in quick | `bench_qasm_*.py` |

Definition paths are relative to `benchmarks/`. The Python SC/NA compiler cases
require older APIs; see [compatibility notes](running-benchmarks.md#compatibility).
QASM has quick/full profiles only. Some `simulator.guard.*` cases are full-only;
the IDs stay unchanged for existing result files, but profiles control selection.

## Seeds and timing

Simulator programs, backends, noise models and dense inputs are constructed in
`setup_ns`; timed simulator calls include execution and result retrieval.
The scalable catalog and sampling cases use serial shot/kernel execution and
seed 7. The cases in `bench_guard.py` use seed 17 and include threaded cases;
cases reused by guard retain their original settings. Compiler, QASM and private
microbenchmarks have their own timing boundaries.
See the [running guide](running-benchmarks.md) for measurement details and checks.
