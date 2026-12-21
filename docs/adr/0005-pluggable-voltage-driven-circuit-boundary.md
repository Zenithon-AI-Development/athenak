# Pluggable, voltage-driven circuit boundary for the load current

**Context.** Z-pinch/MagLIF is circuit-driven: a pulsed-power source delivers current to the liner,
setting `B_φ(R_out)=μ₀I(t)/2πR_out`. As the liner implodes its inductance changes → back-EMF couples
load and circuit. The verification anchor ([[maglif-verification-anchor]], arXiv:2504.10760) drives
benchmarks 1–4 with a **prescribed current** and 5–6 with a **coupled lumped-element circuit with
dynamic impedance feedback**, computing the load voltage by **Faraday's law (rate of change of magnetic
flux)**. The natural physical drive is a *voltage* source, not a current.

**Decision.** Put a **pluggable "drive source"** behind the `B_φ` outer boundary, with three modes:
- **A — prescribed `I(t)`**: tabulated/analytic current waveform, no feedback (covers benchmarks 1–4;
  also the path for replaying measured experimental current).
- **B — voltage + fixed RLC**: integrate a simple series-circuit ODE from an open-circuit voltage waveform.
- **C — voltage + coupled circuit with load feedback** (default target): integrate the lumped-element
  circuit ODE alongside the MHD; the **load voltage = d(flux)/dt via a global Kokkos reduction**
  (Faraday) feeds back; captures current loss and the stagnation voltage spike.

Architecture, consistent with AthenaK: the circuit is a small ODE advanced once per step (operator-split,
host-side scalars); the feedback uses the existing `history.cpp` global-reduction machinery; the `B_φ`
BC uses the existing time-dependent `MHDBoundaryFnPtr` user-hook, plus the **nocurrent** vacuum
`∂_r(r·B_φ)=0` extrapolation outside the load. The circuit current drives **both** the ideal CT `B_φ`
BC and the resistive `B_φ` diffusion BC (the special operator in [[adr-0004]]) — one shared boundary
current. Build staged: A first (validate the pinch end-to-end), then C; B falls out cheaply.

**Rejected.** Hardwiring a single circuit model — the verification suite itself needs both prescribed-I
and coupled-circuit, so the drive source must be pluggable.

**Addendum (#447) — restarts.** The drive is host state outside the mesh arrays, so a restart
must carry it. A problem generator enrolls `user_rst_func`; `restart.cpp` writes its record
(magic number, count, values) after the HED record and the restart constructor reads it back
before `UserProblem(pin, true)`. The maglif record holds the time the outer ghosts were last
filled at (the BC runs at `pm->time`, so at the end of a step they hold the drive of that step's
start) and, for modes B/C, the circuit ODE and Faraday monitor state. While `Driver::Initialize`
fills the ghosts of a restarted run, `ProblemGenerator::restart_ghost_fill` is true: the BC
refills them at the saved time and does not advance the circuit. A restart then continues the
uninterrupted run bit for bit. A file without the record: modes B/C refuse (the circuit state is
lost); mode A takes the ghost time as `time - dt` and warns. Every restart file also carries a
step record (the cycles of the last `NewTimeStep` and AMR check, the physics time-step limit
`Mesh::PhysicsTimeStep` and `cfl_number` at the dump, and the AMR cycle counters): a file
written inside the step loop precedes that cycle's AMR check and `NewTimeStep`, which the
restarted run then does, with the stored physics limit (the modules computed it before the
operators that change u0 after the integrator, e.g. the Strang second halves, so it cannot be
recomputed from the restored state); a file written by `Finalize` already holds the next dt,
which the restart keeps. A changed `cfl_number`, or a mesh changed by the post-dump AMR check,
falls back to recomputing dt. AMR restarts are still not bit-exact (coarse/fine ghosts, #449) and warn.
