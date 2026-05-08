# Memory-safe Renyi-2 entropy for the Hubbard model

## Goal

Compute the second-order Renyi entropy

\[
S_2 = -\log \mathrm{Tr}(\rho_A^2)
\]

for the Hubbard-model ground state using XDiag.jl, starting with a `2x2` lattice at `U = 8.0`. The initial subsystem is a spatial bipartition with adjacent sites `A = [1, 2]`. Results should be printed and saved.

The implementation must avoid constructing a full dense reduced density matrix when scaling toward larger lattices such as `4x4`.

## Current project context

- The project is a Julia environment with `XDiag v0.4.1`.
- `hubbard.jl` already defines a square-lattice bond generator and Hubbard Hamiltonian using `OpSum`, `Op("Hop", ...)`, and `Op("HubbardU")`.
- The script currently contains a spin-chain entanglement example that builds a dense RDM and diagonalizes it for von Neumann entropy. That pattern is not suitable for memory-controlled Hubbard Renyi-2 calculations.
- XDiag.jl does not provide a built-in Renyi/RDM/partial-trace API in this version, so the purity calculation must be implemented in Julia on top of the product basis.

## Design

Use an exact sector-wise purity calculation instead of constructing full `rho_A`.

For a pure state represented as coefficients `psi[a, b]` over subsystem `A` and environment `B`,

\[
\rho_A = \Psi \Psi^\dagger, \qquad
\mathrm{Tr}(\rho_A^2) = \|\rho_A\|_F^2.
\]

Because the Hubbard calculation uses fixed `(Nup, Ndn)`, `rho_A` is block diagonal in subsystem particle-number sectors `(nupA, ndnA)`. The implementation will process one sector at a time:

1. Generate basis configurations for subsystem `A` in sector `(nupA, ndnA)`.
2. Generate compatible subsystem `B` configurations in sector `(Nup - nupA, Ndn - ndnA)`.
3. Build amplitudes for the sector by combining `A` and `B` configurations into full-site product states in original lattice-site order and looking them up in the XDiag `Electron(N, Nup, Ndn)` block.
4. Accumulate the sector contribution to purity using the smaller Gram matrix:
   - if `dA <= dB`, form `R = Psi * Psi'` and add `sum(abs2, R)`;
   - otherwise form `G = Psi' * Psi` and add `sum(abs2, G)`.
5. Discard the sector matrix before moving to the next sector.

No eigenvalue decomposition is needed for Renyi-2.

## Memory controls

Before allocating each sector matrix, estimate memory use and compare it with a user-set `max_mem_gb` budget.

The implementation will report and save:

- lattice size and `U`;
- `A_sites` and `B_sites`;
- total Hilbert-space dimension;
- estimated ground-state vector memory;
- per-sector `(nupA, ndnA, dA, dB)` dimensions;
- maximum planned Renyi allocation;
- ground-state energy `E0`;
- purity `Tr(rho_A^2)`;
- Renyi entropy `S2`.

For the initial `2x2` adjacent two-site cut, the Renyi matrices are tiny. For `4x4`, the full XDiag ground-state vector can become the main memory bottleneck: at half filling, `dim = binomial(16, 8)^2 = 165,636,900`, so one `ComplexF64` state vector is about `2.65 GB`, and Lanczos needs more memory than that.

## Output

The program will print a concise result summary and save the same metadata/results to an output file. HDF5 is acceptable if `HDF5.jl` is added to the project; otherwise the fallback should be a simple text/CSV-style output that does not add dependencies.

## Caveats

- This design assumes use of the full product-basis block `Electron(N, Nup, Ndn)`. If symmetry-reduced XDiag blocks are introduced later, the ground-state vector will not be directly indexed by product states and the method must be revised or the state expanded to the product basis.
- Product states must be reconstructed in original lattice-site order, not simply by appending all `A` sites followed by all `B` sites.
- Stochastic swap estimators are out of scope for the first implementation. They can be considered later if exact sector-wise calculations exceed the memory budget.

## Initial default run

The default run will use:

- `Lx = 2`, `Ly = 2`;
- `U = 8.0`;
- half filling: `Nup = Ndn = N ÷ 2`;
- subsystem `A_sites = [1, 2]`;
- exact sector-wise Renyi-2 calculation;
- print and save enabled.
