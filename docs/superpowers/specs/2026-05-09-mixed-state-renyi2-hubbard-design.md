# Mixed-state Renyi-2 entropy for low-energy Hubbard states

## Goal

Create a separate Julia script that computes the second Renyi entropy for a thermal mixed state built from the four lowest-energy states of the periodic square-lattice Hubbard model using XDiag.jl.

The target quantity is

\[
S_2 = -\log \mathrm{Tr}(\rho_A^2),
\]

where

\[
\rho = \sum_{i=1}^{4} w_i |\psi_i\rangle\langle\psi_i|,
\qquad
w_i = \frac{e^{-\beta(E_i-E_0)}}{\sum_{j=1}^{4} e^{-\beta(E_j-E_0)}}.
\]

The script must not use HDF5. It should print and save plain-text output only.

## Current project context

- The repository is a Julia project using `XDiag v0.4.1`.
- `hubbard.jl` already contains square-lattice bond generation, Hubbard Hamiltonian construction with `OpSum`, and reduced-density-matrix code for a pure ground state.
- `eigs_lanczos(ops, block; neigvals=4)` returns `eigenvalues` and `eigenvectors`, where `eigenvectors` is an XDiag `State` of shape `D × 4`.
- Individual eigenvectors can be accessed as `vector(res.eigenvectors; n=i)` or `vector(col(res.eigenvectors, i))`.

## User-facing behavior

Add a separate script, proposed name:

```text
hubbard_mixed_renyi2.jl
```

Run format:

```bash
julia --project=. hubbard_mixed_renyi2.jl U Lx Ly beta
```

Example:

```bash
julia --project=. hubbard_mixed_renyi2.jl 8.0 4 4 20.0
```

Defaults should be allowed if arguments are omitted:

- `U = 8.0`
- `Lx = 4`
- `Ly = 4`
- `beta = 20.0`
- `nstates = 4`, fixed by design

The lattice uses periodic boundary conditions, matching the existing square-lattice construction.

## Partition

Use the first half of the XDiag site ordering as subsystem `A`:

```julia
Na = div(N, 2)
Nb = N - Na
A = sites 1:Na
B = sites Na+1:N
```

The calculation is at half filling:

```julia
Nup = div(N, 2)
Ndn = div(N, 2)
block = Electron(N, Nup, Ndn)
```

## Entropy algorithm

For each low-energy eigenstate `ψ_i`, form sector amplitude matrices

\[
W_i[a,b] = \langle a,b | \psi_i \rangle
\]

over subsystem particle-number sectors `(NupA, NdnA)`. For each sector, construct the mixed reduced density matrix block

\[
\rho_A^{sector} = \sum_{i=1}^{4} w_i W_i W_i^\dagger.
\]

Then accumulate

\[
\mathrm{Tr}(\rho_A^2) = \sum_{sector} \mathrm{Tr}\left[(\rho_A^{sector})^2\right].
\]

Since only Renyi-2 is required, no eigenvalue decomposition is needed. Each sector can be processed independently and discarded after its trace and purity contribution are recorded.

## Memory reporting requirement

The script does not need to optimize Lanczos memory, but it must estimate and report the memory used by Lanczos full-space working vectors.

For XDiag `eigs_lanczos`, the relevant facts are:

- there is no `ncv` Krylov-basis parameter;
- Lanczos iterations are performed twice;
- the returned `eigenvectors` storage has shape `D × neigvals`;
- for `neigvals = 4`, the returned eigenvector storage alone is four full Hilbert-space vectors.

The script should report both pre-Lanczos estimates for real and complex state storage, then after Lanczos inspect the actual vector element type and report the matching estimate. This avoids hiding the possible factor-of-two difference between `Float64` and `ComplexF64` state vectors.

The script should report at least:

```text
Hilbert dimension D
State element type estimate: Float64 and ComplexF64 before Lanczos; actual eltype after Lanczos
Bytes per full vector
Lanczos recurrence working vectors: 3
Returned eigenvectors: 4
Initial/random vector estimate: 1
Estimated persistent full-space vectors: 8
Estimated persistent Lanczos/vector memory
Conservative transient full-space vectors: 12
Conservative transient Lanczos/vector memory
```

Formula:

```text
bytes_per_vector = D * sizeof(element_type)
persistent_bytes ≈ D * sizeof(element_type) * (3 + nstates + 1)
conservative_transient_bytes ≈ D * sizeof(element_type) * (3 + 1 + 2*nstates)
```

For `nstates = 4`:

```text
persistent vectors ≈ 8
conservative transient vectors ≈ 12
```

The script should label these as estimates, because exact peak process memory can include implementation temporaries and Julia/XDiag overhead.

## Output

No HDF5 output.

Write a plain text result file with a descriptive name, for example:

```text
mixed_renyi2_U8.0_Lx4_Ly4_beta20.0.txt
```

The text file should include:

- `U`, `Lx`, `Ly`, `N`, `beta`, `nstates = 4`;
- `Nup`, `Ndn`, Hilbert dimension `D`;
- Lanczos vector-memory estimates described above;
- the four lowest energies;
- the four normalized thermal weights;
- total trace check `Tr(rho_A)`;
- total purity `Tr(rho_A^2)`;
- Renyi entropy `S2`;
- sector table with `NupA`, `NdnA`, `NupB`, `NdnB`, `dimA`, `dimB`, sector trace, and sector purity.

The script should also print the same high-level summary to stdout.

## Caveats

- This design assumes the product-basis `Electron(N, Nup, Ndn)` block. If symmetry-reduced blocks are introduced, the product-state indexing method must be revised.
- Dense sector RDM blocks are acceptable for this script, but large lattices may still be limited by Lanczos vector memory and sector-matrix allocations.
- The memory report is an estimate for full-space vector storage, not a guaranteed upper bound on total process memory.
