# Mixed-State Renyi-2 Hubbard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a separate Julia script that computes mixed-state Renyi-2 entropy from the four lowest periodic Hubbard states with thermal weights at default `beta = 20.0`, without HDF5 output.

**Architecture:** Add one standalone script, `hubbard_mixed_renyi2.jl`, that contains the Hubbard Hamiltonian, Lanczos call, thermal weighting, first-half subsystem partial trace, text output, and Lanczos vector-memory estimates. Add focused tests in `test/runtests.jl` for pure helper logic and a small `2x2` end-to-end smoke run so the script remains safe to include and verify.

**Tech Stack:** Julia 1.12, XDiag.jl v0.4.1, LinearAlgebra, Printf, Test standard library.

---

## File structure

- Create `hubbard_mixed_renyi2.jl`
  - Standalone executable script.
  - No `using HDF5` and no HDF5 writes.
  - Defines CLI parsing, thermal weights, Lanczos memory estimates, Hubbard Hamiltonian, sector RDM accumulation, text output, and guarded `run_main`.
- Create or replace `test/runtests.jl`
  - Includes `hubbard_mixed_renyi2.jl` without running the full calculation during import.
  - Tests helper functions first.
  - Adds a small `2x2` XDiag smoke test after the executable path exists.
- Do not modify `hubbard.jl` for this feature.
- Do not modify `Project.toml`; `Test`, `LinearAlgebra`, and `Printf` are standard libraries, and `XDiag` is already in the project.

## Task 1: Add helper-level tests first

**Files:**
- Create: `test/runtests.jl`

- [ ] **Step 1: Create the initial failing tests**

Create `test/runtests.jl` with this exact content:

```julia
using Test

include(joinpath(@__DIR__, "..", "hubbard_mixed_renyi2.jl"))

@testset "CLI parsing" begin
    cfg = parse_cli_args(String[])
    @test cfg.U == 8.0
    @test cfg.Lx == 4
    @test cfg.Ly == 4
    @test cfg.beta == 20.0
    @test cfg.nstates == 4

    cfg2 = parse_cli_args(["-2.0", "2", "4", "20.0"])
    @test cfg2.U == -2.0
    @test cfg2.Lx == 2
    @test cfg2.Ly == 4
    @test cfg2.beta == 20.0
    @test cfg2.nstates == 4

    @test_throws ErrorException parse_cli_args(["1.0", "4", "4", "20.0", "extra"])
    @test_throws ErrorException parse_cli_args(["1.0", "0", "4", "20.0"])
    @test_throws ErrorException parse_cli_args(["1.0", "4", "4", "-1.0"])
end

@testset "thermal weights" begin
    @test thermal_weights([1.0, 2.0, 3.0, 4.0], 0.0) ≈ fill(0.25, 4)

    w = thermal_weights([1.0, 2.0, 3.0, 4.0], 20.0)
    @test sum(w) ≈ 1.0
    @test w[1] > 0.999999997
    @test w[2] < 3.0e-9
    @test w[1] > w[2] > w[3] > w[4]
end

@testset "Lanczos memory estimates" begin
    est = lanczos_memory_estimate(100, 4, Float64)
    @test est.bytes_per_element == 8
    @test est.bytes_per_vector == 800
    @test est.persistent_vectors == 8
    @test est.persistent_bytes == 6400
    @test est.conservative_transient_vectors == 12
    @test est.conservative_transient_bytes == 9600

    cest = lanczos_memory_estimate(100, 4, ComplexF64)
    @test cest.bytes_per_element == 16
    @test cest.bytes_per_vector == 1600
    @test cest.persistent_bytes == 12800
    @test cest.conservative_transient_bytes == 19200
end

@testset "mixed RDM math" begin
    W1 = ComplexF64[1 0; 0 0]
    W2 = ComplexF64[0 0; 0 1]
    stats = mixed_rho_stats_from_amplitudes([W1, W2], [0.5, 0.5])
    @test stats.trace ≈ 1.0
    @test stats.purity ≈ 0.5
    @test renyi2_from_purity(stats.purity) ≈ log(2)

    bell = ComplexF64[1 / sqrt(2) 0; 0 1 / sqrt(2)]
    bell_stats = mixed_rho_stats_from_amplitudes([bell], [1.0])
    @test bell_stats.trace ≈ 1.0
    @test bell_stats.purity ≈ 0.5
end

@testset "text filename" begin
    @test output_filename(8.0, 4, 4, 20.0) == "mixed_renyi2_U8.0_Lx4_Ly4_beta20.0.txt"
    @test endswith(output_filename(-2.0, 4, 4, 20.0), ".txt")
    @test !endswith(output_filename(8.0, 4, 4, 20.0), ".h5")
end
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
julia --project=. test/runtests.jl
```

Expected: FAIL because `hubbard_mixed_renyi2.jl` does not exist yet, or because helper functions such as `parse_cli_args` are not defined.

- [ ] **Step 3: Checkpoint**

Run:

```bash
git status --short
```

Expected: `test/runtests.jl` is untracked or modified. Do not commit unless the user explicitly requested commits. If commits were explicitly requested, use:

```bash
git add test/runtests.jl
git commit -m "test: add mixed Renyi helper tests"
```

## Task 2: Implement pure helpers and make the first tests pass

**Files:**
- Create: `hubbard_mixed_renyi2.jl`

- [ ] **Step 1: Create the helper implementation**

Create `hubbard_mixed_renyi2.jl` with this exact content:

```julia
using LinearAlgebra
using Printf
using XDiag

const DEFAULT_U = 8.0
const DEFAULT_LX = 4
const DEFAULT_LY = 4
const DEFAULT_BETA = 20.0
const NSTATES = 4

struct LanczosMemoryEstimate
    element_type_name::String
    bytes_per_element::Int
    bytes_per_vector::Int
    persistent_vectors::Int
    persistent_bytes::Int
    conservative_transient_vectors::Int
    conservative_transient_bytes::Int
end

function parse_cli_args(args::AbstractVector{<:AbstractString})
    length(args) <= 4 || error("Usage: julia --project=. hubbard_mixed_renyi2.jl [U] [Lx] [Ly] [beta]")

    U = length(args) >= 1 ? parse(Float64, args[1]) : DEFAULT_U
    Lx = length(args) >= 2 ? parse(Int, args[2]) : DEFAULT_LX
    Ly = length(args) >= 3 ? parse(Int, args[3]) : DEFAULT_LY
    beta = length(args) >= 4 ? parse(Float64, args[4]) : DEFAULT_BETA

    Lx > 0 || error("Lx must be positive")
    Ly > 0 || error("Ly must be positive")
    beta >= 0 || error("beta must be non-negative")
    iseven(Lx * Ly) || error("half filling requires an even number of lattice sites")

    return (; U, Lx, Ly, beta, nstates = NSTATES)
end

function thermal_weights(energies::AbstractVector{<:Real}, beta::Real)
    !isempty(energies) || error("at least one energy is required")
    beta >= 0 || error("beta must be non-negative")

    e0 = minimum(energies)
    shifted = Float64.(energies) .- Float64(e0)
    raw = exp.(-Float64(beta) .* shifted)
    Z = sum(raw)
    Z > 0 || error("thermal partition weight underflowed to zero")
    return raw ./ Z
end

function lanczos_memory_estimate(D::Integer, nstates::Integer, T::Type)
    D > 0 || error("Hilbert dimension D must be positive")
    nstates > 0 || error("nstates must be positive")

    bytes_per_element = sizeof(T)
    bytes_per_vector = Int(D) * bytes_per_element
    persistent_vectors = 3 + Int(nstates) + 1
    conservative_transient_vectors = 3 + 1 + 2 * Int(nstates)

    return LanczosMemoryEstimate(
        string(T),
        bytes_per_element,
        bytes_per_vector,
        persistent_vectors,
        bytes_per_vector * persistent_vectors,
        conservative_transient_vectors,
        bytes_per_vector * conservative_transient_vectors,
    )
end

bytes_to_gib(nbytes::Integer)::Float64 = Float64(nbytes) / 1024.0^3

function format_gib(nbytes::Integer)
    return @sprintf("%.6f GiB", bytes_to_gib(nbytes))
end

function mixed_rho_stats_from_amplitudes(amplitudes::AbstractVector, weights::AbstractVector{<:Real})
    length(amplitudes) == length(weights) || error("number of amplitude matrices must match number of weights")
    !isempty(amplitudes) || error("at least one amplitude matrix is required")

    dA, dB = size(amplitudes[1])
    rho = zeros(ComplexF64, dA, dA)
    tmp = zeros(ComplexF64, dA, dA)

    for (W, weight) in zip(amplitudes, weights)
        size(W) == (dA, dB) || error("all amplitude matrices must have the same shape")
        mul!(tmp, W, W')
        rho .+= Float64(weight) .* tmp
    end

    return (; trace = real(tr(rho)), purity = real(sum(abs2, rho)), rho)
end

function renyi2_from_purity(purity::Real)
    purity > 0 || error("purity must be positive")
    return -log(Float64(purity))
end

function float_token(x::Real)
    return replace(string(Float64(x)), "-" => "m")
end

function output_filename(U::Real, Lx::Integer, Ly::Integer, beta::Real)
    return @sprintf(
        "mixed_renyi2_U%s_Lx%d_Ly%d_beta%s.txt",
        float_token(U),
        Int(Lx),
        Int(Ly),
        float_token(beta),
    )
end
```

- [ ] **Step 2: Run helper tests**

Run:

```bash
julia --project=. test/runtests.jl
```

Expected: PASS for all current testsets: `CLI parsing`, `thermal weights`, `Lanczos memory estimates`, `mixed RDM math`, and `text filename`.

- [ ] **Step 3: Checkpoint**

Run:

```bash
git status --short
```

Expected: `hubbard_mixed_renyi2.jl` and `test/runtests.jl` are untracked or modified. Do not commit unless the user explicitly requested commits. If commits were explicitly requested, use:

```bash
git add hubbard_mixed_renyi2.jl test/runtests.jl
git commit -m "feat: add mixed Renyi helper functions"
```

## Task 3: Add end-to-end smoke tests

**Files:**
- Modify: `test/runtests.jl`

- [ ] **Step 1: Append the failing smoke test**

Append this exact testset to `test/runtests.jl`:

```julia

@testset "2x2 end-to-end text output" begin
    output_dir = mktempdir()
    result, path = run_main(["1.0", "2", "2", "20.0"]; output_dir)

    @test isfile(path)
    @test endswith(path, ".txt")
    @test isempty(filter(name -> endswith(name, ".h5"), readdir(output_dir)))

    @test result.U == 1.0
    @test result.Lx == 2
    @test result.Ly == 2
    @test result.beta == 20.0
    @test result.nstates == 4
    @test result.trace ≈ 1.0 atol = 1.0e-8
    @test 0.0 < result.purity <= 1.00000001
    @test isfinite(result.renyi2)
    @test length(result.energies) == 4
    @test length(result.weights) == 4
    @test sum(result.weights) ≈ 1.0

    text = read(path, String)
    @test occursin("No HDF5 output", text)
    @test occursin("Estimated persistent full-space vectors\t8", text)
    @test occursin("Conservative transient full-space vectors\t12", text)
    @test occursin("Renyi2", text)
    @test occursin("NupA\tNdnA\tNupB\tNdnB\tdimA\tdimB\ttrace\tpurity", text)
end
```

- [ ] **Step 2: Run tests to verify the new test fails**

Run:

```bash
julia --project=. test/runtests.jl
```

Expected: FAIL with `UndefVarError: run_main not defined`.

- [ ] **Step 3: Checkpoint**

Run:

```bash
git status --short
```

Expected: `test/runtests.jl` is modified. Do not commit unless the user explicitly requested commits. If commits were explicitly requested, use:

```bash
git add test/runtests.jl
git commit -m "test: add mixed Renyi smoke test"
```

## Task 4: Implement the full Lanczos mixed-state script

**Files:**
- Modify: `hubbard_mixed_renyi2.jl`

- [ ] **Step 1: Replace the helper-only script with the complete implementation**

Replace `hubbard_mixed_renyi2.jl` with this exact content:

```julia
using LinearAlgebra
using Printf
using XDiag

const DEFAULT_U = 8.0
const DEFAULT_LX = 4
const DEFAULT_LY = 4
const DEFAULT_BETA = 20.0
const NSTATES = 4

struct LatticeBond
    s1::Int
    x1::Int
    y1::Int
    s2::Int
    x2::Int
    y2::Int
end

struct LanczosMemoryEstimate
    element_type_name::String
    bytes_per_element::Int
    bytes_per_vector::Int
    persistent_vectors::Int
    persistent_bytes::Int
    conservative_transient_vectors::Int
    conservative_transient_bytes::Int
end

struct SectorResult
    nupA::Int
    ndnA::Int
    nupB::Int
    ndnB::Int
    dimA::Int
    dimB::Int
    trace::Float64
    purity::Float64
end

struct MixedRenyiResult
    U::Float64
    Lx::Int
    Ly::Int
    N::Int
    beta::Float64
    nstates::Int
    Nup::Int
    Ndn::Int
    D::Int
    memory_float64::LanczosMemoryEstimate
    memory_complexf64::LanczosMemoryEstimate
    memory_actual::LanczosMemoryEstimate
    energies::Vector{Float64}
    weights::Vector{Float64}
    trace::Float64
    purity::Float64
    renyi2::Float64
    sectors::Vector{SectorResult}
end

function parse_cli_args(args::AbstractVector{<:AbstractString})
    length(args) <= 4 || error("Usage: julia --project=. hubbard_mixed_renyi2.jl [U] [Lx] [Ly] [beta]")

    U = length(args) >= 1 ? parse(Float64, args[1]) : DEFAULT_U
    Lx = length(args) >= 2 ? parse(Int, args[2]) : DEFAULT_LX
    Ly = length(args) >= 3 ? parse(Int, args[3]) : DEFAULT_LY
    beta = length(args) >= 4 ? parse(Float64, args[4]) : DEFAULT_BETA

    Lx > 0 || error("Lx must be positive")
    Ly > 0 || error("Ly must be positive")
    beta >= 0 || error("beta must be non-negative")
    iseven(Lx * Ly) || error("half filling requires an even number of lattice sites")

    return (; U, Lx, Ly, beta, nstates = NSTATES)
end

function square_lattice(Lx::Int, Ly::Int; xperiodic::Bool = true, yperiodic::Bool = true)
    bonds = LatticeBond[]

    for x1 in 1:Lx, y1 in 1:Ly
        s1 = (x1 - 1) * Ly + y1
        neighbors = Tuple{Int, Int}[]

        if x1 < Lx
            push!(neighbors, (x1 + 1, y1))
        elseif xperiodic
            push!(neighbors, (1, y1))
        end

        if y1 < Ly
            push!(neighbors, (x1, y1 + 1))
        elseif yperiodic
            push!(neighbors, (x1, 1))
        end

        for (x2, y2) in neighbors
            s2 = (x2 - 1) * Ly + y2
            left = (s1, x1, y1)
            right = (s2, x2, y2)
            if right[1] < left[1]
                left, right = right, left
            end
            push!(bonds, LatticeBond(left..., right...))
        end
    end

    return bonds
end

function hubbard_hamiltonian(U::Real, Lx::Int, Ly::Int)
    ops = OpSum()

    for bond in square_lattice(Lx, Ly)
        ops += "t" * Op("Hop", [bond.s1, bond.s2])
    end

    ops += "U" * Op("HubbardU")
    ops["t"] = 1.0
    ops["U"] = Float64(U)

    return ops
end

function thermal_weights(energies::AbstractVector{<:Real}, beta::Real)
    !isempty(energies) || error("at least one energy is required")
    beta >= 0 || error("beta must be non-negative")

    e0 = minimum(energies)
    shifted = Float64.(energies) .- Float64(e0)
    raw = exp.(-Float64(beta) .* shifted)
    Z = sum(raw)
    Z > 0 || error("thermal partition weight underflowed to zero")
    return raw ./ Z
end

function lanczos_memory_estimate(D::Integer, nstates::Integer, T::Type)
    D > 0 || error("Hilbert dimension D must be positive")
    nstates > 0 || error("nstates must be positive")

    bytes_per_element = sizeof(T)
    bytes_per_vector = Int(D) * bytes_per_element
    persistent_vectors = 3 + Int(nstates) + 1
    conservative_transient_vectors = 3 + 1 + 2 * Int(nstates)

    return LanczosMemoryEstimate(
        string(T),
        bytes_per_element,
        bytes_per_vector,
        persistent_vectors,
        bytes_per_vector * persistent_vectors,
        conservative_transient_vectors,
        bytes_per_vector * conservative_transient_vectors,
    )
end

bytes_to_gib(nbytes::Integer)::Float64 = Float64(nbytes) / 1024.0^3

function format_gib(nbytes::Integer)
    return @sprintf("%.6f GiB", bytes_to_gib(nbytes))
end

function mixed_rho_stats_from_amplitudes(amplitudes::AbstractVector, weights::AbstractVector{<:Real})
    length(amplitudes) == length(weights) || error("number of amplitude matrices must match number of weights")
    !isempty(amplitudes) || error("at least one amplitude matrix is required")

    dA, dB = size(amplitudes[1])
    rho = zeros(ComplexF64, dA, dA)
    tmp = zeros(ComplexF64, dA, dA)

    for (W, weight) in zip(amplitudes, weights)
        size(W) == (dA, dB) || error("all amplitude matrices must have the same shape")
        mul!(tmp, W, W')
        rho .+= Float64(weight) .* tmp
    end

    return (; trace = real(tr(rho)), purity = real(sum(abs2, rho)), rho)
end

function renyi2_from_purity(purity::Real)
    purity > 0 || error("purity must be positive")
    return -log(Float64(purity))
end

function float_token(x::Real)
    return replace(string(Float64(x)), "-" => "m")
end

function output_filename(U::Real, Lx::Integer, Ly::Integer, beta::Real)
    return @sprintf(
        "mixed_renyi2_U%s_Lx%d_Ly%d_beta%s.txt",
        float_token(U),
        Int(Lx),
        Int(Ly),
        float_token(beta),
    )
end

function append_product_state!(out::ProductState, psA, psB)
    for sub in psA
        push!(out, String(sub))
    end
    for sub in psB
        push!(out, String(sub))
    end
    return out
end

function sector_amplitude_matrix(vstate, block, blockA, blockB)
    W = zeros(ComplexF64, dim(blockA), dim(blockB))

    for (ia, psA) in enumerate(blockA)
        for (ib, psB) in enumerate(blockB)
            full_state = ProductState()
            append_product_state!(full_state, psA, psB)
            W[ia, ib] = vstate[index(block, full_state)]
        end
    end

    return W
end

function mixed_sector_result(block, eigenvectors, weights, Na::Int, Nb::Int, NupA::Int, NdnA::Int, NupB::Int, NdnB::Int)
    blockA = Electron(Na, NupA, NdnA)
    blockB = Electron(Nb, NupB, NdnB)

    rho = zeros(ComplexF64, dim(blockA), dim(blockA))
    tmp = zeros(ComplexF64, dim(blockA), dim(blockA))

    for state_index in 1:length(weights)
        vstate = vector(eigenvectors; n = state_index)
        W = sector_amplitude_matrix(vstate, block, blockA, blockB)
        mul!(tmp, W, W')
        rho .+= weights[state_index] .* tmp
    end

    return SectorResult(
        NupA,
        NdnA,
        NupB,
        NdnB,
        dim(blockA),
        dim(blockB),
        real(tr(rho)),
        real(sum(abs2, rho)),
    )
end

function compute_sector_results(block, eigenvectors, weights, N::Int, Nup::Int, Ndn::Int)
    Na = div(N, 2)
    Nb = N - Na
    sectors = SectorResult[]

    for NupA in max(0, Nup - Nb):min(Na, Nup)
        for NdnA in max(0, Ndn - Nb):min(Na, Ndn)
            NupB = Nup - NupA
            NdnB = Ndn - NdnA
            push!(sectors, mixed_sector_result(block, eigenvectors, weights, Na, Nb, NupA, NdnA, NupB, NdnB))
        end
    end

    return sectors
end

function compute_mixed_renyi2(U::Real, Lx::Integer, Ly::Integer, beta::Real; nstates::Int = NSTATES)
    nstates == NSTATES || error("this script is fixed to nstates = 4")
    N = Int(Lx) * Int(Ly)
    iseven(N) || error("half filling requires an even number of lattice sites")

    Nup = div(N, 2)
    Ndn = div(N, 2)
    block = Electron(N, Nup, Ndn)
    D = dim(block)

    memory_float64 = lanczos_memory_estimate(D, nstates, Float64)
    memory_complexf64 = lanczos_memory_estimate(D, nstates, ComplexF64)

    ops = hubbard_hamiltonian(U, Int(Lx), Int(Ly))
    res = eigs_lanczos(ops, block; neigvals = nstates)

    energies = Float64.(res.eigenvalues)
    weights = thermal_weights(energies, beta)
    actual_vector = vector(res.eigenvectors; n = 1)
    memory_actual = lanczos_memory_estimate(D, nstates, eltype(actual_vector))

    sectors = compute_sector_results(block, res.eigenvectors, weights, N, Nup, Ndn)
    total_trace = sum(sector.trace for sector in sectors)
    total_purity = sum(sector.purity for sector in sectors)
    renyi2 = renyi2_from_purity(total_purity)

    return MixedRenyiResult(
        Float64(U),
        Int(Lx),
        Int(Ly),
        N,
        Float64(beta),
        nstates,
        Nup,
        Ndn,
        D,
        memory_float64,
        memory_complexf64,
        memory_actual,
        energies,
        weights,
        Float64(total_trace),
        Float64(total_purity),
        Float64(renyi2),
        sectors,
    )
end

function write_memory_estimate(io::IO, label::AbstractString, estimate::LanczosMemoryEstimate)
    @printf(io, "%s element type\t%s\n", label, estimate.element_type_name)
    @printf(io, "%s bytes per element\t%d\n", label, estimate.bytes_per_element)
    @printf(io, "%s bytes per full vector\t%d\t%s\n", label, estimate.bytes_per_vector, format_gib(estimate.bytes_per_vector))
    @printf(io, "%s Estimated persistent full-space vectors\t%d\n", label, estimate.persistent_vectors)
    @printf(io, "%s Estimated persistent Lanczos/vector memory\t%d\t%s\n", label, estimate.persistent_bytes, format_gib(estimate.persistent_bytes))
    @printf(io, "%s Conservative transient full-space vectors\t%d\n", label, estimate.conservative_transient_vectors)
    @printf(io, "%s Conservative transient Lanczos/vector memory\t%d\t%s\n", label, estimate.conservative_transient_bytes, format_gib(estimate.conservative_transient_bytes))
end

function write_result(io::IO, result::MixedRenyiResult)
    @printf(io, "No HDF5 output\n")
    @printf(io, "U\t%.16g\n", result.U)
    @printf(io, "Lx\t%d\n", result.Lx)
    @printf(io, "Ly\t%d\n", result.Ly)
    @printf(io, "N\t%d\n", result.N)
    @printf(io, "beta\t%.16g\n", result.beta)
    @printf(io, "nstates\t%d\n", result.nstates)
    @printf(io, "Nup\t%d\n", result.Nup)
    @printf(io, "Ndn\t%d\n", result.Ndn)
    @printf(io, "Hilbert dimension D\t%d\n", result.D)
    @printf(io, "Lanczos recurrence working vectors\t3\n")
    @printf(io, "Returned eigenvectors\t%d\n", result.nstates)
    @printf(io, "Initial/random vector estimate\t1\n")
    @printf(io, "Estimated persistent full-space vectors\t%d\n", result.memory_actual.persistent_vectors)
    @printf(io, "Conservative transient full-space vectors\t%d\n", result.memory_actual.conservative_transient_vectors)
    @printf(io, "\n")

    write_memory_estimate(io, "Float64 estimate", result.memory_float64)
    write_memory_estimate(io, "ComplexF64 estimate", result.memory_complexf64)
    write_memory_estimate(io, "Actual vector estimate", result.memory_actual)
    @printf(io, "\n")

    @printf(io, "state\tenergy\tthermal_weight\n")
    for i in eachindex(result.energies)
        @printf(io, "%d\t%.16e\t%.16e\n", i, result.energies[i], result.weights[i])
    end
    @printf(io, "\n")

    @printf(io, "trace\t%.16e\n", result.trace)
    @printf(io, "purity\t%.16e\n", result.purity)
    @printf(io, "Renyi2\t%.16e\n", result.renyi2)
    @printf(io, "\n")

    @printf(io, "NupA\tNdnA\tNupB\tNdnB\tdimA\tdimB\ttrace\tpurity\n")
    for sector in result.sectors
        @printf(
            io,
            "%d\t%d\t%d\t%d\t%d\t%d\t%.16e\t%.16e\n",
            sector.nupA,
            sector.ndnA,
            sector.nupB,
            sector.ndnB,
            sector.dimA,
            sector.dimB,
            sector.trace,
            sector.purity,
        )
    end
end

function write_result_file(result::MixedRenyiResult; output_dir::AbstractString = pwd())
    path = joinpath(output_dir, output_filename(result.U, result.Lx, result.Ly, result.beta))
    open(path, "w") do io
        write_result(io, result)
    end
    return path
end

function print_pre_lanczos_memory(io::IO, U::Real, Lx::Integer, Ly::Integer, beta::Real; nstates::Int = NSTATES)
    N = Int(Lx) * Int(Ly)
    Nup = div(N, 2)
    Ndn = div(N, 2)
    D = binomial(N, Nup) * binomial(N, Ndn)

    @printf(io, "Preparing mixed-state Renyi-2 calculation\n")
    @printf(io, "U=%g Lx=%d Ly=%d beta=%g nstates=%d\n", Float64(U), Int(Lx), Int(Ly), Float64(beta), nstates)
    @printf(io, "Hilbert dimension D=%d\n", D)
    write_memory_estimate(io, "Pre-Lanczos Float64 estimate", lanczos_memory_estimate(D, nstates, Float64))
    write_memory_estimate(io, "Pre-Lanczos ComplexF64 estimate", lanczos_memory_estimate(D, nstates, ComplexF64))
    @printf(io, "\n")
end

function run_main(args::AbstractVector{<:AbstractString} = ARGS; output_dir::AbstractString = pwd())
    cfg = parse_cli_args(args)
    print_pre_lanczos_memory(stdout, cfg.U, cfg.Lx, cfg.Ly, cfg.beta; nstates = cfg.nstates)

    result = compute_mixed_renyi2(cfg.U, cfg.Lx, cfg.Ly, cfg.beta; nstates = cfg.nstates)
    path = write_result_file(result; output_dir)

    write_result(stdout, result)
    @printf(stdout, "\nWrote %s\n", path)
    return result, path
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_main(ARGS)
end
```

- [ ] **Step 2: Run the full test suite**

Run:

```bash
julia --project=. test/runtests.jl
```

Expected: PASS. The `2x2 end-to-end text output` test may print the small Lanczos summary to stdout.

- [ ] **Step 3: Fix any type issue if `mul!` rejects real matrices in helper tests**

If the `mixed RDM math` test fails with a `mul!` method error, change the two test matrices to be explicitly complex, exactly as below:

```julia
W1 = ComplexF64[1 0; 0 0]
W2 = ComplexF64[0 0; 0 1]
bell = ComplexF64[1 / sqrt(2) 0; 0 1 / sqrt(2)]
```

Then rerun:

```bash
julia --project=. test/runtests.jl
```

Expected: PASS.

- [ ] **Step 4: Checkpoint**

Run:

```bash
git status --short
```

Expected: `hubbard_mixed_renyi2.jl` and `test/runtests.jl` are modified. Do not commit unless the user explicitly requested commits. If commits were explicitly requested, use:

```bash
git add hubbard_mixed_renyi2.jl test/runtests.jl
git commit -m "feat: compute mixed-state Hubbard Renyi2"
```

## Task 5: Manual verification and user-facing run instructions

**Files:**
- Verify: `hubbard_mixed_renyi2.jl`
- Verify: generated `.txt` result files

- [ ] **Step 1: Run a small manual smoke calculation**

Run:

```bash
julia --project=. hubbard_mixed_renyi2.jl 1.0 2 2 20.0
```

Expected:

- stdout includes `No HDF5 output`;
- stdout includes `Estimated persistent full-space vectors` with value `8`;
- stdout includes `Conservative transient full-space vectors` with value `12`;
- stdout includes `Renyi2`;
- a text file named `mixed_renyi2_U1.0_Lx2_Ly2_beta20.0.txt` is created.

- [ ] **Step 2: Confirm no HDF5 file was produced by the new script**

Run:

```bash
git status --short
```

Expected: the new generated output from the manual smoke run ends in `.txt`; the new script did not create a `.h5` file.

- [ ] **Step 3: Document the production command for the requested default**

Use this command for the requested `4x4`, `beta=20`, four-state calculation:

```bash
julia --project=. hubbard_mixed_renyi2.jl 8.0 4 4 20.0
```

Expected before Lanczos begins, the script prints the estimated full-vector memory for `D = binomial(16, 8)^2 = 165636900`:

- Float64 one-vector estimate: about `1.234 GiB`;
- Float64 persistent estimate for 8 vectors: about `9.873 GiB`;
- Float64 conservative transient estimate for 12 vectors: about `14.810 GiB`;
- ComplexF64 one-vector estimate: about `2.468 GiB`;
- ComplexF64 persistent estimate for 8 vectors: about `19.747 GiB`;
- ComplexF64 conservative transient estimate for 12 vectors: about `29.620 GiB`.

Do not require this `4x4` command to finish as part of automated verification, because the user specifically asked only to report Lanczos working-vector memory and not to optimize memory.

- [ ] **Step 4: Final checkpoint**

Run:

```bash
git status --short
```

Expected: source/test changes are visible, plus any generated `.txt` smoke output. Do not commit unless the user explicitly requested commits. If commits were explicitly requested, use:

```bash
git add hubbard_mixed_renyi2.jl test/runtests.jl docs/superpowers/specs/2026-05-09-mixed-state-renyi2-hubbard-design.md docs/superpowers/plans/2026-05-09-mixed-state-renyi2-hubbard.md
git commit -m "Add mixed-state Hubbard Renyi2 script"
```

Do not add generated result files unless the user explicitly asks to version them.
