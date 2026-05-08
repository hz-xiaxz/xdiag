# Memory-Safe Renyi-2 Hubbard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compute second-order Renyi entropy for the Hubbard-model ground state in XDiag.jl without materializing a full dense reduced density matrix.

**Architecture:** Keep this small project as a single Julia script, but replace the dense-RDM spin-chain example in `hubbard.jl` with focused Hubbard utilities. The Renyi path will enumerate fixed `(nupA, ndnA)` sectors, build only one sector coefficient matrix at a time, choose the smaller Gram matrix, enforce memory guards, print a summary, and save a dependency-free text results file.

**Tech Stack:** Julia 1.12, XDiag.jl v0.4.1, LinearAlgebra, Printf, Test from the Julia standard library.

---

## File structure

- Modify `Project.toml`
  - Add the stdlib `Test` dependency so `Pkg.test()` can run explicit tests.
- Modify `hubbard.jl`
  - Keep `LatticeBond`, `square_lattice`, and `ham`.
  - Remove the old dense-RDM spin-chain code path, the unused `HDF5` import, and the undefined `say_hello()` call.
  - Add memory-estimation helpers.
  - Add Hubbard product-state generation helpers.
  - Add sector-wise Renyi-2 purity computation.
  - Add print/save output helpers.
  - Add a default `main()` for `2x2`, `U=8.0`, `A_sites=[1,2]`.
- Create `test/runtests.jl`
  - Include `hubbard.jl` without running `main()`.
  - Test combinatorial dimensions, product-state reconstruction order, memory guard behavior, and Renyi-2 on a known product state.

## Task 1: Make `hubbard.jl` importable and remove unsupported output dependency

**Files:**
- Modify: `Project.toml`
- Modify: `hubbard.jl`
- Create: `test/runtests.jl`

- [ ] **Step 1: Write the failing import test**

Create `test/runtests.jl` with this content:

```julia
using Test

include(joinpath(@__DIR__, "..", "hubbard.jl"))

@testset "script import" begin
    @test isdefined(Main, :ham)
    @test isdefined(Main, :square_lattice)
end
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL because `hubbard.jl` imports `HDF5` even though `HDF5` is not in `Project.toml`, and/or because including the file executes `main()`.

- [ ] **Step 3: Add the `Test` stdlib dependency**

Replace `Project.toml` with:

```toml
[deps]
Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
XDiag = "3edaab83-692e-476a-bab5-541af84d25fc"
```

- [ ] **Step 4: Make `hubbard.jl` safe to include**

In `hubbard.jl`:

1. Delete this import:

```julia
using HDF5
```

2. Delete the old dense-RDM helper functions and spin-chain/HDF5 code:

```julia
function push_ProductState!(ps1, psA, psB)
    for sub in psA
        push!(ps1, String(sub))
    end
    for sub in psB
        push!(ps1, String(sub))
    end
    return
end

function Create_RDM(RDM, vstate, Block, BlockA, BlockB)
    for (i, p1) in enumerate(BlockA)
        for (j, p2) in enumerate(BlockA)
            for (k, p3) in enumerate(BlockB)
                p1aux = ProductState()
                p2aux = ProductState()
                push_ProductState!(p1aux, p1, p3)
                push_ProductState!(p2aux, p2, p3)
                id1 = index(Block, p1aux)
                id2 = index(Block, p2aux)
                RDM[j, i] += vstate[id2] * conj(vstate[id1])
            end
        end
    end
    return
end

function getVnE(RDM)
    vne = 0
    p = eigvals(Hermitian(RDM))
    for i in p
        if i > 1.0e-14
            vne -= i * log(i)
        end
    end
    return vne
end

function main()
    Lx = 4
    Ly = 4
    ops = ham(8.0, Lx, Ly)
    N = Lx * Ly
    block = Electron(N, N ÷ 2, N ÷ 2)
    e0, gs = eig0(ops, block)

    vstate = vector(gs)

    for Na in 1:div(N, 2)
        Nb = N - Na
        blockA = Electron(N÷2, N ÷ 4, N ÷ 4)
        blockB = Electron(N÷2, N ÷ 4, N ÷ 4)
        RDM = zeros(ComplexF64, (dim(blockA), dim(blockA)))
        Create_RDM(RDM, vstate, block, blockA, blockB)
        vne[Na, 1] = Na
        vne[Na, 2] = getVnE(RDM)
    end
    filename = @sprintf("EE_XXX_model.Nsites.%d.Delta.%d.outfile.h5", N, Delta)
    return h5open(filename, "w") do file
        write(file, "vne", vne)
    end
end

main()
```

3. Replace the existing `main(U::Float64, Lx::Int64, Ly::Int64)` and bottom-level execution with this temporary minimal version:

```julia
function main(U::Float64 = 8.0, Lx::Int64 = 2, Ly::Int64 = 2)
    N = Lx * Ly
    ops = ham(U, Lx, Ly)
    block = Electron(N, N ÷ 2, N ÷ 2)
    set_verbosity(2)
    e0, psi0 = eig0(ops, block)
    @printf("E0 = %.12f\n", e0)
    return e0, psi0
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
```

- [ ] **Step 5: Run the import test to verify it passes**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS for the `script import` test. The Hubbard solver must not run during test file inclusion.

- [ ] **Step 6: Commit**

```bash
git add Project.toml hubbard.jl test/runtests.jl
git commit -m "Prepare Hubbard script for testing"
```

## Task 2: Add memory estimation and sector metadata helpers

**Files:**
- Modify: `hubbard.jl`
- Modify: `test/runtests.jl`

- [ ] **Step 1: Add failing tests for dimensions and memory estimates**

Append to `test/runtests.jl`:

```julia
@testset "memory planning" begin
    @test electron_sector_dim(4, 2, 2) == 36
    @test electron_sector_dim(16, 8, 8) == binomial(16, 8)^2
    @test complex_matrix_bytes(3, 5) == 3 * 5 * sizeof(ComplexF64)

    sectors = renyi_sector_metadata(4, 2, 2, [1, 2])
    @test length(sectors) == 9
    @test sectors[1].nupA == 0
    @test sectors[1].ndnA == 0
    @test sectors[end].nupA == 2
    @test sectors[end].ndnA == 2
    @test maximum(s.max_gram_bytes for s in sectors) <= complex_matrix_bytes(4, 4)
end
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL with `UndefVarError: electron_sector_dim not defined`.

- [ ] **Step 3: Implement metadata helpers**

Add this code after `ham` in `hubbard.jl`:

```julia
struct RenyiSector
    nupA::Int
    ndnA::Int
    nupB::Int
    ndnB::Int
    dA::Int
    dB::Int
    gram_side::Int
    max_gram_bytes::Int
end

electron_sector_dim(nsites::Int, nup::Int, ndn::Int)::Int = binomial(nsites, nup) * binomial(nsites, ndn)

complex_matrix_bytes(nrow::Int, ncol::Int)::Int = nrow * ncol * sizeof(ComplexF64)

function gibibytes(nbytes::Integer)::Float64
    return Float64(nbytes) / 1024.0^3
end

function renyi_sector_metadata(N::Int, Nup::Int, Ndn::Int, A_sites::Vector{Int})
    NA = length(A_sites)
    NB = N - NA
    sectors = RenyiSector[]

    for nupA in max(0, Nup - NB):min(NA, Nup)
        for ndnA in max(0, Ndn - NB):min(NA, Ndn)
            nupB = Nup - nupA
            ndnB = Ndn - ndnA
            dA = electron_sector_dim(NA, nupA, ndnA)
            dB = electron_sector_dim(NB, nupB, ndnB)
            gram_side = min(dA, dB)
            push!(sectors, RenyiSector(
                nupA,
                ndnA,
                nupB,
                ndnB,
                dA,
                dB,
                gram_side,
                complex_matrix_bytes(gram_side, gram_side),
            ))
        end
    end

    return sectors
end

function assert_memory_budget!(sectors::Vector{RenyiSector}, max_mem_gb::Real)
    max_bytes = maximum(s.max_gram_bytes for s in sectors; init = 0)
    budget_bytes = Int(floor(Float64(max_mem_gb) * 1024.0^3))
    if max_bytes > budget_bytes
        error(@sprintf(
            "Renyi sector allocation %.6f GiB exceeds max_mem_gb %.6f",
            gibibytes(max_bytes),
            Float64(max_mem_gb),
        ))
    end
    return max_bytes
end
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add hubbard.jl test/runtests.jl
git commit -m "Add Renyi memory planning helpers"
```

## Task 3: Add Hubbard product-state basis helpers

**Files:**
- Modify: `hubbard.jl`
- Modify: `test/runtests.jl`

- [ ] **Step 1: Add failing tests for bitmask states and site ordering**

Append to `test/runtests.jl`:

```julia
@testset "product-state helpers" begin
    masks = fixed_popcount_masks(4, 2)
    @test length(masks) == 6
    @test UInt64(0b0011) in masks
    @test UInt64(0b1100) in masks

    configs = electron_configs(2, 1, 1)
    @test length(configs) == 4
    @test (UInt64(0b01), UInt64(0b10)) in configs

    pstate = combined_product_state(
        4,
        [1, 3],
        [2, 4],
        UInt64(0b01),
        UInt64(0b10),
        UInt64(0b10),
        UInt64(0b01),
    )
    @test collect(String(local_state) for local_state in pstate) == ["Up", "Up", "Dn", "Dn"]

    @test full_masks(
        4,
        [1, 3],
        [2, 4],
        UInt64(0b01),
        UInt64(0b10),
        UInt64(0b10),
        UInt64(0b01),
    ) == (UInt64(0b0011), UInt64(0b1100))
end
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL with `UndefVarError: fixed_popcount_masks not defined`.

- [ ] **Step 3: Implement product-state helpers**

Add this code after `assert_memory_budget!` in `hubbard.jl`:

```julia
function fixed_popcount_masks(nsites::Int, nparticles::Int)
    masks = UInt64[]
    if nparticles < 0 || nparticles > nsites
        return masks
    end
    limit = UInt64(1) << nsites
    for mask in UInt64(0):(limit - UInt64(1))
        if count_ones(mask) == nparticles
            push!(masks, mask)
        end
    end
    return masks
end

function electron_configs(nsites::Int, nup::Int, ndn::Int)
    configs = Vector{Tuple{UInt64, UInt64}}()
    up_masks = fixed_popcount_masks(nsites, nup)
    dn_masks = fixed_popcount_masks(nsites, ndn)
    for up in up_masks
        for dn in dn_masks
            push!(configs, (up, dn))
        end
    end
    return configs
end

function site_label(has_up::Bool, has_dn::Bool)::String
    if has_up && has_dn
        return "UpDn"
    elseif has_up
        return "Up"
    elseif has_dn
        return "Dn"
    else
        return "Emp"
    end
end

function full_masks(
    N::Int,
    A_sites::Vector{Int},
    B_sites::Vector{Int},
    upA::UInt64,
    dnA::UInt64,
    upB::UInt64,
    dnB::UInt64,
)
    up_full = UInt64(0)
    dn_full = UInt64(0)

    for (local_idx, site) in enumerate(A_sites)
        bit = UInt64(1) << (local_idx - 1)
        full_bit = UInt64(1) << (site - 1)
        if (upA & bit) != 0
            up_full |= full_bit
        end
        if (dnA & bit) != 0
            dn_full |= full_bit
        end
    end

    for (local_idx, site) in enumerate(B_sites)
        bit = UInt64(1) << (local_idx - 1)
        full_bit = UInt64(1) << (site - 1)
        if (upB & bit) != 0
            up_full |= full_bit
        end
        if (dnB & bit) != 0
            dn_full |= full_bit
        end
    end

    return up_full, dn_full
end

function product_state_from_masks(N::Int, up_full::UInt64, dn_full::UInt64)
    labels = String[]
    for site in 1:N
        bit = UInt64(1) << (site - 1)
        push!(labels, site_label((up_full & bit) != 0, (dn_full & bit) != 0))
    end
    return ProductState(labels)
end

function combined_product_state(
    N::Int,
    A_sites::Vector{Int},
    B_sites::Vector{Int},
    upA::UInt64,
    dnA::UInt64,
    upB::UInt64,
    dnB::UInt64,
)
    up_full, dn_full = full_masks(N, A_sites, B_sites, upA, dnA, upB, dnB)
    return product_state_from_masks(N, up_full, dn_full)
end

function complement_sites(N::Int, A_sites::Vector{Int})
    A_set = Set(A_sites)
    return [site for site in 1:N if !(site in A_set)]
end
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add hubbard.jl test/runtests.jl
git commit -m "Add Hubbard product-state helpers"
```

## Task 4: Implement exact sector-wise Renyi-2 purity

**Files:**
- Modify: `hubbard.jl`
- Modify: `test/runtests.jl`

- [ ] **Step 1: Add failing Renyi-2 tests on known product states**

Append to `test/runtests.jl`:

```julia
@testset "sector-wise Renyi purity" begin
    N = 4
    Nup = 2
    Ndn = 2
    block = Electron(N, Nup, Ndn)
    psi = zeros(ComplexF64, dim(block))

    product = ProductState(["Up", "Dn", "Up", "Dn"])
    psi[index(block, product)] = 1.0 + 0.0im

    result = renyi2_entropy(psi, block, N, Nup, Ndn, [1, 2]; max_mem_gb = 1.0e-6)
    @test isapprox(result.purity, 1.0; atol = 1.0e-12)
    @test isapprox(result.S2, 0.0; atol = 1.0e-12)
    @test result.max_renyi_bytes <= complex_matrix_bytes(4, 4)
    @test length(result.sectors) == 9

    too_small = 1.0e-12
    @test_throws ErrorException renyi2_entropy(psi, block, N, Nup, Ndn, [1, 2]; max_mem_gb = too_small)
end
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL with `UndefVarError: renyi2_entropy not defined`.

- [ ] **Step 3: Implement sector-wise purity**

Add this code after `complement_sites` in `hubbard.jl`:

```julia
struct RenyiResult
    purity::Float64
    S2::Float64
    max_renyi_bytes::Int
    sectors::Vector{RenyiSector}
end

function sector_coefficient_matrix(
    psi::AbstractVector{<:Complex},
    block,
    N::Int,
    A_sites::Vector{Int},
    B_sites::Vector{Int},
    sector::RenyiSector,
)
    A_configs = electron_configs(length(A_sites), sector.nupA, sector.ndnA)
    B_configs = electron_configs(length(B_sites), sector.nupB, sector.ndnB)
    coeffs = zeros(ComplexF64, length(A_configs), length(B_configs))

    for (ia, (upA, dnA)) in enumerate(A_configs)
        for (ib, (upB, dnB)) in enumerate(B_configs)
            pstate = combined_product_state(N, A_sites, B_sites, upA, dnA, upB, dnB)
            coeffs[ia, ib] = psi[index(block, pstate)]
        end
    end

    return coeffs
end

function sector_purity(coeffs::Matrix{ComplexF64})::Float64
    dA, dB = size(coeffs)
    if dA <= dB
        gram = coeffs * coeffs'
    else
        gram = coeffs' * coeffs
    end
    return real(sum(abs2, gram))
end

function renyi2_entropy(
    psi::AbstractVector{<:Complex},
    block,
    N::Int,
    Nup::Int,
    Ndn::Int,
    A_sites::Vector{Int};
    max_mem_gb::Real = 1.0,
)
    unique_A_sites = unique(A_sites)
    if length(unique_A_sites) != length(A_sites)
        error("A_sites contains duplicate site indices")
    end
    if any(site -> site < 1 || site > N, A_sites)
        error("A_sites must be between 1 and N")
    end

    B_sites = complement_sites(N, A_sites)
    sectors = renyi_sector_metadata(N, Nup, Ndn, A_sites)
    max_bytes = assert_memory_budget!(sectors, max_mem_gb)

    purity = 0.0
    for sector in sectors
        coeffs = sector_coefficient_matrix(psi, block, N, A_sites, B_sites, sector)
        purity += sector_purity(coeffs)
    end

    if purity <= 0.0
        error("Computed non-positive purity $(purity)")
    end

    return RenyiResult(purity, -log(purity), max_bytes, sectors)
end
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add hubbard.jl test/runtests.jl
git commit -m "Compute Renyi purity by particle sectors"
```

## Task 5: Add result printing and dependency-free saving

**Files:**
- Modify: `hubbard.jl`
- Modify: `test/runtests.jl`

- [ ] **Step 1: Add failing tests for result saving**

Append to `test/runtests.jl`:

```julia
@testset "result saving" begin
    sectors = renyi_sector_metadata(4, 2, 2, [1, 2])
    result = RenyiResult(0.5, log(2.0), maximum(s.max_gram_bytes for s in sectors), sectors)
    path = tempname() * ".txt"
    save_renyi_result(path; Lx = 2, Ly = 2, U = 8.0, N = 4, Nup = 2, Ndn = 2,
        A_sites = [1, 2], E0 = -1.23, state_vector_bytes = 36 * sizeof(ComplexF64), result = result)
    text = read(path, String)
    @test occursin("Lx = 2", text)
    @test occursin("Ly = 2", text)
    @test occursin("U = 8.0", text)
    @test occursin("A_sites = [1, 2]", text)
    @test occursin("purity = 0.5", text)
    @test occursin("S2 = ", text)
    @test occursin("sector nupA ndnA nupB ndnB dA dB gram_side max_gram_bytes", text)
    rm(path; force = true)
end
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL with `UndefVarError: save_renyi_result not defined`.

- [ ] **Step 3: Implement print/save helpers**

Add this code after `renyi2_entropy` in `hubbard.jl`:

```julia
function state_vector_bytes(dim_full::Integer)::Int
    return dim_full * sizeof(ComplexF64)
end

function print_renyi_result(;
    Lx::Int,
    Ly::Int,
    U::Real,
    N::Int,
    Nup::Int,
    Ndn::Int,
    A_sites::Vector{Int},
    E0::Real,
    state_vector_bytes::Integer,
    result::RenyiResult,
)
    @printf("Hubbard Renyi-2 result\n")
    @printf("  Lx = %d, Ly = %d, U = %.12g\n", Lx, Ly, Float64(U))
    @printf("  N = %d, Nup = %d, Ndn = %d\n", N, Nup, Ndn)
    @printf("  A_sites = %s\n", string(A_sites))
    @printf("  E0 = %.12f\n", Float64(E0))
    @printf("  state_vector_memory = %.6f GiB\n", gibibytes(state_vector_bytes))
    @printf("  max_renyi_allocation = %.6f GiB\n", gibibytes(result.max_renyi_bytes))
    @printf("  purity = %.16g\n", result.purity)
    @printf("  S2 = %.16g\n", result.S2)
    return nothing
end

function save_renyi_result(
    path::AbstractString;
    Lx::Int,
    Ly::Int,
    U::Real,
    N::Int,
    Nup::Int,
    Ndn::Int,
    A_sites::Vector{Int},
    E0::Real,
    state_vector_bytes::Integer,
    result::RenyiResult,
)
    open(path, "w") do io
        println(io, "Lx = ", Lx)
        println(io, "Ly = ", Ly)
        println(io, "U = ", Float64(U))
        println(io, "N = ", N)
        println(io, "Nup = ", Nup)
        println(io, "Ndn = ", Ndn)
        println(io, "A_sites = ", A_sites)
        println(io, "E0 = ", Float64(E0))
        println(io, "hilbert_dim = ", electron_sector_dim(N, Nup, Ndn))
        println(io, "state_vector_bytes = ", state_vector_bytes)
        println(io, "state_vector_gib = ", gibibytes(state_vector_bytes))
        println(io, "max_renyi_bytes = ", result.max_renyi_bytes)
        println(io, "max_renyi_gib = ", gibibytes(result.max_renyi_bytes))
        println(io, "purity = ", result.purity)
        println(io, "S2 = ", result.S2)
        println(io)
        println(io, "sector nupA ndnA nupB ndnB dA dB gram_side max_gram_bytes")
        for sector in result.sectors
            println(io, join((
                sector.nupA,
                sector.ndnA,
                sector.nupB,
                sector.ndnB,
                sector.dA,
                sector.dB,
                sector.gram_side,
                sector.max_gram_bytes,
            ), " "))
        end
    end
    return path
end
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add hubbard.jl test/runtests.jl
git commit -m "Save Renyi calculation metadata"
```

## Task 6: Wire the default 2x2 U=8 calculation

**Files:**
- Modify: `hubbard.jl`
- Modify: `test/runtests.jl`

- [ ] **Step 1: Add failing test for default output path**

Append to `test/runtests.jl`:

```julia
@testset "default output path" begin
    @test default_output_path(2, 2, 8.0, [1, 2]) == "renyi2_hubbard_Lx2_Ly2_U8_A1-2.txt"
    @test default_output_path(4, 4, 8.5, [1, 2, 5, 6]) == "renyi2_hubbard_Lx4_Ly4_U8.5_A1-2-5-6.txt"
end
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: FAIL with `UndefVarError: default_output_path not defined`.

- [ ] **Step 3: Implement final `main`**

Replace the temporary `main` at the bottom of `hubbard.jl` with:

```julia
function compact_number(x::Real)::String
    text = @sprintf("%.12g", Float64(x))
    return replace(text, "+" => "", ".0" => "")
end

function default_output_path(Lx::Int, Ly::Int, U::Real, A_sites::Vector{Int})::String
    A_label = join(A_sites, "-")
    return @sprintf("renyi2_hubbard_Lx%d_Ly%d_U%s_A%s.txt", Lx, Ly, compact_number(U), A_label)
end

function main(;
    U::Float64 = 8.0,
    Lx::Int = 2,
    Ly::Int = 2,
    A_sites::Vector{Int} = [1, 2],
    max_mem_gb::Float64 = 1.0,
    output_path::String = default_output_path(Lx, Ly, U, A_sites),
)
    N = Lx * Ly
    Nup = N ÷ 2
    Ndn = N ÷ 2

    ops = ham(U, Lx, Ly)
    block = Electron(N, Nup, Ndn)
    dim_full = dim(block)
    state_bytes = state_vector_bytes(dim_full)

    sectors = renyi_sector_metadata(N, Nup, Ndn, A_sites)
    max_renyi_bytes = assert_memory_budget!(sectors, max_mem_gb)

    @printf("Planning calculation:\n")
    @printf("  Hilbert dimension = %d\n", dim_full)
    @printf("  State vector memory = %.6f GiB\n", gibibytes(state_bytes))
    @printf("  Max Renyi allocation = %.6f GiB\n", gibibytes(max_renyi_bytes))

    set_verbosity(2)
    E0, psi0 = eig0(ops, block)
    psi = vector(psi0)

    result = renyi2_entropy(psi, block, N, Nup, Ndn, A_sites; max_mem_gb = max_mem_gb)
    print_renyi_result(
        Lx = Lx,
        Ly = Ly,
        U = U,
        N = N,
        Nup = Nup,
        Ndn = Ndn,
        A_sites = A_sites,
        E0 = E0,
        state_vector_bytes = state_bytes,
        result = result,
    )
    save_renyi_result(
        output_path;
        Lx = Lx,
        Ly = Ly,
        U = U,
        N = N,
        Nup = Nup,
        Ndn = Ndn,
        A_sites = A_sites,
        E0 = E0,
        state_vector_bytes = state_bytes,
        result = result,
    )
    @printf("  saved = %s\n", output_path)

    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 5: Run the default calculation**

Run:

```bash
julia --project=. hubbard.jl
```

Expected: command completes for `2x2`, prints planning metadata and a Hubbard Renyi-2 result, and creates:

```text
renyi2_hubbard_Lx2_Ly2_U8_A1-2.txt
```

- [ ] **Step 6: Inspect the saved result file**

Run:

```bash
julia --project=. -e 'path="renyi2_hubbard_Lx2_Ly2_U8_A1-2.txt"; @assert isfile(path); text=read(path,String); @assert occursin("purity = ", text); @assert occursin("S2 = ", text); print(text)'
```

Expected: file includes `Lx`, `Ly`, `U`, `A_sites`, `E0`, `hilbert_dim`, `state_vector_bytes`, `max_renyi_bytes`, `purity`, `S2`, and the sector table.

- [ ] **Step 7: Commit**

```bash
git add hubbard.jl test/runtests.jl renyi2_hubbard_Lx2_Ly2_U8_A1-2.txt
git commit -m "Run default Hubbard Renyi calculation"
```

## Task 7: Final verification and review handoff

**Files:**
- No planned code changes unless verification fails.

- [ ] **Step 1: Run full tests**

Run:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Expected: PASS.

- [ ] **Step 2: Run default calculation again**

Run:

```bash
julia --project=. hubbard.jl
```

Expected: PASS and saved result file is regenerated.

- [ ] **Step 3: Check git status**

Run:

```bash
git status --short
```

Expected: no uncommitted changes except intentionally untracked environment files if the user did not want them committed.

- [ ] **Step 4: Request code review**

Use the `requesting-code-review` skill. Ask the reviewer to focus on:

- correctness of sector-wise Renyi-2 purity;
- memory-budget enforcement;
- product-state site ordering;
- whether any dense full-RDM allocation remains;
- whether default output contains all metadata from the spec.

- [ ] **Step 5: Address review findings**

If the reviewer finds issues, use the `receiving-code-review` skill before making changes. After fixes, rerun:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. hubbard.jl
```

Expected: both commands pass.

- [ ] **Step 6: Commit review fixes if any**

If review fixes were made:

```bash
git add hubbard.jl test/runtests.jl renyi2_hubbard_Lx2_Ly2_U8_A1-2.txt
git commit -m "Address Renyi implementation review"
```

## Plan self-review

- Spec coverage: The plan covers the default `2x2`, `U=8.0`, adjacent-site subsystem, exact sector-wise purity, no dense full RDM, memory guards, print/save output, sector metadata, and the caveat that the full XDiag product basis is used.
- Placeholder scan: The plan contains no `TBD`, no deferred error handling, and no steps that ask for tests without giving test code.
- Type consistency: `RenyiSector`, `RenyiResult`, `renyi2_entropy`, `save_renyi_result`, and `default_output_path` are introduced before use in later tasks.
