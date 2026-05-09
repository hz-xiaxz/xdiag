using LinearAlgebra
using Printf
using XDiag

# XDiag v0.4.1 provides ProductState iteration and size(::ProductState)::Int,
# but not length(::ProductState). Julia collection/indexing helpers for iterators
# query length, so provide the narrow compatibility method here.
if !hasmethod(Base.length, Tuple{ProductState})
    Base.length(p::ProductState) = Base.size(p)
end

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
    shifted = @. Float64(energies) - Float64(e0)
    raw = @. exp(-Float64(beta) * shifted)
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

struct LatticeBond
    s1::Int64
    x1::Float64
    y1::Float64
    s2::Int64
    x2::Float64
    y2::Float64
end

function square_lattice(Lx::Int, Ly::Int)
    bonds = LatticeBond[]

    for x1 in 1:Lx, y1 in 1:Ly
        s1 = (x1 - 1) * Ly + y1
        for (x2, y2) in ((mod(x1, Lx) + 1, y1), (x1, mod(y1, Ly) + 1))
            s2 = (x2 - 1) * Ly + y2
            sites = reduce(hcat, ([s1, x1, y1], [s2, x2, y2]))
            sites = sites[:, sortperm(sites[1, :])]
            push!(bonds, LatticeBond(sites[:, 1]..., sites[:, 2]...))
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

struct RenyiSector
    nupA::Int
    ndnA::Int
    nupB::Int
    ndnB::Int
    dimA::Int
    dimB::Int
end

struct RenyiSectorStats
    nupA::Int
    ndnA::Int
    nupB::Int
    ndnB::Int
    dimA::Int
    dimB::Int
    trace::Float64
    purity::Float64
end

function electron_sector_dim(nsites::Int, nup::Int, ndn::Int)::Int
    if nup < 0 || ndn < 0 || nup > nsites || ndn > nsites
        return 0
    end
    return binomial(nsites, nup) * binomial(nsites, ndn)
end

function renyi_sector_metadata(N::Int, Nup::Int, Ndn::Int, A_sites::Vector{Int})
    NA = length(A_sites)
    NB = N - NA
    sectors = RenyiSector[]

    for nupA in max(0, Nup - NB):min(NA, Nup)
        for ndnA in max(0, Ndn - NB):min(NA, Ndn)
            nupB = Nup - nupA
            ndnB = Ndn - ndnA
            push!(sectors, RenyiSector(
                nupA,
                ndnA,
                nupB,
                ndnB,
                electron_sector_dim(NA, nupA, ndnA),
                electron_sector_dim(NB, nupB, ndnB),
            ))
        end
    end

    return sectors
end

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
    for up in fixed_popcount_masks(nsites, nup)
        for dn in fixed_popcount_masks(nsites, ndn)
            push!(configs, (up, dn))
        end
    end
    return configs
end

function complement_sites(N::Int, A_sites::Vector{Int})
    A_set = Set(A_sites)
    return [site for site in 1:N if !(site in A_set)]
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

function validate_subsystem!(N::Int, A_sites::Vector{Int})
    !isempty(A_sites) || error("A_sites must not be empty")
    length(unique(A_sites)) == length(A_sites) || error("A_sites contains duplicate site indices")
    all(site -> 1 <= site <= N, A_sites) || error("A_sites must be between 1 and N")
    return nothing
end

function sector_coefficient_matrix(
    psi::AbstractVector,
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
            coeffs[ia, ib] = ComplexF64(psi[index(block, pstate)])
        end
    end

    return coeffs
end

function mixed_renyi2_for_states(
    state_vectors::AbstractVector,
    weights::AbstractVector{<:Real},
    block,
    N::Int,
    Nup::Int,
    Ndn::Int,
    A_sites::Vector{Int},
)
    length(state_vectors) == length(weights) || error("number of states must match number of weights")
    validate_subsystem!(N, A_sites)

    B_sites = complement_sites(N, A_sites)
    sectors = renyi_sector_metadata(N, Nup, Ndn, A_sites)
    sector_stats = RenyiSectorStats[]
    total_trace = 0.0
    total_purity = 0.0

    for sector in sectors
        amplitudes = [
            sector_coefficient_matrix(psi, block, N, A_sites, B_sites, sector)
            for psi in state_vectors
        ]
        stats = mixed_rho_stats_from_amplitudes(amplitudes, weights)
        total_trace += stats.trace
        total_purity += stats.purity
        push!(sector_stats, RenyiSectorStats(
            sector.nupA,
            sector.ndnA,
            sector.nupB,
            sector.ndnB,
            sector.dimA,
            sector.dimB,
            stats.trace,
            stats.purity,
        ))
    end

    return (; trace = total_trace, purity = total_purity, sectors = sector_stats)
end

function low_energy_state_data(ops, block, nstates::Int)
    nstates > 0 || error("nstates must be positive")
    result = eigs_lanczos(ops, block; neigvals = nstates)
    eigenvector_matrix = matrix(result.eigenvectors)
    actual_memory = lanczos_memory_estimate(size(eigenvector_matrix, 1), nstates, eltype(eigenvector_matrix))
    available_states = min(nstates, size(eigenvector_matrix, 2), length(result.eigenvalues))
    available_states == nstates || error("Lanczos returned only $(available_states) states, expected $(nstates)")

    energies = Float64.(result.eigenvalues[1:nstates])
    state_vectors = [ComplexF64.(eigenvector_matrix[:, idx]) for idx in 1:nstates]
    return (; energies, state_vectors, actual_memory)
end

function low_energy_states(ops, block, nstates::Int)
    data = low_energy_state_data(ops, block, nstates)
    return data.energies, data.state_vectors
end

function default_A_sites(N::Int)
    return collect(1:(N ÷ 2))
end

format_sites(sites::AbstractVector{<:Integer}) = join(sites, ",")

function print_lanczos_memory_estimate(io::IO, label::AbstractString, memory::LanczosMemoryEstimate)
    println(io, label, " estimate element type\t", memory.element_type_name)
    println(io, label, " estimate bytes per element\t", memory.bytes_per_element)
    println(io, label, " estimate bytes per full vector\t", memory.bytes_per_vector)
    println(io, "Estimated persistent full-space vectors\t", memory.persistent_vectors)
    println(io, "Estimated persistent full-space bytes\t", memory.persistent_bytes)
    println(io, "Estimated persistent full-space GiB\t", format_gib(memory.persistent_bytes))
    println(io, "Conservative transient full-space vectors\t", memory.conservative_transient_vectors)
    println(io, "Conservative transient full-space bytes\t", memory.conservative_transient_bytes)
    println(io, "Conservative transient full-space GiB\t", format_gib(memory.conservative_transient_bytes))
    return nothing
end


function print_mixed_renyi2_result(io::IO, result)
    println(io, "Hubbard mixed-state Renyi2")
    println(io, "No HDF5 output")
    println(io, "U\t", result.U)
    println(io, "Lx\t", result.Lx)
    println(io, "Ly\t", result.Ly)
    println(io, "beta\t", result.beta)
    println(io, "nstates\t", result.nstates)
    println(io, "N\t", result.N)
    println(io, "Nup\t", result.Nup)
    println(io, "Ndn\t", result.Ndn)
    println(io, "A_sites\t", format_sites(result.A_sites))
    println(io, "B_sites\t", format_sites(result.B_sites))
    println(io, "Hilbert dimension\t", result.dim_full)
    println(io, "Lanczos memory estimates\tfull-vector storage estimates")
    print_lanczos_memory_estimate(io, "Float64", result.float64_memory)
    print_lanczos_memory_estimate(io, "ComplexF64", result.complexf64_memory)
    print_lanczos_memory_estimate(io, "Actual Lanczos vector", result.actual_memory)
    println(io, "trace\t", result.trace)
    println(io, "purity\t", result.purity)
    println(io, "Renyi2\t", result.renyi2)
    println(io)

    println(io, "state\tenergy\tweight")
    for idx in eachindex(result.energies)
        println(io, idx, "\t", result.energies[idx], "\t", result.weights[idx])
    end
    println(io)

    println(io, "NupA\tNdnA\tNupB\tNdnB\tdimA\tdimB\ttrace\tpurity")
    for sector in result.sectors
        println(io, join((
            sector.nupA,
            sector.ndnA,
            sector.nupB,
            sector.ndnB,
            sector.dimA,
            sector.dimB,
            sector.trace,
            sector.purity,
        ), "\t"))
    end

    return nothing
end

function save_mixed_renyi2_result(path::AbstractString, result)
    open(path, "w") do io
        print_mixed_renyi2_result(io, result)
    end

    return path
end

function run_main(args::AbstractVector{<:AbstractString} = ARGS; output_dir::AbstractString = pwd())
    cfg = parse_cli_args(args)
    N = cfg.Lx * cfg.Ly
    Nup = N ÷ 2
    Ndn = N ÷ 2
    A_sites = default_A_sites(N)
    B_sites = complement_sites(N, A_sites)

    ops = hubbard_hamiltonian(cfg.U, cfg.Lx, cfg.Ly)
    block = Electron(N, Nup, Ndn)
    dim_full = dim(block)
    float64_memory = lanczos_memory_estimate(dim_full, cfg.nstates, Float64)
    complexf64_memory = lanczos_memory_estimate(dim_full, cfg.nstates, ComplexF64)

    low_energy = low_energy_state_data(ops, block, cfg.nstates)
    energies = low_energy.energies
    state_vectors = low_energy.state_vectors
    actual_memory = low_energy.actual_memory
    weights = thermal_weights(energies, cfg.beta)
    mixed_stats = mixed_renyi2_for_states(state_vectors, weights, block, N, Nup, Ndn, A_sites)
    renyi2 = renyi2_from_purity(mixed_stats.purity)

    result = (; U = cfg.U,
        Lx = cfg.Lx,
        Ly = cfg.Ly,
        beta = cfg.beta,
        nstates = cfg.nstates,
        N,
        Nup,
        Ndn,
        A_sites,
        B_sites,
        dim_full,
        memory = complexf64_memory,
        float64_memory,
        complexf64_memory,
        actual_memory,
        energies,
        weights,
        trace = mixed_stats.trace,
        purity = mixed_stats.purity,
        renyi2,
        sectors = mixed_stats.sectors)

    mkpath(output_dir)
    path = joinpath(output_dir, output_filename(cfg.U, cfg.Lx, cfg.Ly, cfg.beta))
    save_mixed_renyi2_result(path, result)
    return result, path
end

function main(args::AbstractVector{<:AbstractString} = ARGS)
    result, path = run_main(args)
    print_mixed_renyi2_result(stdout, result)
    @printf("Renyi2 = %.16g\n", result.renyi2)
    @printf("Saved text output = %s\n", path)
    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
