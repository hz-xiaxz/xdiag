using LinearAlgebra
using XDiag
using HDF5
using Printf
using OhMyThreads

"""Struct for lattice sites"""
struct LatticeBond
    s1::Int64
    x1::Float64
    y1::Float64
    s2::Int64
    x2::Float64
    y2::Float64
end

"""Returns list of all bonds on the square lattice"""
function square_lattice(Lx::Int, Ly::Int; xperiodic = true, yperiodic = true)

    bonds = Vector{LatticeBond}()

    for x1 in 1:Lx, y1 in 1:Ly
        s1 = (x1 - 1) * Ly + y1
        for (x2, y2) in [(mod(x1, Lx) + 1, y1), (x1, mod(y1, Ly) + 1)]
            s2 = (x2 - 1) * Ly + y2
            set = reduce(hcat, [[s1, x1, y1], [s2, x2, y2]])
            set = set[:, sortperm(set[1, :])]     # sort according to s1 and s2
            b = LatticeBond(set[:, 1]..., set[:, 2]...)
            push!(bonds, b)
        end
    end
    return bonds
end

"""Returns the Hamiltonian for the Hubbard model"""
function ham(U::Float64, Lx::Int64, Ly::Int64)

    lattice = square_lattice(Lx, Ly)
    ops = OpSum()

    for b in lattice # hopping term
        ops += "t" * Op("Hop", [b.s1, b.s2])     # both for spin up and down
    end

    ops += "U" * Op("HubbardU")     # applies Hubbard interaction over the entire lattice

    ops["t"] = 1.0
    ops["U"] = U

    return ops

end

function push_ProductState!(ps1, psA, psB)
    for sub in psA
        push!(ps1, String(sub))
    end
    for sub in psB
        push!(ps1, String(sub))
    end
    return
end

function Create_RDM(RDM, vstate, Block, BlockA, BlockB) #Function to construct the RDM
    NA = dim(BlockA)
    NB = dim(BlockB)

    # 1. 预先提取子系统A和B构成的系数矩阵 W，大小为 NA x NB
    # W[i, k] 存放的是 |a_i, b_k> 对应在 vstate 中的复数系数
    W = zeros(ComplexF64, NA, NB)

    # 2. 多线程并行构建 W 矩阵 (O(NA * NB) 复杂度)

    for (i, p1) in enumerate(BlockA)

        for (k, p3) in enumerate(BlockB)
            p_aux = ProductState()
            push_ProductState!(p_aux, p1, p3)

            id = index(Block, p_aux)
            W[i, k] = vstate[id]
        end
    end

    # 3. 使用 Julia 底层极度优化的 BLAS (多线程矩阵乘法) 直接获得 RDM
    # RDM = W * W^dagger
    # 等价于 RDM[j, i] = sum_k W[j, k] * conj(W[i, k])
    mul!(RDM, W, W')

    # for (i, p1) in enumerate(BlockA)
    #     for (j, p2) in enumerate(BlockA)
    #         for p3 in BlockB
    #             p1aux = ProductState()
    #             p2aux = ProductState()
    #             push_ProductState!(p1aux, p1, p3)
    #             push_ProductState!(p2aux, p2, p3)
    #             id1 = index(Block, p1aux)
    #             id2 = index(Block, p2aux)
    #             RDM[j, i] += vstate[id2] * conj(vstate[id1])
    #         end
    #     end
    # end
    return
end

function getVnE(RDM) #Returns the eigenvalues used to compute entanglement entropy.
    @show "Calculating eigenvalues of RDM for Renyi Entropy..."
    return real.(eigvals(Hermitian(RDM))) #FULL ED in the RDM
end

function main()
    Lx = 4
    Ly = 4
    ops = ham(8.0, Lx, Ly) # create the Hamiltonian
    N = Lx * Ly
    block = Electron(N, N ÷ 2, N ÷ 2) # Hilbert space with nup = ndn
    set_verbosity(2)
    e0, gs = eig0(ops, block) # get GS with Lanczos
    @show "got ground state!"

    vstate = vector(gs)
    @show "normalzie"
    vstate ./= norm(vstate)
    eigenvalues = Float64[]
    sector_data = Float64[]
    Na = div(N, 2) # size of subsystem A
    Nb = N - Na
    Nup = div(N, 2)
    Ndown = div(N, 2)
    for Nupa in 0:Na
        for Ndowna in 0:Na
            Nupb = Nup - Nupa
            Ndownb = Ndown - Ndowna
            if Nupb < 0 || Nupb > Nb || Ndownb < 0 || Ndownb > Nb
                continue
            end
            blockA = Electron(Na, Nupa, Ndowna)
            blockB = Electron(Nb, Nupb, Ndownb)
            RDM = zeros(ComplexF64, (dim(blockA), dim(blockA)))
            @show "Calculating RDM for sector Nupa=$Nupa Ndowna=$Ndowna with size: $(dim(blockA)) x $(dim(blockA))..."
            Create_RDM(RDM, vstate, block, blockA, blockB)
            p = getVnE(RDM)
            for ev in p
                push!(eigenvalues, ev)
            end
            sector_trace = real(tr(RDM))
            sector_purity = sum(ev^2 for ev in p if ev > 1.0e-14)
            push!(sector_data, Nupa, Ndowna, Nupb, Ndownb, dim(blockA), dim(blockB), sector_trace, sector_purity)
        end
    end
    positive_eigenvalues = [ev for ev in eigenvalues if ev > 1.0e-14]
    total_trace = sum(eigenvalues) # 检查所有特征值的总和是否为 1，确保 RDM 的正确性
    total_purity = sum(ev^2 for ev in positive_eigenvalues)
    renyi = -log(total_purity)
    von_neumann = -sum(ev * log(ev) for ev in positive_eigenvalues)
    sector_matrix = permutedims(reshape(sector_data, 8, :))
    @show total_trace
    @show total_purity
    @show von_neumann
    filename = @sprintf("EE_XXX_model.Nsites.%d.outfile.h5", N)
    h5open(filename, "w") do file
        write(file, "renyi", renyi)
        write(file, "von_neumann", von_neumann)
        write(file, "trace", total_trace)
        write(file, "purity", total_purity)
        write(file, "sector_data", sector_matrix)
    end
    @show renyi
    return open("EE_Hubbard_Lx$(Lx)_Ly$(Ly).txt", "w") do io
        @printf(io, "trace\t%.16f\n", total_trace)
        @printf(io, "purity\t%.16f\n", total_purity)
        @printf(io, "Renyi2\t%.16f\n", renyi)
        @printf(io, "VonNeumann\t%.16f\n", von_neumann)
        @printf(io, "Nupa\tNdowna\tNupb\tNdownb\tdimA\tdimB\ttrace\tpurity\n")
        for row in eachrow(sector_matrix)
            @printf(io, "%d\t%d\t%d\t%d\t%d\t%d\t%.16e\t%.16e\n",
                Int(row[1]), Int(row[2]), Int(row[3]), Int(row[4]),
                Int(row[5]), Int(row[6]), row[7], row[8])
        end
    end
end

main()
