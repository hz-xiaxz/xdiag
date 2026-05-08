using LinearAlgebra
using XDiag
using HDF5
using Printf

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

function getVnE(RDM) #Function to compute the entanglement entropy.
    vne = 0
    p = eigvals(Hermitian(RDM)) #FULL ED in the RDM
    for i in p
        if i > 1.0e-14
            vne -= log(i^2)
        end
    end
    return vne
end

function main()
    Lx = 4
    Ly = 4
    ops = ham(8.0, Lx, Ly) # create the Hamiltonian
    N = Lx * Ly
    block = Electron(N, N ÷ 2, N ÷ 2) # Hilbert space with nup = ndn
    e0, gs = eig0(ops, block) # get GS with Lanczos

    vstate = vector(gs)

    for Na in 1:div(N, 2)
        Nb = N - Na
        blockA = Electron(N÷2, N ÷ 4, N ÷ 4) # Spin1/2 Block full
        blockB = Electron(N÷2, N ÷ 4, N ÷ 4) # Spin1/2 Block full
        RDM = zeros(ComplexF64, (dim(blockA), dim(blockA)))
        Create_RDM(RDM, vstate, block, blockA, blockB)
        vne[Na, 1] = Na
        vne[Na, 2] = getVnE(RDM)
    end
    filename = @sprintf("EE_XXX_model.Nsites.%d.outfile.h5", N) 
    return h5open(filename, "w") do file
        write(file, "vne", vne)
    end
end

