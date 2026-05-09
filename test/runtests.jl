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

@testset "sector index matrices use Electron blocks" begin
    block = Electron(4, 2, 2)
    blockA = Electron(2, 1, 1)
    blockB = Electron(2, 1, 1)

    indices = sector_index_matrix(block, blockA, blockB)
    @test size(indices) == (dim(blockA), dim(blockB))
    @test eltype(indices) == Int
    @test all(1 .<= indices .<= dim(block))
    @test length(unique(vec(indices))) == length(indices)

    psi = ComplexF64.(1:dim(block))
    coeffs = sector_coefficient_matrix_from_indices(psi, indices)
    @test coeffs == psi[indices]
end

@testset "text filename" begin
    @test output_filename(8.0, 4, 4, 20.0) == "mixed_renyi2_U8.0_Lx4_Ly4_beta20.0.txt"
    @test endswith(output_filename(-2.0, 4, 4, 20.0), ".txt")
    @test !endswith(output_filename(8.0, 4, 4, 20.0), ".h5")
end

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
    @test occursin("N\t4", text)
    @test occursin("Nup\t2", text)
    @test occursin("Ndn\t2", text)
    @test occursin("A_sites\t1,2", text)
    @test occursin("B_sites\t3,4", text)
    @test occursin("Float64 estimate element type\tFloat64", text)
    @test occursin("Float64 estimate bytes per element\t8", text)
    @test occursin("Float64 estimate bytes per full vector\t$(8 * result.dim_full)", text)
    @test occursin("ComplexF64 estimate element type\tComplexF64", text)
    @test occursin("ComplexF64 estimate bytes per element\t16", text)
    @test occursin("ComplexF64 estimate bytes per full vector\t$(16 * result.dim_full)", text)
    @test occursin("Actual Lanczos vector estimate element type\tFloat64", text)
    @test occursin("Actual Lanczos vector estimate bytes per element\t8", text)
    @test occursin("Actual Lanczos vector estimate bytes per full vector\t$(8 * result.dim_full)", text)
    @test occursin("Estimated persistent full-space vectors\t8", text)
    @test occursin("Conservative transient full-space vectors\t12", text)
    @test occursin("Renyi2", text)
    @test occursin("NupA\tNdnA\tNupB\tNdnB\tdimA\tdimB\ttrace\tpurity", text)
end

@testset "CLI stdout includes result summary" begin
    output_dir = mktempdir()
    stdout = cd(output_dir) do
        stdout_path = joinpath(output_dir, "stdout.txt")
        open(stdout_path, "w+") do io
            redirect_stdout(io) do
                main(["1.0", "2", "2", "20.0"])
            end
            seekstart(io)
            read(io, String)
        end
    end

    @test occursin("No HDF5 output", stdout)
    @test occursin("Float64 estimate element type\tFloat64", stdout)
    @test occursin("ComplexF64 estimate element type\tComplexF64", stdout)
    @test occursin("Actual Lanczos vector estimate element type\tFloat64", stdout)
    @test occursin("Estimated persistent full-space vectors\t8", stdout)
    @test occursin("Conservative transient full-space vectors\t12", stdout)
    @test occursin("Renyi2", stdout)
end
