#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <mpi.h>
#include <string>
#include <sstream>
#include <cstdlib>
#include <sys/stat.h> 

std::vector<std::vector<double>> readMatrix(const std::string& filename, int& size) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Не удалось открыть файл: " << filename << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    std::vector<std::vector<double>> matrix;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<double> row;
        std::stringstream ss(line);
        double val;
        while (ss >> val) {
            row.push_back(val);
        }
        matrix.push_back(row);
    }
    if (matrix.empty()) {
        std::cerr << "Файл пуст: " << filename << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    size = matrix.size();
    return matrix;
}

void writeMatrix(const std::string& filename, const std::vector<std::vector<double>>& matrix) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Не удалось создать файл: " << filename << std::endl;
        return;
    }
    for (const auto& row : matrix) {
        for (size_t j = 0; j < row.size(); ++j) {
            file << row[j] << (j == row.size() - 1 ? "" : " ");
        }
        file << "\n";
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size_procs);

    int N = 1000;
    if (argc > 1) N = std::atoi(argv[1]);

    std::vector<std::vector<double>> A, B, C;
    std::vector<double> B_flat; 

    if (rank == 0) {
        mkdir("results", 0777); // Создаем папку results, если её нет
        
        std::string fileA = "data/matrix_A_" + std::to_string(N) + ".txt";
        std::string fileB = "data/matrix_B_" + std::to_string(N) + ".txt";
        
        int N_A, N_B;
        A = readMatrix(fileA, N_A);
        B = readMatrix(fileB, N_B);

        if (N_A != N_B || N_A != N) {
            std::cerr << "Размеры матриц не совпадают или не равны заданному N!" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        
        B_flat.resize(N * N);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                B_flat[i * N + j] = B[i][j];
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    B_flat.resize(N * N);
    MPI_Bcast(B_flat.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int rows_per_proc = N / size_procs;
    int remainder = N % size_procs;
    
    std::vector<int> sendcounts(size_procs), displs(size_procs);
    int offset = 0;
    for (int i = 0; i < size_procs; ++i) {
        int rows = rows_per_proc + (i < remainder ? 1 : 0);
        sendcounts[i] = rows * N; 
        displs[i] = offset;
        offset += sendcounts[i];
    }

    std::vector<double> A_flat;
    if (rank == 0) {
        A_flat.resize(N * N);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                A_flat[i * N + j] = A[i][j];
    }

    // Защита от случая, когда процессов больше, чем строк
    int local_rows = sendcounts[rank] / N;
    std::vector<double> A_local(local_rows * N > 0 ? local_rows * N : 1);
    
    MPI_Scatterv(rank == 0 ? A_flat.data() : nullptr, 
                 sendcounts.data(), displs.data(), MPI_DOUBLE,
                 A_local.data(), local_rows * N, MPI_DOUBLE, 
                 0, MPI_COMM_WORLD);

    std::vector<double> C_local(local_rows * N, 0.0);

    for (int i = 0; i < local_rows; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = A_local[i * N + k];
            if (a_ik == 0.0) continue;
            for (int j = 0; j < N; ++j) {
                C_local[i * N + j] += a_ik * B_flat[k * N + j];
            }
        }
    }

    std::vector<double> C_flat;
    if (rank == 0) C_flat.resize(N * N);

    MPI_Gatherv(C_local.data(), local_rows * N, MPI_DOUBLE,
                rank == 0 ? C_flat.data() : nullptr, 
                sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double end_time = MPI_Wtime();
    double duration = end_time - start_time;

    if (rank == 0) {
        long long operations = (long long)N * N * N;
        std::cout << N << "," << size_procs << "," << duration << "," << operations << std::endl;

        C.resize(N, std::vector<double>(N));
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                C[i][j] = C_flat[i * N + j];

        std::string fileC = "results/matrix_C_mpi_" + std::to_string(N) + "_" + std::to_string(size_procs) + ".txt";
        writeMatrix(fileC, C);
    }

    MPI_Finalize();
    return 0;
}