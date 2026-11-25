#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <omp.h>
#include <string>
#include <sstream>
#include <cstdlib>

using Matrix = std::vector<double>;

Matrix readMatrix(const std::string& filename, int& size) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Не удалось открыть файл: " << filename << std::endl;
        exit(1);
    }

    std::vector<std::vector<double>> rows;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<double> row;
        std::stringstream ss(line);
        double val;
        while (ss >> val) row.push_back(val);
        rows.push_back(row);
    }

    if (rows.empty()) {
        std::cerr << "Файл пуст: " << filename << std::endl;
        exit(1);
    }

    size = rows.size();
    Matrix flat(size * size);
    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            flat[i * size + j] = rows[i][j];
    return flat;
}

void writeMatrix(const std::string& filename, const Matrix& matrix, int N) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Не удалось создать файл: " << filename << std::endl;
        exit(1);
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            file << matrix[i * N + j] << (j == N - 1 ? "" : " ");
        }
        file << "\n";
    }
}

int main(int argc, char* argv[]) {
    int N = 1000;
    int num_threads = omp_get_max_threads();

    if (argc > 1) N = std::atoi(argv[1]);
    if (argc > 2) num_threads = std::atoi(argv[2]);

    omp_set_num_threads(num_threads);

    std::string fileA = "data/matrix_A_" + std::to_string(N) + ".txt";
    std::string fileB = "data/matrix_B_" + std::to_string(N) + ".txt";
    std::string fileC = "results/matrix_C_" + std::to_string(N) + "_" +
                        std::to_string(num_threads) + ".txt";

    int N_A = 0, N_B = 0;
    Matrix A = readMatrix(fileA, N_A);
    Matrix B = readMatrix(fileB, N_B);

    if (N_A != N_B) {
        std::cerr << "Размеры матриц не совпадают!" << std::endl;
        return 1;
    }
    N = N_A;

    Matrix C(N * N, 0.0);

    double start_time = omp_get_wtime();


    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = A[i * N + k];
            const double* b_row = &B[k * N];
            double* c_row = &C[i * N];
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }

    double end_time = omp_get_wtime();
    double duration = end_time - start_time;

    long long operations = (long long)N * N * N;
    std::cout << N << "," << num_threads << "," << duration << ","
              << operations << std::endl;

    writeMatrix(fileC, C, N);
    return 0;
}