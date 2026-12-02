#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
            exit(1); \
        } \
    } while(0)

template<int TILE_SIZE>
__global__ void matMulTiled(const double* A, const double* B, double* C, int N) {
    __shared__ double As[TILE_SIZE][TILE_SIZE];
    __shared__ double Bs[TILE_SIZE][TILE_SIZE];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    double sum = 0.0;
    int numTiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; ++t) {
        int aCol = t * TILE_SIZE + tx;
        if (row < N && aCol < N)
            As[ty][tx] = A[row * N + aCol];
        else
            As[ty][tx] = 0.0;

        int bRow = t * TILE_SIZE + ty;
        if (bRow < N && col < N)
            Bs[ty][tx] = B[bRow * N + col];
        else
            Bs[ty][tx] = 0.0;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

void launchKernel(const double* d_A, const double* d_B, double* d_C, int N, int blockSize) {
    dim3 block(blockSize, blockSize);
    dim3 grid((N + blockSize - 1) / blockSize, (N + blockSize - 1) / blockSize);

    switch (blockSize) {
        case 8:  matMulTiled<8><<<grid, block>>>(d_A, d_B, d_C, N); break;
        case 16: matMulTiled<16><<<grid, block>>>(d_A, d_B, d_C, N); break;
        case 32: matMulTiled<32><<<grid, block>>>(d_A, d_B, d_C, N); break;
        default:
            std::cerr << "Неподдерживаемый размер блока: " << blockSize << std::endl;
            exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<double> readMatrix(const std::string& filename, int& size) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Не удалось открыть файл: " << filename << std::endl;
        exit(1);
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
        if (!row.empty()) matrix.push_back(row);
    }

    if (matrix.empty()) {
        std::cerr << "Файл пуст: " << filename << std::endl;
        exit(1);
    }

    size = matrix.size();
    std::vector<double> flat(size * size);
    for (int i = 0; i < size; ++i) {
        if ((int)matrix[i].size() != size) {
            std::cerr << "Некорректная матрица в файле: " << filename << std::endl;
            exit(1);
        }
        for (int j = 0; j < size; ++j) {
            flat[i * size + j] = matrix[i][j];
        }
    }
    return flat;
}

void writeMatrix(const std::string& filename, const std::vector<double>& matrix, int N) {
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
    file.close();
}

int main(int argc, char* argv[]) {
    int N = 1000;
    int blockSize = 16;

    if (argc > 1) N = std::atoi(argv[1]);
    if (argc > 2) blockSize = std::atoi(argv[2]);

    std::string fileA = "data/matrix_A_" + std::to_string(N) + ".txt";
    std::string fileB = "data/matrix_B_" + std::to_string(N) + ".txt";
    std::string fileC = "results/matrix_C_" + std::to_string(N) + "_" + std::to_string(blockSize) + ".txt";

    int N_A = 0, N_B = 0;
    auto h_A = readMatrix(fileA, N_A);
    auto h_B = readMatrix(fileB, N_B);

    if (N_A != N_B) {
        std::cerr << "Размеры матриц не совпадают! A: " << N_A << ", B: " << N_B << std::endl;
        return 1;
    }
    N = N_A;

    std::vector<double> h_C(N * N, 0.0);
    size_t bytes = (size_t)N * N * sizeof(double);

    double *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    launchKernel(d_A, d_B, d_C, N, blockSize);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    double duration = milliseconds / 1000.0;

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    long long operations = (long long)N * N * N;
    std::cout << N << "," << blockSize << "," << duration << "," << operations << std::endl;

    writeMatrix(fileC, h_C, N);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}