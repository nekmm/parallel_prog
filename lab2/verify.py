import numpy as np
import os
import sys

def load_matrix(filepath):
    if not os.path.exists(filepath):
        print(f"Ошибка: Файл не найден: {filepath}")
        sys.exit(1)
    return np.loadtxt(filepath)

def verify(N=1000, THREADS=4):
    file_A = f"data/matrix_A_{N}.txt"
    file_B = f"data/matrix_B_{N}.txt"
    file_C_cpp = f"results/matrix_C_{N}_{THREADS}.txt"

    print("=" * 50)
    print("Верификация результатов")
    print("=" * 50)
    print(f"Размер: {N}x{N}, потоков: {THREADS}")

    A = load_matrix(file_A)
    B = load_matrix(file_B)
    C_cpp = load_matrix(file_C_cpp)

    if A.shape != (N, N) or B.shape != (N, N):
        print(f"Ошибка: размеры исходных матриц: A{A.shape}, B{B.shape}")
        sys.exit(1)
    if C_cpp.shape != (N, N):
        print(f"Ошибка: размер результата C++: {C_cpp.shape}")
        sys.exit(1)

    C_python = np.dot(A, B)
    is_correct = np.allclose(C_cpp, C_python, rtol=1e-5, atol=1e-8)

    if is_correct:
        print("\nВерификация пройдена успешно!")
    else:
        print("\nВерификация не пройдена!")
        diff = np.abs(C_cpp - C_python)
        print(f"  Max diff: {diff.max():.6e}, Mean diff: {diff.mean():.6e}")
        sys.exit(1)
    print("=" * 50)

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    verify(N, T)