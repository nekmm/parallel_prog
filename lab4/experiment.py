import subprocess
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

SIZES = [100, 300, 500, 800, 1000]
BLOCK_SIZES = [8, 16, 32] 

def generate_data(size):
    fileA = f"data/matrix_A_{size}.txt"
    fileB = f"data/matrix_B_{size}.txt"
    if not os.path.exists(fileA):
        print(f"Генерация матриц размера {size}...")
        A = np.random.rand(size, size) * 10
        B = np.random.rand(size, size) * 10
        np.savetxt(fileA, A, fmt='%.4f')
        np.savetxt(fileB, B, fmt='%.4f')

def run_experiments():
    results = []
    binary = "./matrix_mult.exe" if os.name == "nt" else "./matrix_mult"
    
    os.makedirs("results", exist_ok=True)

    if not os.path.exists(binary):
        print("Компиляция CUDA программы...")
        subprocess.run(["nvcc", "-O3", "-arch=sm_120", "matrix_mult.cu", "-o", "matrix_mult.exe"], check=True)

    for size in SIZES:
        generate_data(size)
        
        for block_size in BLOCK_SIZES:
            print(f"Запуск: Размер={size}, Блок={block_size}x{block_size}")
            
            result = subprocess.run(
                [binary, str(size), str(block_size)],
                capture_output=True, text=True
            )
            try:
                output = result.stdout.strip().split(',')
                if len(output) == 4:
                    n = int(output[0])
                    bs = int(output[1])
                    time_sec = float(output[2])
                    ops = int(output[3])
                    
                    if time_sec > 0:
                        gflops = (2 * ops) / (time_sec * 1e9)
                    else:
                        gflops = 0.0

                    results.append({
                        "Size": n,
                        "BlockSize": bs,
                        "Time_sec": time_sec,
                        "Operations": ops,
                        "GFLOPS": gflops
                    })
            except Exception as e:
                print(f"Ошибка парсинга: {e}, вывод: {result.stdout}")

    df = pd.DataFrame(results)
    df.to_csv("results/experiment_results_cuda.csv", index=False)
    print("\nРезультаты сохранены в results/experiment_results_cuda.csv")
    return df

def plot_results(df):
    if df.empty:
        print("Нет данных для построения графиков.")
        return
        
    os.makedirs("results/plots", exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    for block_size in df['BlockSize'].unique():
        subset = df[df['BlockSize'] == block_size]
        plt.plot(subset['Size'], subset['Time_sec'], marker='o', label=f'Блок {block_size}x{block_size}')
    plt.title('Зависимость времени выполнения от размера матрицы (CUDA)')
    plt.xlabel('Размер матрицы (N x N)')
    plt.ylabel('Время выполнения (сек)')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/plots/time_vs_size_cuda.png')
    plt.close()

    max_size = df['Size'].max()
    subset = df[df['Size'] == max_size]
    
    plt.figure(figsize=(10, 6))
    plt.plot(subset['BlockSize'], subset['Time_sec'], marker='s', color='red')
    plt.title(f'Зависимость времени выполнения от размера блока (N={max_size})')
    plt.xlabel('Размер блока (blockSize x blockSize)')
    plt.ylabel('Время выполнения (сек)')
    plt.xticks(subset['BlockSize'])
    plt.grid(True)
    plt.savefig('results/plots/time_vs_block_size_cuda.png')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.plot(subset['BlockSize'], subset['GFLOPS'], marker='^', color='green')
    plt.title(f'Производительность (GFLOPS) от размера блока (N={max_size})')
    plt.xlabel('Размер блока (blockSize x blockSize)')
    plt.ylabel('GFLOPS')
    plt.xticks(subset['BlockSize'])
    plt.grid(True)
    plt.savefig('results/plots/gflops_vs_block_size_cuda.png')
    plt.close()

    base_block = subset['BlockSize'].min()
    base_time = subset[subset['BlockSize'] == base_block]['Time_sec'].values[0]
    speedup = base_time / subset['Time_sec']
    
    plt.figure(figsize=(10, 6))
    plt.plot(subset['BlockSize'], speedup, marker='o', color='purple', label=f'Ускорение относительно блока {base_block}x{base_block}')
    plt.title(f'Ускорение от конфигурации блоков (N={max_size})')
    plt.xlabel('Размер блока (blockSize x blockSize)')
    plt.ylabel('Ускорение')
    plt.xticks(subset['BlockSize'])
    plt.legend()
    plt.grid(True)
    plt.savefig('results/plots/speedup_cuda.png')
    plt.close()

    print("Графики сохранены в results/plots/")

if __name__ == "__main__":
    df = run_experiments()
    plot_results(df)