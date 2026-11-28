import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_results(df):
    os.makedirs("plots", exist_ok=True)

    # 1. Время выполнения от размера матрицы
    plt.figure(figsize=(10, 6))
    for procs in df['Processes'].unique():
        subset = df[df['Processes'] == procs]
        plt.plot(subset['Size'], subset['Time_sec'], marker='o', label=f'{procs} процессов')

    plt.title('Зависимость времени выполнения от размера матрицы (MPI)')
    plt.xlabel('Размер матрицы (N x N)')
    plt.ylabel('Время выполнения (сек)')
    plt.legend()
    plt.grid(True)
    plt.savefig('plots/time_vs_size_mpi.png')
    plt.close()

    # 2. Время от количества процессов (для максимального размера)
    max_size = df['Size'].max()
    subset = df[df['Size'] == max_size].sort_values('Processes')

    plt.figure(figsize=(10, 6))
    plt.plot(subset['Processes'], subset['Time_sec'], marker='s', color='red')
    plt.title(f'Зависимость времени выполнения от количества процессов (N={max_size})')
    plt.xlabel('Количество MPI-процессов')
    plt.ylabel('Время выполнения (сек)')
    plt.xticks(subset['Processes'])
    plt.grid(True)
    plt.savefig('plots/time_vs_processes_mpi.png')
    plt.close()

    # 3. Ускорение
    plt.figure(figsize=(10, 6))
    base_time = subset[subset['Processes'] == 1]['Time_sec'].values[0]
    speedup = base_time / subset['Time_sec']
    plt.plot(subset['Processes'], speedup, marker='^', color='green', label='Ускорение (MPI)')
    plt.plot(subset['Processes'], subset['Processes'], '--', color='gray', label='Идеальное ускорение')
    plt.title(f'Ускорение от распараллеливания MPI (N={max_size})')
    plt.xlabel('Количество MPI-процессов')
    plt.ylabel('Ускорение (S = T1 / Tp)')
    plt.legend()
    plt.grid(True)
    plt.savefig('plots/speedup_mpi.png')
    plt.close()

    print("Графики сохранены в папку 'plots'")

if __name__ == "__main__":
    df = pd.read_csv("experiment_results_mpi.csv")
    plot_results(df)