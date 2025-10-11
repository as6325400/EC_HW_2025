import numpy as np
import matplotlib.pyplot as plt
import argparse
from real_value import real_value_ga
from binary import binary_ga
from parser import Config


def parse_draw_arguments():
    """解析 draw.py 專用的參數"""
    parser = argparse.ArgumentParser(description="GA Comparison Plotter")
    parser.add_argument('-n', '--dimension', type=int, default=10, help='The dimension of Schwefel function (default: 10)')
    parser.add_argument('-p', '--population_size', type=int, default=100, help='Number of the population (default: 100)')
    parser.add_argument('-c', '--pc', type=float, default=0.9, help='Probability for the crossover (default: 0.9)')
    parser.add_argument('-m', '--pm', type=float, default=0.01, help='Probability for the mutation (default: 0.01)')
    parser.add_argument('-g', '--generations', type=int, default=1000, help='Max number of generations to terminate (default: 1000)')
    parser.add_argument('-t', '--trials', type=int, default=30, help='Number of trials to average (default: 30)')
    parser.add_argument('-d', '--debug', action='store_true', help='Turn on debug prints (default: false)')

    return parser.parse_args()


def run_multiple_trials(ga_function, config, num_trials=30):
    """執行多次實驗並收集結果"""
    all_best_fitness = []
    all_avg_fitness = []
    
    ga_name = ga_function.__name__
    crossover = config.crossover_method
    print(f"執行 {ga_name} with {crossover}...")
    
    for trial in range(num_trials):
        # 每次使用不同的隨機種子
        config.random_seed = trial
        
        # 執行 GA
        best_solution, best_fitness, history = ga_function(config)
        
        all_best_fitness.append(history['best_fitness'])
        all_avg_fitness.append(history['avg_fitness'])
        
        if (trial + 1) % 10 == 0:
            print(f"  完成 {trial + 1}/{num_trials} 次實驗")
    
    # 轉換為 numpy 陣列並計算平均值和標準差
    all_best_fitness = np.array(all_best_fitness)
    all_avg_fitness = np.array(all_avg_fitness)
    
    mean_best_fitness = np.mean(all_best_fitness, axis=0)
    std_best_fitness = np.std(all_best_fitness, axis=0)
    
    mean_avg_fitness = np.mean(all_avg_fitness, axis=0)
    std_avg_fitness = np.std(all_avg_fitness, axis=0)
    
    return mean_best_fitness, std_best_fitness, mean_avg_fitness, std_avg_fitness


def run_all_experiments(args, num_trials=30):
    """執行所有四組實驗"""
    experiments = [
        ('Binary GA', binary_ga, 'binary', True),   # uniform
        ('Binary GA', binary_ga, 'binary', False),  # 2-point
        ('Real-Valued GA', real_value_ga, 'real', True),   # uniform
        ('Real-Valued GA', real_value_ga, 'real', False),  # whole arithmetic
    ]
    
    results = {}
    
    print("="*60)
    print(f"開始執行 4 組實驗，每組 {num_trials} 次")
    print("="*60)
    
    for ga_name, ga_func, representation, uniform_crossover in experiments:
        # 使用 Config 類別建立配置
        config = Config(
            dimension=args.dimension,
            representation=representation,
            population_size=args.population_size,
            uniform_crossover=uniform_crossover,
            cross_prob=args.pc,
            mut_prob=args.pm,
            num_generations=args.generations,
            random_seed=42,
            debug=args.debug
        )
        
        label = f"{ga_name} ({config.crossover_method})"
        print(f"\n{label}")
        print("-"*60)
        
        mean_best, std_best, mean_avg, std_avg = run_multiple_trials(
            ga_func, config, num_trials
        )
        
        results[label] = {
            'mean_best': mean_best,
            'std_best': std_best,
            'mean_avg': mean_avg,
            'std_avg': std_avg
        }
        
        print(f"  最終最佳適應度: {mean_best[-1]:.6f}")
    
    return results


def generate_filename(args):
    """根據參數生成檔案名稱"""
    filename = f"ga_comparison_n{args.dimension}_p{args.population_size}_c{args.pc}_m{args.pm}_g{args.generations}_t{args.trials}.png"
    return filename


def plot_results(results, args):
    """繪製四條曲線的比較圖"""
    generations = np.arange(args.generations)
    
    # 定義顏色 - 都用實線，顏色區分度更高
    styles = {
        'Binary GA (uniform)': {'color': '#1f77b4', 'linestyle': '-'},      # 深藍色
        'Binary GA (2-point)': {'color': '#ff7f0e', 'linestyle': '-'},      # 橘色
        'Real-Valued GA (uniform)': {'color': '#2ca02c', 'linestyle': '-'}, # 綠色
        'Real-Valued GA (whole arithmetic)': {'color': '#d62728', 'linestyle': '-'}, # 紅色
    }
    
    # 只繪製平均適應度曲線
    plt.figure(figsize=(14, 6))
    
    for label, data in results.items():
        style = styles[label]
        mean_avg = data['mean_avg']
        std_avg = data['std_avg']
        
        plt.plot(generations, mean_avg, 
                color=style['color'], 
                linestyle=style['linestyle'],
                linewidth=2.5, 
                label=label)
        
        # 添加陰影區域
        plt.fill_between(generations, 
                        mean_avg - std_avg, 
                        mean_avg + std_avg, 
                        color=style['color'], 
                        alpha=0.15)
    
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Average Fitness f(x)', fontsize=12)
    
    # 在標題中加入參數資訊
    title = f'Comparison of GA Methods ({args.trials} trials average)\n'
    title += f'N={args.dimension}, Pop={args.population_size}, Pc={args.pc}, Pm={args.pm}, Gen={args.generations}'
    plt.title(title, fontsize=13, fontweight='bold')
    
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 生成檔案名稱並儲存
    filename = generate_filename(args)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n圖表已儲存為 '{filename}'")
    
    # 顯示圖表
    plt.show()


def print_statistics(results):
    """印出所有實驗的統計資訊"""
    print("\n" + "="*70)
    print("最終結果統計:")
    print("="*70)
    print(f"{'方法':<40} {'最終最佳適應度':>15} {'改善幅度':>12}")
    print("-"*70)
    
    for label, data in results.items():
        mean_best = data['mean_best']
        improvement = mean_best[0] - mean_best[-1]
        print(f"{label:<40} {mean_best[-1]:>15.6f} {improvement:>12.6f}")
    
    print("="*70)
    
    # 找出最佳方法
    best_method = min(results.items(), key=lambda x: x[1]['mean_best'][-1])
    print(f"\n最佳方法: {best_method[0]}")
    print(f"最終最佳適應度: {best_method[1]['mean_best'][-1]:.6f}")
    print("="*70)


if __name__ == '__main__':
    # 解析命令列參數
    args = parse_draw_arguments()
    
    # 印出配置
    print("\n實驗配置:")
    print(f"  維度: {args.dimension}")
    print(f"  族群大小: {args.population_size}")
    print(f"  交叉機率: {args.pc}")
    print(f"  突變機率: {args.pm}")
    print(f"  世代數: {args.generations}")
    print(f"  試驗次數: {args.trials}")
    print()
    
    # 執行所有實驗
    results = run_all_experiments(args, args.trials)
    
    # 印出統計資訊
    print_statistics(results)
    
    # 繪製比較圖
    plot_results(results, args)