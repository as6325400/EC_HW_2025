import numpy as np
import matplotlib.pyplot as plt
import argparse
from real_value import real_value_ga
from binary import binary_ga
from parser import Config


def parse_sensitivity_arguments():
    """解析參數敏感度分析的參數"""
    parser = argparse.ArgumentParser(description="GA Parameter Sensitivity Analysis - Crossover Rate")
    parser.add_argument('-n', '--dimension', type=int, default=10, 
                        help='The dimension of Schwefel function (default: 10)')
    parser.add_argument('-p', '--population_size', type=int, default=100, 
                        help='Number of the population (default: 100)')
    parser.add_argument('-m', '--pm', type=float, default=0.01, 
                        help='Fixed mutation probability (default: 0.01)')
    parser.add_argument('-g', '--generations', type=int, default=1000, 
                        help='Max number of generations (default: 1000)')
    parser.add_argument('-t', '--trials', type=int, default=30, 
                        help='Number of trials to average (default: 30)')
    parser.add_argument('--pc_range', type=float, nargs='+', 
                        default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
                        help='Crossover probabilities to test (default: 0.5 0.6 0.7 0.8 0.9 0.95)')
    parser.add_argument('-d', '--debug', action='store_true', 
                        help='Turn on debug prints (default: false)')

    return parser.parse_args()


def run_single_experiment(ga_function, config, num_trials):
    """執行單一參數設定的多次實驗"""
    all_best_fitness = []
    
    for trial in range(num_trials):
        config.random_seed = trial
        best_solution, best_fitness, history = ga_function(config)
        all_best_fitness.append(history['best_fitness'])
    
    all_best_fitness = np.array(all_best_fitness)
    mean_best_fitness = np.mean(all_best_fitness, axis=0)
    std_best_fitness = np.std(all_best_fitness, axis=0)
    
    return mean_best_fitness, std_best_fitness


def run_pc_sensitivity_analysis(args):
    """執行交叉率敏感度分析"""
    
    # 定義四種 GA 方法
    ga_configs = [
        ('Binary GA (uniform)', binary_ga, 'binary', True),
        ('Binary GA (2-point)', binary_ga, 'binary', False),
        ('Real-Valued GA (uniform)', real_value_ga, 'real', True),
        ('Real-Valued GA (whole arithmetic)', real_value_ga, 'real', False),
    ]
    
    results = {name: {} for name, _, _, _ in ga_configs}
    
    print("="*70)
    print(f"交叉率敏感度分析 (固定 Pm={args.pm})")
    print(f"測試交叉率: {args.pc_range}")
    print("="*70)
    
    # 對每種 GA 方法
    for ga_name, ga_func, representation, uniform_crossover in ga_configs:
        print(f"\n{'='*70}")
        print(f"測試方法: {ga_name}")
        print(f"{'='*70}")
        
        # 對每個交叉率
        for pc in args.pc_range:
            print(f"\n  Pc = {pc:.4f}...", end=" ", flush=True)
            
            # 建立配置
            config = Config(
                dimension=args.dimension,
                representation=representation,
                population_size=args.population_size,
                uniform_crossover=uniform_crossover,
                cross_prob=pc,
                mut_prob=args.pm,
                num_generations=args.generations,
                random_seed=42,
                debug=args.debug
            )
            
            # 執行實驗
            mean_best, std_best = run_single_experiment(ga_func, config, args.trials)
            
            results[ga_name][pc] = {
                'mean_best': mean_best,
                'std_best': std_best,
                'final_fitness': mean_best[-1],
                'convergence_gen': find_convergence_generation(mean_best)
            }
            
            print(f"完成 (最終適應度: {mean_best[-1]:.4f})")
    
    return results


def find_convergence_generation(fitness_history, threshold=0.01):
    """
    找出收斂世代 (當改善幅度小於 threshold 時視為收斂)
    
    Args:
        fitness_history: 適應度歷史
        threshold: 收斂閾值 (相對改善幅度)
    
    Returns:
        收斂的世代數
    """
    if len(fitness_history) < 2:
        return len(fitness_history)
    
    for i in range(1, len(fitness_history)):
        if fitness_history[i-1] == 0:
            continue
        improvement = abs((fitness_history[i] - fitness_history[i-1]) / fitness_history[i-1])
        if improvement < threshold and i > 100:  # 至少要跑 100 代
            return i
    
    return len(fitness_history)


def plot_sensitivity_results(results, args):
    """繪製 2x2 子圖，展示四種 GA 的交叉率敏感度"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    ga_names = [
        'Binary GA (uniform)',
        'Binary GA (2-point)',
        'Real-Valued GA (uniform)',
        'Real-Valued GA (whole arithmetic)'
    ]
    
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(args.pc_range)))
    
    for idx, ga_name in enumerate(ga_names):
        ax = axes[idx]
        ga_results = results[ga_name]
        
        # 繪製每個交叉率的曲線
        for color_idx, pc in enumerate(args.pc_range):
            data = ga_results[pc]
            mean_best = data['mean_best']
            std_best = data['std_best']
            generations = np.arange(len(mean_best))
            
            ax.plot(generations, mean_best, 
                   color=colors[color_idx], 
                   linewidth=2.5, 
                   label=f'Pc={pc}')
            
            ax.fill_between(generations, 
                           mean_best - std_best, 
                           mean_best + std_best, 
                           color=colors[color_idx], 
                           alpha=0.15)
        
        ax.set_xlabel('Generation', fontsize=11)
        ax.set_ylabel('Best Fitness f(x)', fontsize=11)
        ax.set_title(f'{ga_name}\n(Pm={args.pm}, Pop={args.population_size}, N={args.dimension})', 
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Crossover Rate Sensitivity Analysis ({args.trials} trials average)', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # 生成檔案名稱並儲存
    filename = f"pc_sensitivity_pm{args.pm}_n{args.dimension}_p{args.population_size}_g{args.generations}_t{args.trials}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n圖表已儲存為 '{filename}'")
    
    plt.show()


def plot_summary_comparison(results, args):
    """繪製總結圖：最終適應度 vs 交叉率"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    ga_names = [
        'Binary GA (uniform)',
        'Binary GA (2-point)',
        'Real-Valued GA (uniform)',
        'Real-Valued GA (whole arithmetic)'
    ]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']
    
    # 左圖：最終適應度 vs 交叉率
    for idx, ga_name in enumerate(ga_names):
        ga_results = results[ga_name]
        pc_values = sorted(ga_results.keys())
        final_fitness = [ga_results[pc]['final_fitness'] for pc in pc_values]
        
        ax1.plot(pc_values, final_fitness, 
                color=colors[idx], 
                marker=markers[idx], 
                markersize=8,
                linewidth=2.5, 
                label=ga_name)
    
    ax1.set_xlabel('Crossover Probability (Pc)', fontsize=12)
    ax1.set_ylabel('Final Best Fitness', fontsize=12)
    ax1.set_title(f'Final Fitness vs Crossover Rate\n(Pm={args.pm}, {args.trials} trials)', 
                 fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 右圖：收斂世代 vs 交叉率
    for idx, ga_name in enumerate(ga_names):
        ga_results = results[ga_name]
        pc_values = sorted(ga_results.keys())
        convergence_gens = [ga_results[pc]['convergence_gen'] for pc in pc_values]
        
        ax2.plot(pc_values, convergence_gens, 
                color=colors[idx], 
                marker=markers[idx], 
                markersize=8,
                linewidth=2.5, 
                label=ga_name)
    
    ax2.set_xlabel('Crossover Probability (Pc)', fontsize=12)
    ax2.set_ylabel('Convergence Generation', fontsize=12)
    ax2.set_title(f'Convergence Speed vs Crossover Rate\n(Pm={args.pm}, {args.trials} trials)', 
                 fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f"pc_summary_pm{args.pm}_n{args.dimension}_p{args.population_size}_g{args.generations}_t{args.trials}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"總結圖已儲存為 '{filename}'")
    
    plt.show()


def print_sensitivity_statistics(results, args):
    """印出敏感度分析的統計資訊"""
    print("\n" + "="*90)
    print("交叉率敏感度分析結果:")
    print("="*90)
    
    for ga_name in results.keys():
        print(f"\n{ga_name}:")
        print("-"*90)
        print(f"{'Pc':<10} {'最終適應度':<15} {'收斂世代':<15} {'vs Pc=0.9 差異':<20}")
        print("-"*90)
        
        ga_results = results[ga_name]
        baseline_pc = 0.9
        baseline_fitness = ga_results.get(baseline_pc, {}).get('final_fitness', None)
        
        for pc in sorted(ga_results.keys()):
            data = ga_results[pc]
            final_fitness = data['final_fitness']
            convergence_gen = data['convergence_gen']
            
            if baseline_fitness and pc != baseline_pc:
                diff = ((final_fitness - baseline_fitness) / baseline_fitness) * 100
                diff_str = f"{diff:+.2f}%"
            else:
                diff_str = "baseline" if pc == baseline_pc else "N/A"
            
            print(f"{pc:<10.4f} {final_fitness:<15.4f} {convergence_gen:<15d} {diff_str:<20}")
        
        # 找出最佳交叉率
        best_pc = min(ga_results.items(), key=lambda x: x[1]['final_fitness'])
        print(f"\n最佳交叉率: Pc={best_pc[0]:.4f}, 最終適應度={best_pc[1]['final_fitness']:.4f}")
    
    print("\n" + "="*90)


if __name__ == '__main__':
    # 解析命令列參數
    args = parse_sensitivity_arguments()
    
    # 印出配置
    print("\n參數敏感度分析配置:")
    print(f"  維度: {args.dimension}")
    print(f"  族群大小: {args.population_size}")
    print(f"  固定突變機率: {args.pm}")
    print(f"  測試交叉機率: {args.pc_range}")
    print(f"  世代數: {args.generations}")
    print(f"  試驗次數: {args.trials}")
    print()
    
    # 執行敏感度分析
    results = run_pc_sensitivity_analysis(args)
    
    # 印出統計資訊
    print_sensitivity_statistics(results, args)
    
    # 繪製詳細比較圖 (2x2 子圖)
    plot_sensitivity_results(results, args)
    
    # 繪製總結圖 (最終適應度 & 收斂速度)
    plot_summary_comparison(results, args)