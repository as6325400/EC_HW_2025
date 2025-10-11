import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import argparse
import json
import os
from real_value import real_value_ga
from binary import binary_ga
from parser import Config


def parse_heatmap_arguments():
    """解析熱圖/3D圖的參數"""
    parser = argparse.ArgumentParser(description="GA Parameter Heatmap & 3D Surface Analysis")
    parser.add_argument('-n', '--dimension', type=int, default=10, 
                        help='The dimension of Schwefel function (default: 10)')
    parser.add_argument('-p', '--population_size', type=int, default=100, 
                        help='Number of the population (default: 100)')
    parser.add_argument('-g', '--generations', type=int, default=1000, 
                        help='Max number of generations (default: 1000)')
    parser.add_argument('-t', '--trials', type=int, default=30, 
                        help='Number of trials to average (default: 30)')
    parser.add_argument('--pc_range', type=float, nargs='+', 
                        default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
                        help='Crossover probabilities to test (default: 0.5 0.6 0.7 0.8 0.9 0.95)')
    parser.add_argument('--pm_range', type=float, nargs='+', 
                        default=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
                        help='Mutation probabilities to test (default: 0.001 0.005 0.01 0.02 0.05 0.1)')
    parser.add_argument('--load_cache', type=str, default=None,
                        help='Load results from cached JSON file')
    parser.add_argument('--save_cache', type=str, default=None,
                        help='Save results to JSON file for later use')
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
    
    return mean_best_fitness


def find_convergence_generation(fitness_history, threshold=0.01):
    """找出收斂世代"""
    if len(fitness_history) < 2:
        return len(fitness_history)
    
    for i in range(1, len(fitness_history)):
        if fitness_history[i-1] == 0:
            continue
        improvement = abs((fitness_history[i] - fitness_history[i-1]) / fitness_history[i-1])
        if improvement < threshold and i > 100:
            return i
    
    return len(fitness_history)


def run_grid_search(args):
    """執行網格搜尋：測試所有 Pc x Pm 組合"""
    
    # 定義四種 GA 方法
    ga_configs = [
        ('Binary GA (uniform)', binary_ga, 'binary', True),
        ('Binary GA (2-point)', binary_ga, 'binary', False),
        ('Real-Valued GA (uniform)', real_value_ga, 'real', True),
        ('Real-Valued GA (whole arithmetic)', real_value_ga, 'real', False),
    ]
    
    results = {}
    total_experiments = len(ga_configs) * len(args.pc_range) * len(args.pm_range)
    current_exp = 0
    
    print("="*70)
    print(f"網格搜尋參數組合")
    print(f"Pc 範圍: {args.pc_range}")
    print(f"Pm 範圍: {args.pm_range}")
    print(f"總共 {total_experiments} 組實驗")
    print("="*70)
    
    for ga_name, ga_func, representation, uniform_crossover in ga_configs:
        print(f"\n{'='*70}")
        print(f"測試方法: {ga_name}")
        print(f"{'='*70}")
        
        results[ga_name] = {
            'final_fitness': np.zeros((len(args.pm_range), len(args.pc_range))),
            'convergence_gen': np.zeros((len(args.pm_range), len(args.pc_range))),
            'pc_range': args.pc_range,
            'pm_range': args.pm_range
        }
        
        for i, pm in enumerate(args.pm_range):
            for j, pc in enumerate(args.pc_range):
                current_exp += 1
                progress = (current_exp / total_experiments) * 100
                
                print(f"\n  [{current_exp}/{total_experiments}] ({progress:.1f}%) "
                      f"Pc={pc:.3f}, Pm={pm:.4f}...", end=" ", flush=True)
                
                # 建立配置
                config = Config(
                    dimension=args.dimension,
                    representation=representation,
                    population_size=args.population_size,
                    uniform_crossover=uniform_crossover,
                    cross_prob=pc,
                    mut_prob=pm,
                    num_generations=args.generations,
                    random_seed=42,
                    debug=args.debug
                )
                
                # 執行實驗
                mean_best = run_single_experiment(ga_func, config, args.trials)
                
                # 儲存結果
                final_fitness = mean_best[-1]
                convergence_gen = find_convergence_generation(mean_best)
                
                results[ga_name]['final_fitness'][i, j] = final_fitness
                results[ga_name]['convergence_gen'][i, j] = convergence_gen
                
                print(f"完成 (適應度: {final_fitness:.4f}, 收斂世代: {convergence_gen})")
    
    return results


def save_results_to_json(results, args, filename):
    """儲存結果到 JSON 檔案"""
    # 將 numpy array 轉換為 list
    json_results = {}
    for ga_name, data in results.items():
        json_results[ga_name] = {
            'final_fitness': data['final_fitness'].tolist(),
            'convergence_gen': data['convergence_gen'].tolist(),
            'pc_range': data['pc_range'],
            'pm_range': data['pm_range']
        }
    
    # 加入實驗配置
    json_results['config'] = {
        'dimension': args.dimension,
        'population_size': args.population_size,
        'generations': args.generations,
        'trials': args.trials
    }
    
    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n結果已儲存至 '{filename}'")


def load_results_from_json(filename):
    """從 JSON 檔案載入結果"""
    with open(filename, 'r') as f:
        json_results = json.load(f)
    
    # 將 list 轉換回 numpy array
    results = {}
    for ga_name, data in json_results.items():
        if ga_name == 'config':
            continue
        results[ga_name] = {
            'final_fitness': np.array(data['final_fitness']),
            'convergence_gen': np.array(data['convergence_gen']),
            'pc_range': data['pc_range'],
            'pm_range': data['pm_range']
        }
    
    print(f"\n結果已從 '{filename}' 載入")
    return results, json_results['config']


def plot_heatmaps(results, args):
    """繪製 2x2 熱圖：最終適應度"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    
    ga_names = [
        'Binary GA (uniform)',
        'Binary GA (2-point)',
        'Real-Valued GA (uniform)',
        'Real-Valued GA (whole arithmetic)'
    ]
    
    for idx, ga_name in enumerate(ga_names):
        ax = axes[idx]
        data = results[ga_name]['final_fitness']
        
        # 繪製熱圖
        im = ax.imshow(data, cmap='viridis_r', aspect='auto', origin='lower')
        
        # 設定座標軸標籤
        ax.set_xticks(range(len(args.pc_range)))
        ax.set_yticks(range(len(args.pm_range)))
        ax.set_xticklabels([f'{pc:.2f}' for pc in args.pc_range])
        ax.set_yticklabels([f'{pm:.3f}' for pm in args.pm_range])
        
        ax.set_xlabel('Crossover Probability (Pc)', fontsize=11)
        ax.set_ylabel('Mutation Probability (Pm)', fontsize=11)
        ax.set_title(f'{ga_name}\nFinal Best Fitness', fontsize=12, fontweight='bold')
        
        # 加入數值標註
        for i in range(len(args.pm_range)):
            for j in range(len(args.pc_range)):
                text = ax.text(j, i, f'{data[i, j]:.1f}',
                             ha="center", va="center", color="white", fontsize=8)
        
        # 加入色條
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Fitness', fontsize=10)
        
        # 標記最佳參數組合
        min_idx = np.unravel_index(np.argmin(data), data.shape)
        ax.plot(min_idx[1], min_idx[0], 'r*', markersize=20, 
               markeredgecolor='white', markeredgewidth=1.5)
    
    plt.suptitle(f'Final Fitness Heatmap (Lower is Better)\n'
                f'N={args.dimension}, Pop={args.population_size}, Gen={args.generations}, Trials={args.trials}', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    filename = f"heatmap_fitness_n{args.dimension}_p{args.population_size}_g{args.generations}_t{args.trials}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n熱圖已儲存為 '{filename}'")
    
    plt.show()


def plot_convergence_heatmaps(results, args):
    """繪製 2x2 熱圖：收斂速度"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    
    ga_names = [
        'Binary GA (uniform)',
        'Binary GA (2-point)',
        'Real-Valued GA (uniform)',
        'Real-Valued GA (whole arithmetic)'
    ]
    
    for idx, ga_name in enumerate(ga_names):
        ax = axes[idx]
        data = results[ga_name]['convergence_gen']
        
        # 繪製熱圖
        im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto', origin='lower')
        
        # 設定座標軸標籤
        ax.set_xticks(range(len(args.pc_range)))
        ax.set_yticks(range(len(args.pm_range)))
        ax.set_xticklabels([f'{pc:.2f}' for pc in args.pc_range])
        ax.set_yticklabels([f'{pm:.3f}' for pm in args.pm_range])
        
        ax.set_xlabel('Crossover Probability (Pc)', fontsize=11)
        ax.set_ylabel('Mutation Probability (Pm)', fontsize=11)
        ax.set_title(f'{ga_name}\nConvergence Generation', fontsize=12, fontweight='bold')
        
        # 加入數值標註
        for i in range(len(args.pm_range)):
            for j in range(len(args.pc_range)):
                text = ax.text(j, i, f'{int(data[i, j])}',
                             ha="center", va="center", color="black", fontsize=8)
        
        # 加入色條
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Generation', fontsize=10)
        
        # 標記最快收斂的參數組合
        min_idx = np.unravel_index(np.argmin(data), data.shape)
        ax.plot(min_idx[1], min_idx[0], 'b*', markersize=20, 
               markeredgecolor='white', markeredgewidth=1.5)
    
    plt.suptitle(f'Convergence Speed Heatmap (Lower is Faster)\n'
                f'N={args.dimension}, Pop={args.population_size}, Gen={args.generations}, Trials={args.trials}', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    filename = f"heatmap_convergence_n{args.dimension}_p{args.population_size}_g{args.generations}_t{args.trials}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n收斂熱圖已儲存為 '{filename}'")
    
    plt.show()


def plot_3d_surfaces(results, args):
    """繪製 2x2 的 3D 曲面圖"""
    
    fig = plt.figure(figsize=(18, 14))
    
    ga_names = [
        'Binary GA (uniform)',
        'Binary GA (2-point)',
        'Real-Valued GA (uniform)',
        'Real-Valued GA (whole arithmetic)'
    ]
    
    # 建立網格
    Pc, Pm = np.meshgrid(args.pc_range, args.pm_range)
    
    for idx, ga_name in enumerate(ga_names):
        ax = fig.add_subplot(2, 2, idx + 1, projection='3d')
        
        Z = results[ga_name]['final_fitness']
        
        # 繪製 3D 曲面
        surf = ax.plot_surface(Pc, Pm, Z, cmap='viridis_r', 
                              edgecolor='none', alpha=0.9,
                              linewidth=0, antialiased=True)
        
        # 找出最佳點
        min_idx = np.unravel_index(np.argmin(Z), Z.shape)
        best_pc = args.pc_range[min_idx[1]]
        best_pm = args.pm_range[min_idx[0]]
        best_fitness = Z[min_idx]
        
        # 標記最佳點
        ax.scatter([best_pc], [best_pm], [best_fitness], 
                  color='red', s=100, marker='*', edgecolors='white', linewidths=2)
        
        ax.set_xlabel('Crossover Rate (Pc)', fontsize=10)
        ax.set_ylabel('Mutation Rate (Pm)', fontsize=10)
        ax.set_zlabel('Final Fitness', fontsize=10)
        ax.set_title(f'{ga_name}\n(Best: Pc={best_pc:.2f}, Pm={best_pm:.3f})', 
                    fontsize=11, fontweight='bold')
        
        # 調整視角
        ax.view_init(elev=25, azim=45)
        
        # 加入色條
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
    
    plt.suptitle(f'3D Surface Plot: Final Fitness vs Parameters\n'
                f'N={args.dimension}, Pop={args.population_size}, Gen={args.generations}, Trials={args.trials}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    filename = f"3d_surface_n{args.dimension}_p{args.population_size}_g{args.generations}_t{args.trials}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n3D 曲面圖已儲存為 '{filename}'")
    
    plt.show()


def print_best_parameters(results, args):
    """印出每種 GA 的最佳參數組合"""
    print("\n" + "="*90)
    print("最佳參數組合分析:")
    print("="*90)
    
    for ga_name, data in results.items():
        print(f"\n{ga_name}:")
        print("-"*90)
        
        # 最佳適應度參數
        fitness_data = data['final_fitness']
        min_idx = np.unravel_index(np.argmin(fitness_data), fitness_data.shape)
        best_pc = args.pc_range[min_idx[1]]
        best_pm = args.pm_range[min_idx[0]]
        best_fitness = fitness_data[min_idx]
        
        print(f"  最佳適應度組合:")
        print(f"    Pc = {best_pc:.3f}, Pm = {best_pm:.4f}")
        print(f"    最終適應度 = {best_fitness:.4f}")
        
        # 最快收斂參數
        conv_data = data['convergence_gen']
        min_conv_idx = np.unravel_index(np.argmin(conv_data), conv_data.shape)
        fastest_pc = args.pc_range[min_conv_idx[1]]
        fastest_pm = args.pm_range[min_conv_idx[0]]
        fastest_gen = conv_data[min_conv_idx]
        
        print(f"  最快收斂組合:")
        print(f"    Pc = {fastest_pc:.3f}, Pm = {fastest_pm:.4f}")
        print(f"    收斂世代 = {int(fastest_gen)}")
        
        # 參數敏感度分析
        fitness_variance = np.var(fitness_data)
        print(f"  適應度變異數 = {fitness_variance:.4f} (越大表示對參數越敏感)")
    
    print("\n" + "="*90)


if __name__ == '__main__':
    args = parse_heatmap_arguments()
    
    # 檢查是否要載入快取
    if args.load_cache and os.path.exists(args.load_cache):
        results, config = load_results_from_json(args.load_cache)
        print(f"已載入快取結果，原始配置:")
        for key, value in config.items():
            print(f"  {key}: {value}")
    else:
        # 印出配置
        print("\n網格搜尋配置:")
        print(f"  維度: {args.dimension}")
        print(f"  族群大小: {args.population_size}")
        print(f"  Pc 範圍: {args.pc_range}")
        print(f"  Pm 範圍: {args.pm_range}")
        print(f"  世代數: {args.generations}")
        print(f"  試驗次數: {args.trials}")
        print(f"  總實驗數: {4 * len(args.pc_range) * len(args.pm_range)}")
        print()
        
        # 執行網格搜尋
        results = run_grid_search(args)
        
        # 儲存結果（如果指定）
        if args.save_cache:
            save_results_to_json(results, args, args.save_cache)
    
    # 印出最佳參數
    print_best_parameters(results, args)
    
    # 繪製所有圖表
    plot_heatmaps(results, args)
    plot_convergence_heatmaps(results, args)
    plot_3d_surfaces(results, args)