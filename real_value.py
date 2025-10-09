import numpy as np
from schwefel import schwefel


class RealValueGA:
    def __init__(self, config):
        self.config = config
        self.N = config.dimension
        self.pop_size = config.population_size
        self.pc = config.cross_prob
        self.pm = config.mut_prob
        self.num_generations = config.num_generations
        self.crossover_method = config.crossover_method
        self.rng = np.random.RandomState(config.random_seed)
        self.debug = config.debug
        
        self.x_min = -512
        self.x_max = 511
        
    def initialize_population(self):
        """初始化族群 - 實數編碼"""
        return self.rng.uniform(self.x_min, self.x_max, size=(self.pop_size, self.N))
    
    def evaluate(self, population):
        """評估整個族群的適應度"""
        return schwefel(population)
    
    def tournament_selection(self, population, fitnesses, tournament_size=2):
        """向量化錦標賽選擇"""
        # 隨機選擇錦標賽參賽者
        tournament_indices = self.rng.randint(
            0, self.pop_size, size=(self.pop_size, tournament_size)
        )
        
        # 找出每場錦標賽的勝者
        tournament_fitnesses = fitnesses[tournament_indices]
        winner_positions = np.argmin(tournament_fitnesses, axis=1)
        winner_indices = tournament_indices[np.arange(self.pop_size), winner_positions]
        
        return population[winner_indices].copy()
    
    def uniform_crossover(self, parents):
        """向量化均勻交叉"""
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        # 決定哪些配對要進行交叉
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                # 每個基因位置隨機決定交換與否
                swap_mask = self.rng.random(self.N) < 0.5
                
                temp = offspring[idx1, swap_mask].copy()
                offspring[idx1, swap_mask] = offspring[idx2, swap_mask]
                offspring[idx2, swap_mask] = temp
        
        return offspring
    
    def whole_arithmetic_crossover(self, parents):
        """向量化整體算術交叉"""
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        # 決定哪些配對要進行交叉
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        # 為每個配對生成 alpha 值
        alphas = self.rng.random(n_pairs)
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                alpha = alphas[i]
                
                parent1 = parents[idx1]
                parent2 = parents[idx2]
                
                # 算術交叉
                offspring[idx1] = alpha * parent1 + (1 - alpha) * parent2
                offspring[idx2] = (1 - alpha) * parent1 + alpha * parent2
        
        # 確保在範圍內
        np.clip(offspring, self.x_min, self.x_max, out=offspring)
        
        return offspring
    
    def crossover(self, parents):
        """執行交叉操作"""
        if self.crossover_method == 'uniform':
            return self.uniform_crossover(parents)
        elif self.crossover_method == 'whole arithmetic':
            return self.whole_arithmetic_crossover(parents)
        else:
            return parents.copy()
    
    def mutate(self, population):
        """完全向量化的突變"""
        # 生成突變遮罩
        mutation_mask = self.rng.random(population.shape) < self.pm
        
        # 生成新的隨機值
        random_values = self.rng.uniform(
            self.x_min, self.x_max, size=population.shape
        )
        
        # 應用突變
        mutated = population.copy()
        mutated[mutation_mask] = random_values[mutation_mask]
        
        return mutated
    
    def survivor_selection(self, population, offspring, pop_fitness, off_fitness):
        """生存者選擇 (μ + λ)"""
        combined_pop = np.vstack([population, offspring])
        combined_fitness = np.concatenate([pop_fitness, off_fitness])
        
        # 使用 argpartition 加速（只需要前 pop_size 個最小值）
        if len(combined_fitness) > self.pop_size * 2:
            partition_indices = np.argpartition(combined_fitness, self.pop_size)[:self.pop_size]
            sorted_indices = partition_indices[np.argsort(combined_fitness[partition_indices])]
        else:
            sorted_indices = np.argsort(combined_fitness)[:self.pop_size]
        
        return combined_pop[sorted_indices], combined_fitness[sorted_indices]
    
    def run(self):
        """執行 Real-Valued GA"""
        # 初始化
        population = self.initialize_population()
        fitnesses = self.evaluate(population)
        
        # 記錄歷史
        best_fitness_history = []
        avg_fitness_history = []
        
        for generation in range(self.num_generations):
            # 記錄當前代的最佳和平均適應度
            best_idx = np.argmin(fitnesses)
            best_fitness = fitnesses[best_idx]
            avg_fitness = np.mean(fitnesses)
            
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)
            
            if self.debug and generation % 50 == 0:
                print(f"Generation {generation}: Best = {best_fitness:.6f}, Avg = {avg_fitness:.6f}")
            
            # GA 主循環
            parents = self.tournament_selection(population, fitnesses)
            offspring = self.crossover(parents)
            offspring = self.mutate(offspring)
            offspring_fitness = self.evaluate(offspring)
            
            population, fitnesses = self.survivor_selection(
                population, offspring, fitnesses, offspring_fitness
            )
        
        # 最終結果
        best_idx = np.argmin(fitnesses)
        best_solution = population[best_idx]
        best_fitness = fitnesses[best_idx]
        
        history = {
            'best_fitness': best_fitness_history,
            'avg_fitness': avg_fitness_history
        }
        
        return best_solution, best_fitness, history


def real_value_ga(config):
    """Real-Valued GA"""
    ga = RealValueGA(config)
    return ga.run()