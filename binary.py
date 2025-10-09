import numpy as np
from schwefel import schwefel


def decode_population_vectorized(population, bits_per_dim, N, x_min, x_max):
    """向量化解碼 - 使用 NumPy 批量處理"""
    pop_size = population.shape[0]
    decoded = np.zeros((pop_size, N))
    max_val = 2**bits_per_dim - 1
    
    # 預計算 2 的冪次方
    powers = 2 ** np.arange(bits_per_dim - 1, -1, -1)
    
    for i in range(N):
        start = i * bits_per_dim
        end = start + bits_per_dim
        bits = population[:, start:end]
        
        # 向量化二進制轉十進制
        values = np.dot(bits, powers)
        
        # 映射到範圍
        decoded[:, i] = x_min + (values / max_val) * (x_max - x_min)
    
    return decoded


class BinaryGA:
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
        
        self.bits_per_dim = 10
        self.chromosome_length = self.N * self.bits_per_dim
        self.x_min = -512
        self.x_max = 511
        
    def decode(self, population):
        """向量化解碼 - 支援單個或批量"""
        if population.ndim == 1:
            population = population.reshape(1, -1)
            single = True
        else:
            single = False
        
        decoded = decode_population_vectorized(
            population, self.bits_per_dim, self.N, self.x_min, self.x_max
        )
        
        return decoded[0] if single else decoded
    
    def initialize_population(self):
        """初始化族群"""
        return self.rng.randint(0, 2, size=(self.pop_size, self.chromosome_length))
    
    def evaluate(self, population):
        """批量評估適應度"""
        decoded = self.decode(population)
        return schwefel(decoded)
    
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
        """向量化均勻交叉 - 一次處理所有配對"""
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        # 決定哪些配對要進行交叉
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                # 每個位元隨機決定交換與否
                swap_mask = self.rng.random(self.chromosome_length) < 0.5
                
                temp = offspring[idx1, swap_mask].copy()
                offspring[idx1, swap_mask] = offspring[idx2, swap_mask]
                offspring[idx2, swap_mask] = temp
        
        return offspring
    
    def two_point_crossover(self, parents):
        """向量化 2-點交叉"""
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                
                # 隨機選擇兩個交叉點
                points = np.sort(self.rng.choice(self.chromosome_length, 2, replace=False))
                point1, point2 = points[0], points[1]
                
                # 交換中間區段
                temp = offspring[idx1, point1:point2].copy()
                offspring[idx1, point1:point2] = offspring[idx2, point1:point2]
                offspring[idx2, point1:point2] = temp
        
        return offspring
    
    def crossover(self, parents):
        """執行交叉操作"""
        if self.crossover_method == 'uniform':
            return self.uniform_crossover(parents)
        elif self.crossover_method == '2-point':
            return self.two_point_crossover(parents)
        else:
            return parents.copy()
    
    def mutate(self, population):
        """完全向量化的突變"""
        mutation_mask = self.rng.random(population.shape) < self.pm
        mutated_pop = population.copy()
        mutated_pop[mutation_mask] = 1 - mutated_pop[mutation_mask]
        return mutated_pop
    
    def survivor_selection(self, population, offspring, pop_fitness, off_fitness):
        """生存者選擇 (μ + λ)"""
        combined_pop = np.vstack([population, offspring])
        combined_fitness = np.concatenate([pop_fitness, off_fitness])
        
        # 使用 argpartition 加速（只需要前 pop_size 個最小值）
        if len(combined_fitness) > self.pop_size * 2:
            # 大族群時使用 argpartition
            partition_indices = np.argpartition(combined_fitness, self.pop_size)[:self.pop_size]
            sorted_indices = partition_indices[np.argsort(combined_fitness[partition_indices])]
        else:
            sorted_indices = np.argsort(combined_fitness)[:self.pop_size]
        
        return combined_pop[sorted_indices], combined_fitness[sorted_indices]
    
    def run(self):
        """執行 Binary GA"""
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
        best_solution = self.decode(population[best_idx])
        best_fitness = fitnesses[best_idx]
        
        history = {
            'best_fitness': best_fitness_history,
            'avg_fitness': avg_fitness_history
        }
        
        return best_solution, best_fitness, history


def binary_ga(config):
    """Binary GA"""
    ga = BinaryGA(config)
    return ga.run()