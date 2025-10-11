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
        return self.rng.uniform(self.x_min, self.x_max, size=(self.pop_size, self.N))
    
    def evaluate(self, population):
        return schwefel(population)
    
    def tournament_selection(self, population, fitnesses, tournament_size=2):
        tournament_indices = self.rng.randint(
            0, self.pop_size, size=(self.pop_size, tournament_size)
        )
        
        tournament_fitnesses = fitnesses[tournament_indices]
        winner_positions = np.argmin(tournament_fitnesses, axis=1)
        winner_indices = tournament_indices[np.arange(self.pop_size), winner_positions]
        
        return population[winner_indices].copy()
    
    def uniform_crossover(self, parents):
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                swap_mask = self.rng.random(self.N) < 0.5
                
                temp = offspring[idx1, swap_mask].copy()
                offspring[idx1, swap_mask] = offspring[idx2, swap_mask]
                offspring[idx2, swap_mask] = temp
        
        return offspring
    
    def whole_arithmetic_crossover(self, parents):
        offspring = parents.copy()
        n_pairs = self.pop_size // 2
        
        crossover_mask = self.rng.random(n_pairs) < self.pc
        
        alphas = self.rng.random(n_pairs)
        
        for i in range(n_pairs):
            if crossover_mask[i]:
                idx1, idx2 = i * 2, i * 2 + 1
                alpha = alphas[i]
                
                parent1 = parents[idx1]
                parent2 = parents[idx2]
                
                offspring[idx1] = alpha * parent1 + (1 - alpha) * parent2
                offspring[idx2] = (1 - alpha) * parent1 + alpha * parent2
        
        np.clip(offspring, self.x_min, self.x_max, out=offspring)
        
        return offspring
    
    def crossover(self, parents):
        if self.crossover_method == 'uniform':
            return self.uniform_crossover(parents)
        elif self.crossover_method == 'whole arithmetic':
            return self.whole_arithmetic_crossover(parents)
        else:
            return parents.copy()
    
    def mutate(self, population):
        mutation_mask = self.rng.random(population.shape) < self.pm
        
        random_values = self.rng.uniform(
            self.x_min, self.x_max, size=population.shape
        )
        
        mutated = population.copy()
        mutated[mutation_mask] = random_values[mutation_mask]
        
        return mutated
    
    def survivor_selection(self, population, offspring, pop_fitness, off_fitness):
        combined_pop = np.vstack([population, offspring])
        combined_fitness = np.concatenate([pop_fitness, off_fitness])
        
        if len(combined_fitness) > self.pop_size * 2:
            partition_indices = np.argpartition(combined_fitness, self.pop_size)[:self.pop_size]
            sorted_indices = partition_indices[np.argsort(combined_fitness[partition_indices])]
        else:
            sorted_indices = np.argsort(combined_fitness)[:self.pop_size]
        
        return combined_pop[sorted_indices], combined_fitness[sorted_indices]
    
    def run(self):
        population = self.initialize_population()
        fitnesses = self.evaluate(population)

        best_fitness_history = []
        avg_fitness_history = []
        
        for generation in range(self.num_generations):
            best_idx = np.argmin(fitnesses)
            best_fitness = fitnesses[best_idx]
            avg_fitness = np.mean(fitnesses)
            
            best_fitness_history.append(best_fitness)
            avg_fitness_history.append(avg_fitness)
            
            if self.debug and generation % 50 == 0:
                print(f"Generation {generation}: Best = {best_fitness:.6f}, Avg = {avg_fitness:.6f}")
            
            parents = self.tournament_selection(population, fitnesses)
            offspring = self.crossover(parents)
            offspring = self.mutate(offspring)
            offspring_fitness = self.evaluate(offspring)
            
            population, fitnesses = self.survivor_selection(
                population, offspring, fitnesses, offspring_fitness
            )
        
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