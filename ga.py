import sys
from real_value import real_value_ga
from binary import binary_ga

def ga(config):
    if config.representation == "real":
        _, best_fitness, _ = real_value_ga(config)
        print(best_fitness)
    if config.representation == "binary":
        _, best_fitness, _ = binary_ga(config)
        print(best_fitness)
    return