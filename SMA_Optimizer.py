import numpy as np

class SMAOptimizer:
    def __init__(self, fitness_func, param_bounds, pop_size=20, max_iter=50):
        self.fitness_func = fitness_func
        self.param_bounds = param_bounds
        self.pop_size = pop_size
        self.max_iter = max_iter

    def initialize_population(self):
        return [self._random_params() for _ in range(self.pop_size)]

    def _random_params(self):
        return {key: np.random.uniform(low, high) for key, (low, high) in self.param_bounds.items()}

    def optimize(self):
        population = self.initialize_population()
        scores = [self.fitness_func(p) for p in population]
        best_index = np.argmax(scores)
        best_params = population[best_index]
        best_score = scores[best_index]

        global_best_score = best_score
        global_best_params = best_params

        for _ in range(self.max_iter):
            new_population = []
            for i, current_params in enumerate(population): #bad for big datasets
                r = np.random.rand()
                rank = np.argsort(np.argsort(scores))[i]
                w = np.log(1 + (self.pop_size - rank)) / np.log(1 + self.pop_size)

                updated = {}
                for key in current_params:
                    diff = best_params[key] - current_params[key]
                    updated[key] = current_params[key] + r * w * diff
                    low, high = self.param_bounds[key]
                    updated[key] = np.clip(updated[key], low, high)
                new_population.append(updated)

            population = new_population
            scores = [self.fitness_func(p) for p in population]
            best_index = np.argmax(scores)
            best_params = population[best_index]
            best_score = scores[best_index]

            if best_score > global_best_score:
                global_best_score = best_score
                global_best_params = best_params

        return global_best_params, global_best_score
