import math
import random
import time

def monte_carlo_option_pricing(S0, K, T, r, sigma, num_simulations):
    payoff_sum = 0.0
    
    for _ in range(num_simulations):
        z = random.gauss(0.0, 1.0)
        
        ST = S0 * math.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * z)
        
        payoff = max(ST - K, 0.0)
        payoff_sum += payoff
        
    average_payoff = payoff_sum / num_simulations
    option_price = math.exp(-r * T) * average_payoff
    
    return option_price

def run_benchmark():
    S0 = 100.0     
    K = 105.0      
    T = 1.0        
    r = 0.05       
    sigma = 0.2    
    
    simulation_sizes = [100_000, 500_000, 1_000_000, 5_000_000]
    num_runs = 3 # s
    
    print("Sequential Benchmarking Results:")
    print("-" * 50)
    
    for size in simulation_sizes:
        total_time = 0.0
        
        for run in range(num_runs):
            start_time = time.time()
            price = monte_carlo_option_pricing(S0, K, T, r, sigma, size)
            end_time = time.time()
            
            total_time += (end_time - start_time)
            
        avg_time = total_time / num_runs
        print(f"Simulations: {size:,} | Avg Time: {avg_time:.4f} sec | Price: {price:.4f}")

if __name__ == "__main__":
    run_benchmark()