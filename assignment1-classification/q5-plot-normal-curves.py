import numpy as np
import matplotlib.pyplot as plt

def normal(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

x = np.linspace(-10, 10, 1000)

plt.figure(figsize=(10, 6))
plt.plot(x, normal(x, 0, 1), color='blue', linestyle='-', label='μ=0, σ=1')
plt.plot(x, normal(x, 2, 0.5), color='red', linestyle='--', label='μ=2, σ=0.5')
plt.plot(x, normal(x, -2, 5), color='green', linestyle='-.', label='μ=-2, σ=5')
plt.plot(x, normal(x, 0, 0.25), color='purple', linestyle=':', label='μ=0, σ=0.25')
plt.legend()
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.title('Normal Distribution Curves')
plt.show()