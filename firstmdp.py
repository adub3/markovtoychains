import numpy as np

# Weather transition matrix
P = np.array([[0.8, 0.2],
              [0.4, 0.6]])

# Probability distribution for today: [Sunny=1, Rainy=0]
today = np.array([1, 0])

# Tomorrow = today @ P
tomorrow = today @ P
print("Tomorrow:", tomorrow)

# Day after tomorrow = today @ P^2
two_days = today @ np.linalg.matrix_power(P, 2)
print("Two days later:", two_days)

# Long-run stationary distribution
w, v = np.linalg.eig(P.T)
stationary = v[:, np.isclose(w, 1)]
stationary = stationary / stationary.sum()
print("Stationary distribution:", stationary.real.flatten())
