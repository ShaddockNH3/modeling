import numpy as np
import matplotlib.pyplot as plt

# Define the functions
H_func = lambda t: 400 + 20 * np.sin(0.05 * t)  # Hardness for granite
K_func = lambda t: 5e-6 * (1 + 0.03 * t)       # Wear coefficient for granite
R_func = lambda t: 50 + 5 * np.cos(0.1 * t)    # Rebound function for granite

# Define the time range
t = np.linspace(0, 500, 1000)  # Time from 0 to 500 with 1000 points

# Compute function values
H_values = H_func(t)
K_values = K_func(t)
R_values = R_func(t)

# Plot the three functions as separate subplots in one figure
plt.figure(figsize=(12, 8))

# Plot H(t) (top plot, no grid)
plt.subplot(3, 1, 1)
plt.plot(t, H_values, label="H(t): Hardness", color='b', linewidth=2)
plt.xlabel("Time (t)", fontsize=10)
plt.ylabel("H(t)", fontsize=10)
plt.title("Hardness for Granite (H(t))", fontsize=12)
plt.legend(fontsize=9)

# Plot K(t) (middle plot, with grid)
plt.subplot(3, 1, 2)
plt.plot(t, K_values, label="K(t): Wear Coefficient", color='g', linewidth=2)
plt.xlabel("Time (t)", fontsize=10)
plt.ylabel("K(t)", fontsize=10)
plt.title("Wear Coefficient for Granite (K(t))", fontsize=12)
plt.grid(True)
plt.legend(fontsize=9)

# Plot R(t) (bottom plot, no grid)
plt.subplot(3, 1, 3)
plt.plot(t, R_values, label="R(t): Rebound", color='r', linewidth=2)
plt.xlabel("Time (t)", fontsize=10)
plt.ylabel("R(t)", fontsize=10)
plt.title("Rebound for Granite (R(t))", fontsize=12)
plt.legend(fontsize=9)

# Adjust layout and show the plot
plt.tight_layout()
plt.show()

