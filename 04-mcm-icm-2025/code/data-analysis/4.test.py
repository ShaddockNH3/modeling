import numpy as np
import pandas as pd

def save_to_csv(df, filename):
    """
    Save DataFrame to a CSV file.

    Parameters:
    df (pd.DataFrame): The DataFrame to save.
    filename (str): The name of the CSV file.
    """
    df.to_csv(filename, index=False)
    print(f"DataFrame saved to {filename}")

# Generate detailed 3D surface data with pits and uneven wear
np.random.seed(42)

# Define the grid size
grid_size = 20

# Generate x, y coordinates
x = np.linspace(0, 10, grid_size)
y = np.linspace(0, 10, grid_size)
x, y = np.meshgrid(x, y)

# Generate z (height) as a downward sloping plane with pits and uneven features
z = 10 - 0.5 * x - 0.3 * y  # Main downward trend
z += np.random.uniform(-0.5, 0.5, size=z.shape)  # Add random pits and unevenness

# Flatten the data for easier processing
x_flat = x.flatten()
y_flat = y.flatten()
z_flat = z.flatten()

# Compute hmax_minus_z as the difference from a baseline max height
hmax = np.max(z_flat) + 1  # Set baseline slightly above the highest point
hmax_minus_z = hmax - z_flat

# Create a DataFrame
detailed_surface_data = pd.DataFrame({
    'x': x_flat,
    'y': y_flat,
    'z': z_flat,
    'hmax_minus_z': hmax_minus_z
})

save_to_csv(detailed_surface_data, "detailed_surface_data.csv")