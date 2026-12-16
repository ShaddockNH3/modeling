import numpy as np
import pandas as pd

def vectorlize(a, b):
    """
    Compute normal vectors for a set of 3D points.

    Parameters:
    a (np.ndarray): Nx3 array of 3D points (x, y, z).
    b (np.ndarray): N array of height differences (hmax - z).

    Returns:
    pd.DataFrame: DataFrame containing the original points and their normal vectors (nx, ny, nz).
    """
    if a.shape[1] != 3:
        raise ValueError("Input 'a' must have shape Nx3 for 3D points.")
    if len(a) != len(b):
        raise ValueError("Length of 'a' and 'b' must match.")

    # Compute normals using neighboring points
    normals = []
    for i in range(len(a)):
        # Get the current point
        p0 = a[i]

        # Find two nearest neighbors (excluding the point itself)
        neighbors = np.delete(a, i, axis=0)  # Exclude the current point
        distances = np.linalg.norm(neighbors - p0, axis=1)
        nearest_indices = np.argsort(distances)[:2]  # Two nearest neighbors

        # Form two vectors using the neighbors
        v1 = neighbors[nearest_indices[0]] - p0
        v2 = neighbors[nearest_indices[1]] - p0

        # Compute the normal vector using the cross product
        normal = np.cross(v1, v2)
        normal_length = np.linalg.norm(normal)

        # Normalize the normal vector (avoid division by zero)
        if normal_length > 0:
            normal = normal / normal_length
        else:
            normal = np.array([0.0, 0.0, 0.0])

        normals.append(normal)

    normals = np.array(normals)

    # Combine the results into a DataFrame
    result = pd.DataFrame({
        'x': a[:, 0],
        'y': a[:, 1],
        'z': a[:, 2],
        'hmax_z': b,
        'nx': normals[:, 0],
        'ny': normals[:, 1],
        'nz': normals[:, 2]
    })

    return result

def triple_archard(df, time_steps, H_func, K_func, R_func, weight_mean, weight_std, construction_time):
    """
    Apply the 3D Archard wear model with time-varying hardness, wear coefficient, and rebound function in a discrete form.

    Parameters:
    df (pd.DataFrame): DataFrame containing x, y, z, hmax_z, and normal vectors (nx, ny, nz).
    time_steps (int): Number of discrete time steps to simulate.
    H_func (callable): Function to calculate hardness H as a function of time (t).
    K_func (callable): Function to calculate wear coefficient K as a function of time (t).
    R_func (callable): Function to calculate rebound factor R as a function of time (t).
    weight_mean (float): Mean weight of individuals (kg).
    weight_std (float): Standard deviation of weight (kg).
    construction_time (int): Estimated time since construction in years.

    Returns:
    dict: Results containing total frequency, average wear per year, and updated DataFrame.
    """
    # Constants
    g = 9.81  # Gravitational acceleration (m/s^2)

    # Initialize results
    df['F'] = 0.0  # Initialize force column
    df['L'] = 0.0  # Initialize sliding length column
    df['incremental_wear'] = 0.0  # Incremental wear at each time step
    df['wear'] = 0.0  # Cumulative wear

    # Compute normal force (F) using a normal distribution for weight
    np.random.seed(0)  # For reproducibility
    weights = np.random.normal(weight_mean, weight_std, len(df))
    df['F'] = weights * g  # Force = weight * gravity

    # Compute sliding length (L) as the magnitude of the tangent vector
    df['L'] = np.sqrt(df['nx']**2 + df['ny']**2 + df['nz']**2)

    # Time-evolving wear computation using a discrete approach
    for t in range(1, time_steps + 1):
        # Update hardness, wear coefficient, and rebound factor for the current time step
        H_t = H_func(t)
        K_t = K_func(t)
        R_t = R_func(t)

        # Calculate the wear rate (discrete form of differential equation)
        df['incremental_wear'] = ((K_t * df['F'] * df['L']) / (H_t + R_t)) * (1 / time_steps)

        # Update cumulative wear
        df['wear'] += df['incremental_wear']

    # Calculate total frequency for the entire structure
    total_frequency = df['wear'].sum() / (construction_time * time_steps)

    # Calculate average wear per year
    average_wear_per_year = df['wear'].sum() / construction_time

    # Return results
    return {
        'total_frequency': total_frequency,
        'average_wear_per_year': average_wear_per_year,
        'updated_dataframe': df.drop(columns=['incremental_wear'])
    }

def compute_gradient(df):
    """
    Compute the gradient of the wear field.

    Parameters:
    df (pd.DataFrame): DataFrame containing x, y, z, and wear.

    Returns:
    pd.DataFrame: Updated DataFrame with gradient components (grad_x, grad_y, grad_z).
    """
    # Initialize gradient columns
    df['grad_x'] = 0.0
    df['grad_y'] = 0.0
    df['grad_z'] = 0.0

    # Finite difference method for gradient computation
    for i in range(len(df)):
        # Current point
        x, y, z = df.iloc[i][['x', 'y', 'z']]

        # Neighboring points in x, y, z directions
        dx = df[df['x'] != x]['x'].values - x
        dy = df[df['y'] != y]['y'].values - y
        dz = df[df['z'] != z]['z'].values - z

        # Wear differences for neighboring points
        dw_x = df[df['x'] != x]['wear'].values - df.iloc[i]['wear']
        dw_y = df[df['y'] != y]['wear'].values - df.iloc[i]['wear']
        dw_z = df[df['z'] != z]['wear'].values - df.iloc[i]['wear']

        # Compute gradient components
        if len(dx) > 0:
            df.at[i, 'grad_x'] = np.mean(dw_x / dx)
        if len(dy) > 0:
            df.at[i, 'grad_y'] = np.mean(dw_y / dy)
        if len(dz) > 0:
            df.at[i, 'grad_z'] = np.mean(dw_z / dz)

    return df

def compute_curl(df):
    """
    Compute the curl of the wear field.

    Parameters:
    df (pd.DataFrame): DataFrame containing grad_x, grad_y, grad_z.

    Returns:
    pd.DataFrame: Updated DataFrame with curl components (curl_x, curl_y, curl_z).
    """
    # Initialize curl columns
    df['curl_x'] = 0.0
    df['curl_y'] = 0.0
    df['curl_z'] = 0.0

    # Finite difference method for curl computation
    for i in range(len(df)):
        # Current gradients
        grad_y = df['grad_y'].values
        grad_z = df['grad_z'].values
        grad_x = df['grad_x'].values

        # Compute curl components
        df.at[i, 'curl_x'] = np.gradient(grad_z, df['y'])[i] - np.gradient(grad_y, df['z'])[i]
        df.at[i, 'curl_y'] = np.gradient(grad_x, df['z'])[i] - np.gradient(grad_z, df['x'])[i]
        df.at[i, 'curl_z'] = np.gradient(grad_y, df['x'])[i] - np.gradient(grad_x, df['y'])[i]

    return df

def compute_divergence(df):
    """
    Compute the divergence of the wear field.

    Parameters:
    df (pd.DataFrame): DataFrame containing grad_x, grad_y, grad_z.

    Returns:
    pd.DataFrame: Updated DataFrame with divergence (div).
    """
    # Initialize divergence column
    df['div'] = 0.0

    # Compute divergence
    for i in range(len(df)):
        grad_x = df['grad_x'].values
        grad_y = df['grad_y'].values
        grad_z = df['grad_z'].values

        # Sum of partial derivatives
        df.at[i, 'div'] = np.gradient(grad_x, df['x'])[i] + \
                          np.gradient(grad_y, df['y'])[i] + \
                          np.gradient(grad_z, df['z'])[i]

    return df

def save_to_csv(df, filename):
    """
    Save DataFrame to a CSV file.

    Parameters:
    df (pd.DataFrame): The DataFrame to save.
    filename (str): The name of the CSV file.
    """
    df.to_csv(filename, index=False)
    print(f"DataFrame saved to {filename}")

if __name__ == "__main__":
    print("hello world")

    for i in range(1,7):
        data=pd.read_csv("data"+str(i)+".csv")
        # 提取 points 和 height_diff
        points = data[['x', 'y', 'z']].to_numpy()  # 转换为 Nx3 的 NumPy 数组
        height_diff = data['hmax_z'].to_numpy()  # 提取高度差为 1D 数组

        df = vectorlize(points, height_diff)
        print("Original DataFrame:")
        print(df)

        # Define granite-specific parameters
        H_func = lambda t: 400 + 20 * np.sin(0.05 * t)  # Hardness for granite (periodic variation)
        K_func = lambda t: 5e-6 * (1 + 0.03 * t)  # Wear coefficient for granite (slow increase)
        R_func = lambda t: 50 + 5 * np.cos(0.1 * t)  # Rebound function for granite (dynamic adjustment)

        # Apply 3D Archard model with time-dependent parameters
        time_steps = 10
        weight_mean = 70  # Mean weight (kg)
        weight_std = 10  # Weight standard deviation (kg)
        construction_time = 200  # Years since construction (granite structure assumed long-lasting)

        results = triple_archard(df, time_steps, H_func, K_func, R_func, weight_mean, weight_std, construction_time)
        df = results['updated_dataframe']

        # Compute gradient, curl, and divergence
        df = compute_gradient(df)
        df = compute_curl(df)
        df = compute_divergence(df)

        print("Updated DataFrame with Gradient, Curl, and Divergence:")
        save_to_csv(df, "q2_"+str(i)+".csv")
