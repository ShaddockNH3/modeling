import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

def plot_frequency_curve(df, construction_time):
    """
    Plot the frequency curve for the structure.

    Parameters:
    df (pd.DataFrame): DataFrame containing the frequency and wear data.
    construction_time (int): Total years since construction.
    """
    total_wear = df['hmax_minus_z'].sum()
    time_steps = len(df)
    time_range = range(1, construction_time * time_steps + 1)

    # Simulated frequency growth over time
    frequency_curve = [total_wear / t for t in time_range]

    plt.figure(figsize=(10, 6))
    plt.plot(time_range, frequency_curve, label='Frequency Curve', linewidth=2, color='darkblue')
    plt.xlabel('Time (steps)', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    plt.title('Frequency Curve Over Time', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.gca().set_facecolor('#f0f0f0')  # Set a soft background color
    plt.grid(False)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_gradient_field(df):
    """
    Plot the gradient field in 3D.

    Parameters:
    df (pd.DataFrame): DataFrame containing the gradient components.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Extract coordinates and gradients
    x, y, z = df['x'], df['y'], df['z']
    grad_x, grad_y, grad_z = df['grad_x'], df['grad_y'], df['grad_z']

    # Plot the gradient field
    ax.quiver(x, y, z, grad_x, grad_y, grad_z, length=0.1, normalize=True, color='teal', alpha=0.8)

    ax.set_xlabel('X', fontsize=14)
    ax.set_ylabel('Y', fontsize=14)
    ax.set_zlabel('Z', fontsize=14)
    ax.set_title('3D Gradient Field', fontsize=16, fontweight='bold')
    ax.set_facecolor('#f0f0f0')  # Set a soft background color
    ax.grid(False)
    plt.tight_layout()
    plt.show()

def plot_curl_field(df):
    """
    Plot the curl field in 2D.

    Parameters:
    df (pd.DataFrame): DataFrame containing the curl components.
    """
    x, y = df['x'], df['y']
    curl_x, curl_y = df['curl_x'], df['curl_y']

    plt.figure(figsize=(8, 6))
    plt.quiver(x, y, curl_x, curl_y, angles='xy', scale_units='xy', scale=1, color='purple', linewidth=1.5, alpha=0.8)
    plt.xlabel('X', fontsize=14)
    plt.ylabel('Y', fontsize=14)
    plt.title('2D Curl Field', fontsize=16, fontweight='bold')
    plt.gca().set_facecolor('#f8f8f8')  # Set a soft background color
    plt.grid(False)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_divergence_heatmap(df):
    """
    Plot a heatmap for the divergence field.

    Parameters:
    df (pd.DataFrame): DataFrame containing the divergence values.
    """
    # Create pivot table for heatmap
    heatmap_data = df.pivot_table(index='y', columns='x', values='div')

    # Check if heatmap_data is empty
    if heatmap_data.empty:
        print("Heatmap data is empty. Please check the input DataFrame for valid x, y, and div values.")
        return

    plt.figure(figsize=(8, 6))
    sns.heatmap(heatmap_data, cmap='coolwarm', annot=True, fmt=".2f", cbar=True, linewidths=0.5, linecolor='black', alpha=0.9)
    plt.title('Divergence Heatmap', fontsize=16, fontweight='bold')
    plt.xlabel('X', fontsize=14)
    plt.ylabel('Y', fontsize=14)
    plt.xticks(fontsize=12, rotation=45)
    plt.yticks(fontsize=12, rotation=0)
    plt.gca().set_facecolor('#f8f8f8')  # Set a soft background color
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Example DataFrame
    df =  pd.read_csv("q1.csv")

    # Frequency curve visualization
    plot_frequency_curve(df, construction_time=200)

    # Gradient field visualization
    plot_gradient_field(df)

    # Curl field visualization
    plot_curl_field(df)

    # Divergence heatmap visualization
    plot_divergence_heatmap(df)
