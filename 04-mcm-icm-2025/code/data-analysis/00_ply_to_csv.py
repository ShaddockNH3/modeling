import open3d as o3d
import pandas as pd
import numpy as np


def process_converted_file_to_csv(file, output_csv):
    pcd = o3d.io.read_point_cloud(file)
    points = np.asarray(pcd.points)

    x = points[:, 1]  # Swap x and y
    y = points[:, 0]
    hmax_minus_z = points[:, 2]
    hmax = np.max(hmax_minus_z)
    z = hmax - hmax_minus_z

    data = pd.DataFrame({
        "x": x,
        "y": y,
        "z": z,
        "hmax_minus_z": hmax_minus_z
    })
    data.to_csv(output_csv, index=False)
    print(f"Data saved to {output_csv}")


# Example usage
process_converted_file_to_csv("converted_file.ply", "data.csv")
