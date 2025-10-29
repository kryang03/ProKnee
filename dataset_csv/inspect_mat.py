import scipy.io
import numpy as np
import argparse

def inspect_mat_structure(data, indent=0):
    """Recursively inspects the structure of data loaded from a .mat file."""
    prefix = "  " * indent
    if isinstance(data, dict):
        for key, value in data.items():
            print(f"{prefix}Dict Key: '{key}'")
            inspect_mat_structure(value, indent + 1)
    elif isinstance(data, np.ndarray):
        print(f"{prefix}Numpy Array | Shape: {data.shape} | Dtype: {data.dtype}")
        if data.dtype.names:  # It's a structured array (like a MATLAB struct)
            print(f"{prefix}  Fields: {data.dtype.names}")
            # Inspect the first element to see its structure
            if data.size > 0:
                inspect_mat_structure(data[0, 0], indent + 1)
        elif data.size > 0:
            # If it's a regular array, show a sample of an element
            element = data.item(0) if data.size == 1 else data[0]
            print(f"{prefix}  Element sample type: {type(element)}")
            if isinstance(element, np.ndarray):
                 inspect_mat_structure(element, indent + 1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the structure of a .mat file.")
    parser.add_argument("mat_path", type=str, help="The path to the .mat file.")
    args = parser.parse_args()

    print(f"--- Inspecting: {args.mat_path} ---")
    try:
        mat_data = scipy.io.loadmat(args.mat_path)
        inspect_mat_structure(mat_data)
    except Exception as e:
        print(f"Error reading or inspecting file: {e}")

    # --- HOW TO RUN ---
    # python inspect_mat.py "path/to/your/single/file.mat"
    # Example:
    # python inspect_mat.py "E:\\dataset\\STRIDES\\AB06\\stairascent.mat"