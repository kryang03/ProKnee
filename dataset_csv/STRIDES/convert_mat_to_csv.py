import os
import pandas as pd
from scipy.io import loadmat
import numpy as np
import argparse

def process_single_file(mat_path, input_dir, output_dir):
    """
    Converts a single .mat file to a .csv file.
    """
    try:
        # Load the .mat file
        mat_data = loadmat(mat_path)

        # --- IMPORTANT ---
        # Find the main data variable inside the .mat file.
        # We'll filter out the standard '__header__', '__version__', '__globals__' keys.
        data_keys = [k for k in mat_data.keys() if not k.startswith('__')]
        if not data_keys:
            print(f"Warning: No data variable found in {mat_path}. Skipping.")
            return
        
        # Assume the first relevant key contains our data table/struct.
        data_key = data_keys[0]
        data_struct = mat_data[data_key]

        # --- IMPORTANT ---
        # Check if the data is a structured array (like a MATLAB struct).
        # You MUST adapt the field names (e.g., 'RightKneeAngle') to match your .mat file.
        # To find the correct names, you can add: print(data_struct.dtype.names)
        if isinstance(data_struct, np.ndarray) and data_struct.dtype.names:
            # It's a structured array. We iterate through the fields to create a dictionary
            # that will become our DataFrame.
            df_dict = {}
            for name in data_struct.dtype.names:
                # data_struct[name][0, 0] is how you access data in a nested struct
                if data_struct[name].shape == (1,1) and isinstance(data_struct[name][0,0], np.ndarray):
                    df_dict[name] = data_struct[name][0, 0].flatten()
                else:
                    # Handle cases where the field might not be nested in the same way
                    df_dict[name] = np.array(data_struct[name]).flatten()
            df = pd.DataFrame(df_dict)
        elif isinstance(data_struct, np.ndarray):
             # It's a simple numpy array, convert to DataFrame.
             # You might need to provide column names manually here.
             df = pd.DataFrame(data_struct)
        else:
            print(f"Warning: Unsupported data type in {mat_path}. Skipping.")
            return

        # Create the corresponding output path, preserving the folder structure
        relative_path = os.path.relpath(mat_path, input_dir)
        csv_name = os.path.splitext(relative_path)[0] + '.csv'
        output_path = os.path.join(output_dir, csv_name)
        
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save to CSV
        df.to_csv(output_path, index=False)
        print(f"Successfully converted: {mat_path} -> {output_path}")

    except Exception as e:
        print(f"Failed to convert {mat_path}. Error: {e}")

def convert_strides_dataset(input_dir, output_dir):
    """
    Finds and converts all .mat files from the STRIDES dataset based on a
    predefined subject and condition list.
    """
    subjects = [f"AB{i:02d}" for i in range(6, 15)]  # AB06, AB07, ..., AB14
    conditions = [
        "stairascent-walk",
        "stairascent",
        "stairdescent-walk",
        "stairdescent",
        "walk-stairascent"
    ]

    print(f"Starting conversion for STRIDES dataset...")
    files_found = 0
    for subject in subjects:
        for condition in conditions:
            # Construct the expected path for the .mat file
            mat_path = os.path.join(input_dir, 'STRIDES', subject, f'{condition}.mat')
            
            if os.path.exists(mat_path):
                files_found += 1
                process_single_file(mat_path, input_dir, output_dir)
            else:
                print(f"Info: File not found, skipping: {mat_path}")
    
    if files_found == 0:
        print("\nNo files were found. Please check your input directory structure.")
        print(f"Expected structure: {os.path.join(input_dir, 'STRIDES', '<subject>', '<condition>.mat')}")
    else:
        print(f"\nConversion finished. Processed {files_found} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert STRIDES dataset .mat files to .csv format.")
    parser.add_argument("input_dir", type=str, help="The root directory of the dataset (e.g., 'path/to/dataset').")
    parser.add_argument("output_dir", type=str, help="The directory where .csv files will be saved.")
    
    args = parser.parse_args()
    
    convert_strides_dataset(args.input_dir, args.output_dir)

    # --- HOW TO RUN ---
    # Open your terminal and execute the following command:
    # python convert_mat_to_csv.py "path/to/your/dataset" "path/to/your/csv/output"
    #
    # Example:
    # python convert_mat_to_csv.py "E:\\MyDatasets" "E:\\MyDatasets_csv"
    # This will look for files inside "E:\\MyDatasets\\STRIDES\\..."
    # and save them to "E:\\MyDatasets_csv\\STRIDES\\..."
