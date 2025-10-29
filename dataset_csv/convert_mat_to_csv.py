import os
import pandas as pd
from scipy.io import loadmat
import numpy as np
import argparse

def process_single_file(mat_path, input_dir, output_dir):
    """
    Final robust version using scipy.io.loadmat with deep inspection
    to handle complex nested object arrays.
    """
    try:
        # Step 1: Load the file using the correct tool, scipy.
        mat_data = loadmat(mat_path)

        if 'strides' not in mat_data:
            print(f"Warning: 'strides' key not found in {mat_path}. Skipping.")
            return

        all_strides_df_list = []
        strides_array = mat_data['strides']
        num_strides = strides_array.shape[0]

        for i in range(num_strides):
            try:
                # Step 2: Access the main struct for the current stride.
                stride_struct = strides_array[i, 0][0]

                # Step 3: Access the table object within the struct.
                # The debug output showed this is a (1,) object array.
                ik_table_object = stride_struct['ik'][0]
                id_table_object = stride_struct['id'][0]

                # Step 4: The actual data (structured array) is the element inside the object.
                ik_data = ik_table_object
                id_data = id_table_object

                # Step 5: Manually build the DataFrame for maximum reliability.
                data_dict = {}
                ik_columns = ik_data.dtype.names
                id_columns = id_data.dtype.names

                if not ik_columns or not id_columns:
                    print(f"  - DEBUG: Stride #{i+1} - Could not find column names in ik/id table.")
                    continue

                for col in ik_columns:
                    # Flatten the data to ensure it's a 1D array
                    data_dict[col] = ik_data[col].flatten()

                for col in id_columns:
                    if col not in data_dict:
                        data_dict[col] = id_data[col].flatten()
                
                stride_df = pd.DataFrame(data_dict)
                all_strides_df_list.append(stride_df)

            except Exception as e:
                error_type = type(e).__name__
                print(f"  - Warning: Could not process stride #{i+1} in {os.path.basename(mat_path)}. Error: {error_type} - {e}. Skipping stride.")
                continue
        
        if not all_strides_df_list:
            print(f"Warning: No valid strides were processed in {mat_path}. CSV will be empty.")
            final_df = pd.DataFrame()
        else:
            final_df = pd.concat(all_strides_df_list, ignore_index=True)

        relative_path = os.path.relpath(mat_path, input_dir)
        csv_name = os.path.splitext(relative_path)[0] + '.csv'
        output_path = os.path.join(output_dir, csv_name)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        final_df.to_csv(output_path, index=False)
        
        if final_df.empty:
             print(f"Finished with empty result: {mat_path} -> {output_path}")
        else:
             print(f"Successfully converted ({num_strides} strides): {mat_path} -> {output_path}")

    except Exception as e:
        print(f"FATAL: Failed to convert {mat_path}. Error: {type(e).__name__} - {e}")

def convert_strides_dataset(input_dir, output_dir):
    subjects = [f"AB{i:02d}" for i in range(6, 15)]
    conditions = [
        "stairascent-walk", "stairascent", "stairdescent-walk",
        "stairdescent", "walk-stairascent"
    ]
    print(f"Starting conversion for STRIDES dataset using scipy...")
    files_found = 0
    for subject in subjects:
        for condition in conditions:
            mat_path = os.path.join(input_dir, 'STRIDES', subject, f'{condition}.mat')
            if os.path.exists(mat_path):
                files_found += 1
                process_single_file(mat_path, input_dir, output_dir)
            else:
                print(f"Info: File not found, skipping: {mat_path}")
    
    if files_found == 0:
        print("\nNo files were found. Please check your input directory structure.")
    else:
        print(f"\nConversion finished. Processed {files_found} files.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert STRIDES dataset .mat files to .csv format.")
    parser.add_argument("input_dir", type=str, help="The root directory of the dataset (e.g., 'path/to/dataset').")
    parser.add_argument("output_dir", type=str, help="The directory where .csv files will be saved.")
    args = parser.parse_args()
    convert_strides_dataset(args.input_dir, args.output_dir)