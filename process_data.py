import pandas as pd
import numpy as np
import os
from scipy.interpolate import interp1d

def process_file(input_path, output_path):
    """
    Processes a single CSV file to identify stance/swing phases, filter columns,
    and normalize each phase to 101 data points.
    """
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"File not found: {input_path}")
        return

    # Define the columns to keep
    columns_to_keep = [
        'Header', 'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r', 
        'knee_angle_r_moment', 'thigh_Accel_X', 'thigh_Accel_Y', 'thigh_Accel_Z',
        'thigh_Gyro_X', 'thigh_Gyro_Y', 'thigh_Gyro_Z', 'knee_sagittal',
        'hip_sagittal', 'hip_frontal', 'HeelStrike', 'ToeOff', 'stairHeight'
    ]
    
    # Check if all required columns exist
    missing_cols = [col for col in columns_to_keep if col not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns in {input_path}: {missing_cols}")
        # Filter with available columns
        columns_to_keep = [col for col in columns_to_keep if col in df.columns]

    df = df[columns_to_keep]

    # Find the start of each gait cycle (where Header resets)
    cycle_starts = df.index[df['Header'] == 0].tolist()
    if not cycle_starts:
        print(f"No gait cycles found in {input_path}")
        return

    all_processed_cycles = []
    
    for i, start_index in enumerate(cycle_starts):
        # Define the end of the current cycle
        end_index = cycle_starts[i + 1] if i + 1 < len(cycle_starts) else len(df)
        cycle_df = df.iloc[start_index:end_index].copy()

        # Find the toe-off event within the cycle
        # A drop from >90 to <10 in the 'ToeOff' column
        toe_off_diff = cycle_df['ToeOff'].diff()
        toe_off_event_index = None
        # Find the index where the drop is most significant (most negative)
        if not toe_off_diff.empty:
            min_diff = toe_off_diff.min()
            if min_diff < -50: # A significant drop
                 toe_off_event_index_in_cycle = toe_off_diff.idxmin()
                 if toe_off_event_index_in_cycle > cycle_df.index[0]:
                     toe_off_event_index = toe_off_event_index_in_cycle

        if toe_off_event_index is None:
            # If no clear toe-off, skip this cycle
            continue

        # Split into stance and swing
        stance_df = cycle_df.loc[start_index:toe_off_event_index-1]
        swing_df = cycle_df.loc[toe_off_event_index:]

        if len(stance_df) < 2 or len(swing_df) < 2:
            # Not enough data points to interpolate
            continue

        # Normalize each phase to 101 points
        normalized_time = np.linspace(0, 100, 101)
        
        # Process Stance Phase
        stance_processed = pd.DataFrame({'normalized_time': normalized_time})
        stance_processed['phase'] = 'stance'
        for col in columns_to_keep:
            if col in ['HeelStrike', 'ToeOff', 'Header']:
                continue
            # Use the first value for constant parameters like stairHeight
            if df[col].nunique() == 1:
                 stance_processed[col] = df[col].iloc[0]
                 continue
            
            original_time = np.linspace(0, 100, len(stance_df))
            interpolator = interp1d(original_time, stance_df[col], kind='linear', fill_value="extrapolate")
            stance_processed[col] = interpolator(normalized_time)

        # Process Swing Phase
        swing_processed = pd.DataFrame({'normalized_time': normalized_time})
        swing_processed['phase'] = 'swing'
        for col in columns_to_keep:
            if col in ['HeelStrike', 'ToeOff', 'Header']:
                continue
            if df[col].nunique() == 1:
                 swing_processed[col] = df[col].iloc[0]
                 continue

            original_time = np.linspace(0, 100, len(swing_df))
            interpolator = interp1d(original_time, swing_df[col], kind='linear', fill_value="extrapolate")
            swing_processed[col] = interpolator(normalized_time)
            
        # Add cycle number
        stance_processed['cycle'] = i
        swing_processed['cycle'] = i

        all_processed_cycles.extend([stance_processed, swing_processed])

    if not all_processed_cycles:
        print(f"No valid cycles processed for {input_path}")
        return

    final_df = pd.concat(all_processed_cycles, ignore_index=True)
    
    # Reorder columns for clarity
    id_cols = ['cycle', 'phase', 'normalized_time']
    data_cols = [col for col in final_df.columns if col not in id_cols]
    final_df = final_df[id_cols + data_cols]

    # Save the processed file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"Successfully processed and saved to {output_path}")

def main():
    input_base_dir = os.path.join(os.getcwd(), 'dataset_csv', 'STRIDES')
    output_base_dir = os.path.join(os.getcwd(), 'dataset_csv', 'STRIDES_processed')

    if not os.path.exists(input_base_dir):
        print(f"Input directory not found: {input_base_dir}")
        return

    for subject_folder in os.listdir(input_base_dir):
        subject_path = os.path.join(input_base_dir, subject_folder)
        if os.path.isdir(subject_path):
            for filename in os.listdir(subject_path):
                if filename.endswith('.csv'):
                    input_file_path = os.path.join(subject_path, filename)
                    output_subject_path = os.path.join(output_base_dir, subject_folder)
                    output_file_path = os.path.join(output_subject_path, filename)
                    
                    print(f"Processing {input_file_path}...")
                    process_file(input_file_path, output_file_path)

if __name__ == '__main__':
    main()
