import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import glob

def parse_sto_file(file_path):
    """Parses an OpenSim .sto or .mot file and returns a pandas DataFrame."""
    with open(file_path, 'r') as f:
        for i, line in enumerate(f):
            if 'endheader' in line:
                header_line = i + 1
                break
    
    df = pd.read_csv(file_path, sep=r'\s+', skiprows=header_line)
    return df

class StairAscentDescentDataset(Dataset):
    """
    Dataset for stair ascent and descent from the Camargo et al. 2021 dataset.
    """
    def __init__(self, root_dir, subjects, task_types=['asc', 'desc'], stair_heights=['10', '15', '20']):
        self.data = []
        self.root_dir = root_dir
        
        print("Loading dataset...")
        for subject in subjects:
            for task in task_types:
                for height in stair_heights:
                    # Find all trial directories for this condition
                    trial_pattern = os.path.join(root_dir, subject, 'Stairs', f'{task}_{height}_*')
                    trial_dirs = glob.glob(trial_pattern)
                    
                    for trial_dir in trial_dirs:
                        trial_name = os.path.basename(trial_dir)
                        
                        ik_path = os.path.join(trial_dir, f'{subject}_{trial_name}_ik.mot')
                        id_path = os.path.join(trial_dir, f'{subject}_{trial_name}_id.sto')
                        
                        if os.path.exists(ik_path) and os.path.exists(id_path):
                            self._process_trial(ik_path, id_path, float(height))

        print(f"Dataset loaded. Total samples: {len(self.data)}")

    def _process_trial(self, ik_path, id_path, stair_height):
        """
        Processes a single trial, extracts data, and adds it to the dataset.
        """
        try:
            ik_df = parse_sto_file(ik_path)
            id_df = parse_sto_file(id_path)

            # Select relevant columns (assuming right leg)
            time = ik_df['time'].values
            knee_angle = ik_df['knee_angle_r'].values
            ankle_angle = ik_df['ankle_angle_r'].values
            
            # Align ID data to IK time if necessary (they should be aligned already)
            knee_moment = np.interp(time, id_df['time'], id_df['knee_angle_r_moment'])
            ankle_moment = np.interp(time, id_df['time'], id_df['ankle_angle_r_moment'])

            # Calculate angular velocities using finite differences
            dt = np.diff(time, prepend=time[0])
            knee_velocity = np.gradient(knee_angle, dt, edge_order=2)
            ankle_velocity = np.gradient(ankle_angle, dt, edge_order=2)

            # Normalize time to create a phase variable (0 to 1)
            phase = (time - time[0]) / (time[-1] - time[0])

            # Stack the data for each time step
            for i in range(len(time)):
                main_input = np.array([
                    phase[i],
                    knee_angle[i],
                    ankle_angle[i],
                    knee_velocity[i],
                    ankle_velocity[i]
                ], dtype=np.float32)
                
                condition_input = np.array([stair_height], dtype=np.float32)
                
                target_output = np.array([
                    knee_moment[i],
                    ankle_moment[i]
                ], dtype=np.float32)
                
                self.data.append((main_input, condition_input, target_output))
        
        except Exception as e:
            print(f"Could not process trial {ik_path}. Error: {e}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        main_input, condition_input, target_output = self.data[idx]
        return (
            torch.from_numpy(main_input),
            torch.from_numpy(condition_input),
            torch.from_numpy(target_output)
        )

def get_data_loader(root_dir, subjects, batch_size=32):
    """
    Creates and returns a DataLoader for the stair ascent/descent dataset.
    """
    dataset = StairAscentDescentDataset(root_dir, subjects)
    # If the dataset is very large, consider using a subset for initial testing
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Check the root_dir and subject list.")
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0) # num_workers > 0 on Windows can be tricky
    return data_loader

