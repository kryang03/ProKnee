import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
from scipy.io import loadmat

class StairAscentDescentDataset(Dataset):
    """
    Dataset for stair ascent and descent from the Camargo et al. 2021 dataset,
    adapted to read .mat files.
    """
    def __init__(self, root_dir, subjects, task_types=['asc', 'desc'], stair_heights=['10', '15', '20']):
        self.data = []
        self.root_dir = root_dir
        
        print("Loading dataset from .mat files...")
        for subject in subjects:
            for task in task_types:
                for height in stair_heights:
                    # Find all trial directories for this condition
                    trial_pattern = os.path.join(root_dir, subject, 'Stairs', f'{task}_{height}_*')
                    trial_dirs = glob.glob(trial_pattern)
                    
                    for trial_dir in trial_dirs:
                        # Assuming there is one .mat file per trial directory
                        mat_files = glob.glob(os.path.join(trial_dir, '*.mat'))
                        if mat_files:
                            self._process_trial(mat_files[0], float(height))

        if not self.data:
            raise ValueError("No data loaded. Check your `root_dir` and the structure of your .mat files.")
        print(f"Dataset loaded. Total samples: {len(self.data)}")

    def _process_trial(self, mat_path, stair_height):
        """
        Processes a single trial from a .mat file.
        """
        try:
            # Load the .mat file
            mat_data = loadmat(mat_path)
            
            # --- IMPORTANT ---
            # You need to know the structure of your .mat file. 
            # It's loaded as a Python dictionary. Print `mat_data.keys()` to inspect it.
            # Let's assume the data is in a structure named 'data'.
            # Replace 'data' with the actual key in your file.
            if 'data' not in mat_data:
                print(f"Warning: Key 'data' not found in {mat_path}. Available keys: {mat_data.keys()}")
                return
            
            data_struct = mat_data['data']

            # --- IMPORTANT ---
            # Now, access the columns. The names 'time', 'knee_angle_r', etc.,
            # are placeholders. You MUST replace them with the actual field names
            # from your .mat file structure.
            # Example: If your .mat file has a field named 'RightKneeAngle',
            # you would use data_struct['RightKneeAngle'][0,0].flatten()
            
            # Assuming the structure is like a MATLAB struct, access fields like this:
            time = data_struct['time'][0,0].flatten()
            knee_angle = data_struct['knee_angle_r'][0,0].flatten()
            ankle_angle = data_struct['ankle_angle_r'][0,0].flatten()
            knee_moment = data_struct['knee_angle_r_moment'][0,0].flatten()
            ankle_moment = data_struct['ankle_angle_r_moment'][0,0].flatten()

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
            print(f"Could not process trial {mat_path}. Error: {e}")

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
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    return data_loader

