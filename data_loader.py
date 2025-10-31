import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob

class ProsthesisPhaseDataset(Dataset):
    """
    A PyTorch Dataset for loading pre-processed prosthesis data for a specific phase (stance or swing).
    Reads data from the 'STRIDES_processed' directory.
    """
    def __init__(self, root_dir, subjects, phase='stance'):
        """
        Args:
            root_dir (string): Directory with all the subjects' data (e.g., '.../Method/dataset_csv').
            subjects (list): List of subject identifiers to include (e.g., ['AB06', 'AB07']).
            phase (string): The phase to load, either 'stance' or 'swing'.
        """
        self.data_frames = []
        self.phase = phase
        self.root_dir = os.path.join(root_dir, 'STRIDES_processed')

        print(f"Loading '{self.phase}' phase data for subjects: {subjects}...")
        
        for subject in subjects:
            # Construct the path to the subject's processed data
            subject_path = os.path.join(self.root_dir, subject)
            if not os.path.isdir(subject_path):
                print(f"Warning: Directory not found for subject {subject} at {subject_path}")
                continue
            
            # Find all CSV files for the subject
            csv_files = glob.glob(os.path.join(subject_path, '*.csv'))
            
            for file_path in csv_files:
                df = pd.read_csv(file_path)
                # Filter for the desired phase
                phase_df = df[df['phase'] == self.phase].copy()
                if not phase_df.empty:
                    self.data_frames.append(phase_df)

        if not self.data_frames:
            raise ValueError(f"No data loaded for phase '{self.phase}'. Check the directory structure and CSV contents.")

        # Concatenate all data into a single DataFrame
        self.data = pd.concat(self.data_frames, ignore_index=True)
        
        # --- Pre-calculate derivatives and prepare data ---
        # Calculate knee angular velocity (knee_angle_r_dot)
        # We group by cycle and file origin to avoid calculating gradient across different trials
        self.data['knee_angle_r_dot'] = self.data.groupby(['cycle', 'stairHeight'])['knee_angle_r'].transform(
            lambda x: np.gradient(x, self.data.loc[x.index, 'normalized_time'])
        )
        
        # Handle potential NaN values from calculations
        self.data.fillna(method='ffill', inplace=True)
        self.data.fillna(method='bfill', inplace=True)

        print(f"Dataset loaded successfully. Total samples for '{self.phase}' phase: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data.iloc[idx]

        # --- Inputs for the FiLM network ---
        # Main Input: [normalized_phase, knee_angle, knee_angle_dot]
        main_input = np.array([
            sample['normalized_time'],
            sample['knee_angle_r'],
            sample['knee_angle_r_dot']
        ], dtype=np.float32)

        # Condition Input: [stairHeight]
        condition_input = np.array([sample['stairHeight']], dtype=np.float32)

        # --- Targets and values for loss calculation ---
        # The direct target for the loss function is the measured knee moment
        target_moment = np.array([sample['knee_angle_r_moment']], dtype=np.float32)
        
        # We also need to pass knee_angle and knee_angle_dot to the training loop
        # to compute the impedance loss.
        loss_calculation_data = np.array([
            sample['knee_angle_r'],
            sample['knee_angle_r_dot']
        ], dtype=np.float32)

        return (
            torch.from_numpy(main_input),
            torch.from_numpy(condition_input),
            torch.from_numpy(target_moment),
            torch.from_numpy(loss_calculation_data)
        )

def get_data_loader(root_dir, subjects, phase, batch_size=64, num_workers=4, pin_memory=True):
    """
    Creates and returns a DataLoader for the prosthesis dataset.
    """
    dataset = ProsthesisPhaseDataset(root_dir=root_dir, subjects=subjects, phase=phase)
    data_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        drop_last=True,
        pin_memory=pin_memory
    )
    return data_loader

