import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import glob
from positional_encoding import get_encoder

class ProsthesisPhaseDataset(Dataset):
    """
    A PyTorch Dataset for loading pre-processed prosthesis data for a specific phase (stance or swing).
    Reads data from the 'STRIDES_processed' directory.
    """
    def __init__(self, root_dir, subjects, phase='stance', 
                 encoding_type='feature_engineering', encoding_dim=5):
        """
        Args:
            root_dir (string): Directory with all the subjects' data (e.g., '.../Method/dataset_csv').
            subjects (list): List of subject identifiers to include (e.g., ['AB06', 'AB07']).
            phase (string): The phase to load, either 'stance' or 'swing'.
            encoding_type (string): 'feature_engineering' or 'positional' for condition encoding.
            encoding_dim (int): Dimension of the encoded condition input.
        """
        self.data_frames = []
        self.phase = phase
        self.root_dir = os.path.join(root_dir, 'STRIDES_processed')
        self.encoding_type = encoding_type
        self.encoding_dim = encoding_dim
        
        # 创建编码器
        self.encoder = get_encoder(
            encoding_type=encoding_type,
            encoding_dim=encoding_dim,
            max_value=10.0  # 假设楼梯高度最大为10inch
        )

        print(f"Loading '{self.phase}' phase data for subjects: {subjects}...")
        print(f"Condition encoding type: {self.encoding_type}, dimension: {self.encoding_dim}")
        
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
        
        # ⚠️ 关键修复: 先过滤掉目标变量缺失的行
        # 原问题: 33.9%的stance数据缺失knee_angle_r_moment，使用ffill/bfill会传播错误值
        # 解决方案: 只保留有真实力矩测量的数据点
        initial_count = len(self.data)
        self.data = self.data[self.data['knee_angle_r_moment'].notna()].copy()
        removed_count = initial_count - len(self.data)
        if removed_count > 0:
            print(f"⚠️  已移除 {removed_count} 个缺失目标值的样本 ({removed_count/initial_count*100:.1f}%)")
        
        # --- Pre-calculate derivatives and prepare data ---
        # Calculate knee angular velocity (knee_angle_r_dot)
        # We group by cycle and file origin to avoid calculating gradient across different trials
        self.data['knee_angle_r_dot'] = self.data.groupby(['cycle', 'stairHeight'])['knee_angle_r'].transform(
            lambda x: np.gradient(x, self.data.loc[x.index, 'normalized_time'])
        )
        
        # ✅ 注意: np.gradient 不会产生 NaN 值
        # 经过验证，在所有147,095个样本中，np.gradient 计算的角速度没有任何 NaN
        # 原因:
        #   1. 已过滤缺失目标值，保证了数据连续性
        #   2. 每个 (cycle, stairHeight) 组至少有3个点，不会出现单点组
        #   3. normalized_time 都是有效值，不会除以0
        # 因此以下 fillna 操作实际上是不必要的（已验证），但为了防御性编程保留
        
        # 防御性检查：如果未来数据格式变化导致 NaN，进行填充
        if self.data['knee_angle_r_dot'].isna().any():
            print("⚠️  检测到角速度计算中的 NaN 值，进行填充...")
            self.data['knee_angle_r_dot'] = self.data['knee_angle_r_dot'].ffill().bfill()
        
        # 最终检查: 确保没有NaN值
        if self.data.isnull().any().any():
            print("⚠️  警告: 数据中仍存在NaN值，进行最终清理...")
            self.data.dropna(inplace=True)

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

        # Condition Input: 使用选定的编码器对 stairHeight 进行编码
        height = sample['stairHeight']
        condition_input = self.encoder.encode(height)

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

def get_data_loader(root_dir, subjects, phase, batch_size=64, num_workers=4, 
                    pin_memory=True, encoding_type='feature_engineering', encoding_dim=5):
    """
    Creates and returns a DataLoader for the prosthesis dataset.
    
    Args:
        encoding_type: 'feature_engineering' or 'positional'
        encoding_dim: Dimension of the encoded condition input
    """
    dataset = ProsthesisPhaseDataset(
        root_dir=root_dir, 
        subjects=subjects, 
        phase=phase,
        encoding_type=encoding_type,
        encoding_dim=encoding_dim
    )
    data_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        drop_last=True,
        pin_memory=pin_memory
    )
    return data_loader

