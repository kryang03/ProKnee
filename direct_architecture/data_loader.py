import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
import pandas as pd
import os
import glob
from positional_encoding import get_encoder

class CycleBatchSampler(Sampler):
    """
    自定义采样器：以完整的 cycle（128个时间点）为单位进行批采样
    这样可以在一个 batch 中计算 K 和 B 的平滑度损失
    
    batch_size 必须是 128 的倍数（例如 128, 256, 512, 1024）
    """
    def __init__(self, cycle_indices, batch_size, shuffle=True, drop_last=True):
        """
        Args:
            cycle_indices: List of (start_idx, end_idx) tuples, 每个代表一个完整的 cycle
            batch_size: 必须是 128 的倍数
            shuffle: 是否在每个 epoch 打乱 cycle 的顺序
            drop_last: 是否丢弃最后不完整的 batch
        """
        if batch_size % 128 != 0:
            raise ValueError(f"batch_size ({batch_size}) 必须是 128 的倍数")
        
        self.cycle_indices = cycle_indices
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.cycles_per_batch = batch_size // 128
        
    def __iter__(self):
        # 获取所有 cycle 的索引
        cycle_order = list(range(len(self.cycle_indices)))
        
        # 如果需要打乱，则随机打乱 cycle 的顺序
        if self.shuffle:
            np.random.shuffle(cycle_order)
        
        # 按 batch 组织 cycles
        num_full_batches = len(cycle_order) // self.cycles_per_batch
        
        for batch_idx in range(num_full_batches):
            # 获取当前 batch 包含的 cycles
            batch_cycles = cycle_order[
                batch_idx * self.cycles_per_batch : 
                (batch_idx + 1) * self.cycles_per_batch
            ]
            
            # 展开每个 cycle 的所有 128 个数据点索引
            batch_indices = []
            for cycle_idx in batch_cycles:
                start_idx, end_idx = self.cycle_indices[cycle_idx]
                batch_indices.extend(range(start_idx, end_idx))
            
            yield batch_indices
        
        # 处理剩余的不完整 batch
        if not self.drop_last:
            remaining = cycle_order[num_full_batches * self.cycles_per_batch:]
            if remaining:
                batch_indices = []
                for cycle_idx in remaining:
                    start_idx, end_idx = self.cycle_indices[cycle_idx]
                    batch_indices.extend(range(start_idx, end_idx))
                yield batch_indices
    
    def __len__(self):
        num_batches = len(self.cycle_indices) // self.cycles_per_batch
        if not self.drop_last and len(self.cycle_indices) % self.cycles_per_batch > 0:
            num_batches += 1
        return num_batches


class ProsthesisPhaseDataset(Dataset):
    """
    A PyTorch Dataset for loading pre-processed prosthesis data for a specific phase (stance or swing).
    Reads data from the 'STRIDES_processed' directory.
    
    ✅ 改进: 数据按 cycle 组织，支持以完整 cycle 为单位的批处理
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
                    # 添加 subject 和 file 信息以便后续分组
                    phase_df['subject'] = subject
                    phase_df['file'] = os.path.basename(file_path)
                    self.data_frames.append(phase_df)

        if not self.data_frames:
            raise ValueError(f"No data loaded for phase '{self.phase}'. Check the directory structure and CSV contents.")

        # Concatenate all data into a single DataFrame
        self.data = pd.concat(self.data_frames, ignore_index=True)
        
        # ⚠️ 关键修复: 先过滤掉目标变量缺失的行
        initial_count = len(self.data)
        self.data = self.data[self.data['knee_angle_r_moment'].notna()].copy()
        removed_count = initial_count - len(self.data)
        if removed_count > 0:
            print(f"⚠️  已移除 {removed_count} 个缺失目标值的样本 ({removed_count/initial_count*100:.1f}%)")
        
        # --- 使用数据集中预先计算好的角速度 ---
        if 'knee_angular_velocity' not in self.data.columns:
            raise ValueError("数据集中缺少 'knee_angular_velocity' 列，请确保使用更新后的 process_data.py 重新处理数据")
        
        # 将列名统一为 knee_angle_r_dot 以保持代码兼容性
        self.data['knee_angle_r_dot'] = self.data['knee_angular_velocity']
        
        # 检查是否有 NaN 值
        if self.data['knee_angle_r_dot'].isna().any():
            print("⚠️  检测到角速度中的 NaN 值，进行填充...")
            self.data['knee_angle_r_dot'] = self.data['knee_angle_r_dot'].bfill().ffill()
        
        # 最终检查: 确保没有NaN值
        if self.data.isnull().any().any():
            print("⚠️  警告: 数据中仍存在NaN值，进行最终清理...")
            self.data.dropna(inplace=True)
        
        # ✅ 新增: 构建 cycle 索引，用于批采样
        # 按 (subject, file, cycle, stairHeight) 分组，确保每个 cycle 是完整的
        self.data = self.data.sort_values(['subject', 'file', 'stairHeight', 'cycle', 'normalized_time']).reset_index(drop=True)
        
        self.cycle_indices = []
        grouped = self.data.groupby(['subject', 'file', 'cycle', 'stairHeight'])
        
        invalid_cycles = 0
        for (subject, file, cycle, height), group in grouped:
            if len(group) == 128:
                # 记录这个 cycle 的起始和结束索引
                start_idx = group.index[0]
                end_idx = group.index[-1] + 1
                self.cycle_indices.append((start_idx, end_idx))
            else:
                invalid_cycles += 1
        
        if invalid_cycles > 0:
            print(f"⚠️  警告: 发现 {invalid_cycles} 个不完整的 cycle（不是128个点），已跳过")
        
        print(f"Dataset loaded successfully.")
        print(f"  Total samples: {len(self.data)}")
        print(f"  Valid cycles (128 points each): {len(self.cycle_indices)}")
        print(f"  Expected batch sizes: multiples of 128 (e.g., 128, 256, 512, 1024)")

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

def get_data_loader(root_dir, subjects, phase, batch_size=512, num_workers=4, 
                    pin_memory=True, encoding_type='feature_engineering', encoding_dim=5,
                    shuffle=True, drop_last=True):
    """
    创建并返回用于假肢数据集的 DataLoader
    
    ✅ 改进: 使用 CycleBatchSampler 以完整 cycle 为单位进行批采样
    - batch_size 必须是 128 的倍数（例如 128, 256, 512, 1024）
    - 每个 batch 包含 batch_size/128 个完整的 cycle
    - 这样可以在 batch 内计算 K 和 B 的平滑度损失
    
    Args:
        root_dir: 数据根目录
        subjects: 受试者列表
        phase: 'stance' 或 'swing'
        batch_size: 批大小，必须是 128 的倍数（默认 512 = 4个cycles）
        num_workers: 数据加载线程数
        pin_memory: 是否使用固定内存
        encoding_type: 'feature_engineering' 或 'positional'
        encoding_dim: 编码维度
        shuffle: 是否在每个 epoch 打乱 cycle 的顺序
        drop_last: 是否丢弃最后不完整的 batch
    
    Returns:
        DataLoader with CycleBatchSampler
    """
    if batch_size % 128 != 0:
        raise ValueError(f"batch_size ({batch_size}) 必须是 128 的倍数。推荐值: 128, 256, 512, 1024")
    
    dataset = ProsthesisPhaseDataset(
        root_dir=root_dir, 
        subjects=subjects, 
        phase=phase,
        encoding_type=encoding_type,
        encoding_dim=encoding_dim
    )
    
    # 使用自定义的 CycleBatchSampler
    batch_sampler = CycleBatchSampler(
        cycle_indices=dataset.cycle_indices,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last
    )
    
    # 注意: 当使用 batch_sampler 时，不能同时指定 batch_size, shuffle, drop_last
    data_loader = DataLoader(
        dataset, 
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"DataLoader created:")
    print(f"  Batch size: {batch_size} (= {batch_size//128} cycles × 128 points)")
    print(f"  Total batches per epoch: {len(batch_sampler)}")
    print(f"  Shuffle: {shuffle}, Drop last: {drop_last}")
    
    return data_loader


def reshape_batch_by_cycle(batch_data, batch_size):
    """
    将 batch 数据重塑为 (num_cycles, 128, ...) 的形状，方便计算平滑度损失
    
    Args:
        batch_data: shape (batch_size, ...) 的张量
        batch_size: 必须是 128 的倍数
    
    Returns:
        reshaped_data: shape (num_cycles, 128, ...) 的张量
    
    Example:
        # 假设 batch_size = 512 (4 个 cycles)
        # main_input shape: (512, 3)
        main_input_by_cycle = reshape_batch_by_cycle(main_input, 512)
        # 结果 shape: (4, 128, 3)
        
        # 现在可以在时间维度（dim=1）计算梯度
        K_pred_by_cycle = reshape_batch_by_cycle(K_pred, 512)  # (4, 128)
        K_smoothness = torch.diff(K_pred_by_cycle, dim=1).pow(2).mean()
    """
    if batch_size % 128 != 0:
        raise ValueError(f"batch_size ({batch_size}) 必须是 128 的倍数")
    
    num_cycles = batch_size // 128
    original_shape = batch_data.shape
    
    # 重塑: (batch_size, ...) -> (num_cycles, 128, ...)
    if len(original_shape) == 1:
        # 1D: (batch_size,) -> (num_cycles, 128)
        return batch_data.reshape(num_cycles, 128)
    elif len(original_shape) == 2:
        # 2D: (batch_size, feature_dim) -> (num_cycles, 128, feature_dim)
        return batch_data.reshape(num_cycles, 128, original_shape[1])
    else:
        # 更高维度
        return batch_data.reshape(num_cycles, 128, *original_shape[1:])
