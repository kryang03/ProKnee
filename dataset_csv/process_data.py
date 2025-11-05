import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from scipy.interpolate import interp1d
from collections import defaultdict

def process_file(input_path, output_path):
    """
    Processes a single CSV file to identify stance/swing phases, filter columns,
    and normalize each phase to 101 data points.
    Returns: (total_cycles, valid_cycles, dropped_cycles) statistics
    """
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"File not found: {input_path}")
        return None

    # 判断是否是 descent（下楼梯）
    is_descent = 'stairdescent' in os.path.basename(input_path).lower()
    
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

    # 如果是 descent（下楼梯），将 stairHeight 取反
    if is_descent and 'stairHeight' in df.columns:
        df['stairHeight'] = -df['stairHeight']

    # Find the start of each gait cycle (where Header resets)
    cycle_starts = df.index[df['Header'] == 0].tolist()
    if not cycle_starts:
        print(f"No gait cycles found in {input_path}")
        return None

    all_processed_cycles = []
    total_cycles = len(cycle_starts)
    dropped_cycles = 0
    valid_cycles = 0
    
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
            dropped_cycles += 1
            continue

        # Only process stance phase (from start to toe-off)
        stance_df = cycle_df.loc[start_index:toe_off_event_index-1]

        # Check if knee_angle_r_moment has any missing values in stance phase only
        if 'knee_angle_r_moment' in stance_df.columns:
            if stance_df['knee_angle_r_moment'].isna().any():
                # Drop this cycle if any knee_angle_r_moment value is missing in stance
                dropped_cycles += 1
                continue

        if len(stance_df) < 2:
            # Not enough data points to interpolate
            dropped_cycles += 1
            continue

        # ========================================
        # 将stance阶段归一化到128个采样点
        # ========================================
        # 原理：将stance阶段的不定长数据（例如40-60个点）统一重采样为128个点
        # 步骤1：创建归一化时间轴 [0, 100]，均匀分布128个点
        normalized_time = np.linspace(0, 100, 128)
        
        # Process Stance Phase only
        stance_processed = pd.DataFrame({'normalized_time': normalized_time})
        stance_processed['phase'] = 'stance'
        
        # 步骤2：对每一列数据进行线性插值重采样
        for col in columns_to_keep:
            if col in ['HeelStrike', 'ToeOff', 'Header']:
                continue
            # Use the first value for constant parameters like stairHeight
            if df[col].nunique() == 1:
                 stance_processed[col] = df[col].iloc[0]
                 continue
            
            # 步骤2.1：为原始stance数据创建时间轴 [0, 100]，只是一个共同的参考标尺（百分比），它让插值器知道原始的60个点和目标的128个点，分别对应在“总进度”的什么位置上。
            # len(stance_df) 是原始stance阶段的数据点数量（变长）
            original_time = np.linspace(0, 100, len(stance_df))
            
            # 步骤2.2：创建线性插值器，将原始数据映射到新的时间轴
            # 输入：original_time（原始时间点）和 stance_df[col]（原始数据值）
            interpolator = interp1d(original_time, stance_df[col], kind='linear', fill_value="extrapolate")
            
            # 步骤2.3：使用插值器在normalized_time（128个点）上计算新值
            # 这样就完成了从变长数据到固定128点的均匀采样
            stance_processed[col] = interpolator(normalized_time)
        
        # 对膝关节角度取反，使其符合标准生物力学约定（伸直为0°，屈曲为正）
        # 原始数据集中：伸直为正，屈曲为负（与标准相反）
        if 'knee_angle_r' in stance_processed.columns:
            stance_processed['knee_angle_r'] = -stance_processed['knee_angle_r']
        
        # ========================================
        # 计算膝关节角速度 (knee_angular_velocity)
        # ========================================
        # ✅ 改进策略：使用 np.gradient 获得平滑的角速度
        # np.gradient 使用二阶精度的中心差分，比简单的后向差分更平滑
        # 
        # 关于因果性的说明：
        # - 在离线数据处理中，使用中心差分（包含未来信息）是可以接受的
        # - 这是在"标注"阶段，不是实时控制
        # - 目标是获得最平滑、最准确的角速度用于训练
        # - 训练后的模型在实时运行时只使用因果输入（当前角度和角速度）
        if 'knee_angle_r' in stance_processed.columns:
            # 使用 np.gradient 计算角速度
            # 它会自动处理边界（首尾点使用前向/后向差分，中间点使用中心差分）
            knee_angular_velocity = np.gradient(
                stance_processed['knee_angle_r'].values,
                stance_processed['normalized_time'].values
            )
            
            # 将角速度添加为数据集的最后一列
            stance_processed['knee_angular_velocity'] = knee_angular_velocity
            
        # Add cycle number
        stance_processed['cycle'] = valid_cycles

        all_processed_cycles.append(stance_processed)
        valid_cycles += 1

    if not all_processed_cycles:
        print(f"No valid cycles processed for {input_path}")
        return (total_cycles, 0, total_cycles)

    final_df = pd.concat(all_processed_cycles, ignore_index=True)
    
    # Reorder columns for clarity
    id_cols = ['cycle', 'phase', 'normalized_time']
    data_cols = [col for col in final_df.columns if col not in id_cols]
    final_df = final_df[id_cols + data_cols]

    # Save the processed file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    
    drop_percentage = (dropped_cycles / total_cycles * 100) if total_cycles > 0 else 0
    print(f"Successfully processed {input_path}")
    print(f"  Total cycles: {total_cycles}, Valid: {valid_cycles}, Dropped: {dropped_cycles} ({drop_percentage:.2f}%)")
    
    return (total_cycles, valid_cycles, dropped_cycles)

def main():
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_base_dir = os.path.join(script_dir, 'STRIDES')
    output_base_dir = os.path.join(script_dir, 'STRIDES_processed')
    
    # 创建数据说明文件
    report_path = os.path.join(script_dir, 'STRIDES_processed', 'DATA_STATISTICS.md')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    if not os.path.exists(input_base_dir):
        print(f"Input directory not found: {input_base_dir}")
        return

    # Initialize global statistics
    global_total_cycles = 0
    global_valid_cycles = 0
    global_dropped_cycles = 0
    
    # 详细统计信息：按受试者和任务类型
    subject_stats = defaultdict(lambda: {
        'stairascent': {'total': 0, 'valid': 0, 'dropped': 0},
        'stairdescent': {'total': 0, 'valid': 0, 'dropped': 0}
    })
    
    # 收集所有处理信息
    processing_log = []
    
    for subject_folder in sorted(os.listdir(input_base_dir)):
        subject_path = os.path.join(input_base_dir, subject_folder)
        if os.path.isdir(subject_path):
            for filename in sorted(os.listdir(subject_path)):
                if filename.endswith('.csv'):
                    # 只处理包含 stairdescent 或 stairascent 的文件，忽略所有带 walk 的情况
                    filename_lower = filename.lower()
                    if 'walk' in filename_lower:
                        log_msg = f"Skipping {filename} (contains 'walk')"
                        print(log_msg)
                        processing_log.append(log_msg)
                        continue
                    if 'stairdescent' not in filename_lower and 'stairascent' not in filename_lower:
                        log_msg = f"Skipping {filename} (not stair ascent/descent)"
                        print(log_msg)
                        processing_log.append(log_msg)
                        continue
                    
                    # 确定任务类型
                    task_type = 'stairdescent' if 'stairdescent' in filename_lower else 'stairascent'
                    
                    input_file_path = os.path.join(subject_path, filename)
                    output_subject_path = os.path.join(output_base_dir, subject_folder)
                    output_file_path = os.path.join(output_subject_path, filename)
                    
                    log_msg = f"\nProcessing {input_file_path}..."
                    print(log_msg)
                    processing_log.append(log_msg)
                    
                    result = process_file(input_file_path, output_file_path)
                    
                    if result is not None:
                        total, valid, dropped = result
                        global_total_cycles += total
                        global_valid_cycles += valid
                        global_dropped_cycles += dropped
                        
                        # 更新受试者统计
                        subject_stats[subject_folder][task_type]['total'] += total
                        subject_stats[subject_folder][task_type]['valid'] += valid
                        subject_stats[subject_folder][task_type]['dropped'] += dropped
                        
                        log_msg = f"  Total cycles: {total}, Valid: {valid}, Dropped: {dropped}"
                        processing_log.append(log_msg)
    
    # 生成统计报告
    with open(report_path, 'w', encoding='utf-8') as f:
        # 写入标题和时间戳
        f.write("# STRIDES Dataset Processing Statistics\n\n")
        f.write(f"**Processing Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("**Data Processing Rules:**\n")
        f.write("- Only stair ascent and stair descent tasks are included\n")
        f.write("- All walking tasks are excluded\n")
        f.write("- For stair descent, stairHeight values are negated\n\n")
        f.write("---\n\n")
        
        # 全局统计
        f.write("## Overall Statistics\n\n")
        f.write(f"- **Total cycles across all files:** {global_total_cycles}\n")
        f.write(f"- **Valid cycles:** {global_valid_cycles}\n")
        f.write(f"- **Dropped cycles:** {global_dropped_cycles}\n")
        if global_total_cycles > 0:
            drop_percentage = (global_dropped_cycles / global_total_cycles * 100)
            retention_percentage = (global_valid_cycles / global_total_cycles * 100)
            f.write(f"- **Dropped percentage:** {drop_percentage:.2f}%\n")
            f.write(f"- **Retention percentage:** {retention_percentage:.2f}%\n")
        f.write("\n---\n\n")
        
        # 按任务类型统计
        f.write("## Statistics by Task Type\n\n")
        ascent_total = sum(stats['stairascent']['valid'] for stats in subject_stats.values())
        descent_total = sum(stats['stairdescent']['valid'] for stats in subject_stats.values())
        total_valid = ascent_total + descent_total
        
        f.write(f"| Task Type | Valid Cycles | Percentage |\n")
        f.write(f"|-----------|--------------|------------|\n")
        if total_valid > 0:
            f.write(f"| Stair Ascent | {ascent_total} | {ascent_total/total_valid*100:.2f}% |\n")
            f.write(f"| Stair Descent | {descent_total} | {descent_total/total_valid*100:.2f}% |\n")
            f.write(f"| **Total** | **{total_valid}** | **100.00%** |\n")
        f.write("\n---\n\n")
        
        # 按受试者统计
        f.write("## Statistics by Subject\n\n")
        f.write("| Subject | Ascent Valid | Ascent % | Descent Valid | Descent % | Total Valid | Subject % |\n")
        f.write("|---------|--------------|----------|---------------|-----------|-------------|----------|\n")
        
        for subject in sorted(subject_stats.keys()):
            stats = subject_stats[subject]
            ascent_valid = stats['stairascent']['valid']
            descent_valid = stats['stairdescent']['valid']
            subject_total = ascent_valid + descent_valid
            
            ascent_pct = (ascent_valid / subject_total * 100) if subject_total > 0 else 0
            descent_pct = (descent_valid / subject_total * 100) if subject_total > 0 else 0
            subject_pct = (subject_total / total_valid * 100) if total_valid > 0 else 0
            
            f.write(f"| {subject} | {ascent_valid} | {ascent_pct:.1f}% | {descent_valid} | {descent_pct:.1f}% | {subject_total} | {subject_pct:.2f}% |\n")
        
        f.write("\n---\n\n")
        
        # 详细的受试者统计（包含dropped信息）
        f.write("## Detailed Statistics by Subject\n\n")
        for subject in sorted(subject_stats.keys()):
            stats = subject_stats[subject]
            f.write(f"### {subject}\n\n")
            
            f.write("#### Stair Ascent\n")
            asc = stats['stairascent']
            if asc['total'] > 0:
                f.write(f"- Total cycles: {asc['total']}\n")
                f.write(f"- Valid cycles: {asc['valid']}\n")
                f.write(f"- Dropped cycles: {asc['dropped']}\n")
                f.write(f"- Retention rate: {asc['valid']/asc['total']*100:.2f}%\n")
            else:
                f.write("- No data\n")
            
            f.write("\n#### Stair Descent\n")
            desc = stats['stairdescent']
            if desc['total'] > 0:
                f.write(f"- Total cycles: {desc['total']}\n")
                f.write(f"- Valid cycles: {desc['valid']}\n")
                f.write(f"- Dropped cycles: {desc['dropped']}\n")
                f.write(f"- Retention rate: {desc['valid']/desc['total']*100:.2f}%\n")
            else:
                f.write("- No data\n")
            
            f.write("\n")
        
        f.write("---\n\n")
        
        # 数据特征说明
        f.write("## Data Features\n\n")
        f.write("### Processed Features\n")
        f.write("- **Kinematic angles:** hip_flexion_r, knee_angle_r, ankle_angle_r\n")
        f.write("- **Kinematic velocity:** knee_angular_velocity (computed using backward difference)\n")
        f.write("- **Kinetic moment:** knee_angle_r_moment\n")
        f.write("- **IMU accelerometer:** thigh_Accel_X, thigh_Accel_Y, thigh_Accel_Z\n")
        f.write("- **IMU gyroscope:** thigh_Gyro_X, thigh_Gyro_Y, thigh_Gyro_Z\n")
        f.write("- **Anatomical positions:** knee_sagittal, hip_sagittal, hip_frontal\n")
        f.write("- **Task condition:** stairHeight (positive for ascent, negative for descent)\n\n")
        
        f.write("### Data Processing Notes\n")
        f.write("- Each gait cycle is normalized to 128 time points (0-100%)\n")
        f.write("- Only stance phase is included\n")
        f.write("- Knee angle sign convention: positive = flexion, negative = extension\n")
        f.write("- Knee angular velocity: computed using np.gradient (2nd-order central difference)\n")
        f.write("  - Provides smooth and accurate derivatives\n")
        f.write("  - Edge points use forward/backward difference automatically\n")
        f.write("  - Note: Uses future information for smoothness (acceptable in offline processing)\n")
        f.write("- Cycles with missing knee_angle_r_moment data are excluded\n")
        f.write("- Cycles without clear toe-off events are excluded\n\n")
    
    # 在控制台打印汇总
    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80)
    print(f"Total cycles across all files: {global_total_cycles}")
    print(f"Valid cycles: {global_valid_cycles}")
    print(f"Dropped cycles: {global_dropped_cycles}")
    if global_total_cycles > 0:
        drop_percentage = (global_dropped_cycles / global_total_cycles * 100)
        retention_percentage = (global_valid_cycles / global_total_cycles * 100)
        print(f"Dropped percentage: {drop_percentage:.2f}%")
        print(f"Retention percentage: {retention_percentage:.2f}%")
    print("="*80)
    
    print("\nSTATISTICS BY TASK TYPE")
    print("="*80)
    print(f"Stair Ascent valid cycles: {ascent_total} ({ascent_total/total_valid*100:.2f}%)")
    print(f"Stair Descent valid cycles: {descent_total} ({descent_total/total_valid*100:.2f}%)")
    print("="*80)
    
    print(f"\n✓ Detailed statistics saved to: {report_path}")

if __name__ == '__main__':
    main()
