% convert_to_csv.m
%
% 功能：
%   加载STRIDES数据集的.mat文件，提取ik, id, imu, gon, gcRight表格以及
%   stairHeight条件参数，将它们合并后保存为一个干净的.csv文件。
%
% 如何运行：
%   1. 在MATLAB的命令行窗口中，定义输入和输出文件夹路径。
%   2. 然后调用 convert_strides_dataset 函数。
%
%   示例:
%   >> input_dir = 'E:\文档\北大\实验室\Tmech2025TerrainParameterization\Method\dataset';
%   >> output_dir = 'E:\文档\北大\实验室\Tmech2025TerrainParameterization\Method\dataset_csv';
%   >> convert_strides_dataset(input_dir, output_dir);
%

function convert_strides_dataset(input_dir, output_dir)
    % 定义要处理的受试者和条件
    subjects = {'AB15', 'AB16', 'AB17', 'AB18', 'AB19', 'AB20', 'AB21', 'AB23', 'AB24', 'AB25', 'AB27', 'AB28', 'AB30'};
    conditions = {
        'stairascent-walk', 'stairascent', 'stairdescent-walk', ...
        'stairdescent', 'walk-stairascent'
    };

    fprintf('开始转换STRIDES数据集 (包含IMU, GON, GC, StairHeight)...\n');
    files_found = 0;

    for i = 1:length(subjects)
        subject = subjects{i};
        for j = 1:length(conditions)
            condition = conditions{j};
            
            mat_path = fullfile(input_dir, 'STRIDES', subject, [condition, '.mat']);
            
            if isfile(mat_path)
                files_found = files_found + 1;
                fprintf('正在处理: %s\n', mat_path);
                
                try
                    loaded_data = load(mat_path);
                    
                    if ~isfield(loaded_data, 'strides')
                        fprintf('  - 警告: 在文件中未找到 "strides" 变量，跳过。\n');
                        continue;
                    end
                    
                    strides_cell = loaded_data.strides;
                    num_strides = length(strides_cell);
                    all_tables = {};
                    
                    for k = 1:num_strides
                        stride_struct = strides_cell{k};
                        
                        % --- 1. 提取所有需要的表格 ---
                        ik_table = stride_struct.ik;
                        id_table = stride_struct.id;
                        imu_table = stride_struct.imu;
                        gon_table = stride_struct.gon;
                        gcRight_table = stride_struct.gcRight;
                        
                        % --- 2. 提取 stairHeight ---
                        stair_height = NaN; % 默认值为NaN (Not a Number)
                        if isfield(stride_struct, 'conditions') && isfield(stride_struct.conditions, 'stairHeight')
                            % 确保stairHeight不为空
                            if ~isempty(stride_struct.conditions.stairHeight)
                                stair_height = stride_struct.conditions.stairHeight;
                            end
                        end
                        
                        % --- 3. 合并表格 ---
                        % 使用 outerjoin 和 MergeKeys=true 来智能合并
                        % 这会基于所有共有的列名（如'time'）来合并
                        temp_table1 = outerjoin(ik_table, id_table, 'MergeKeys', true);
                        temp_table2 = outerjoin(temp_table1, imu_table, 'MergeKeys', true);
                        temp_table3 = outerjoin(temp_table2, gon_table, 'MergeKeys', true);
                        combined_table = outerjoin(temp_table3, gcRight_table, 'MergeKeys', true);
                        
                        % --- 4. 添加 stairHeight 列 ---
                        % 创建一个与合并后表格行数相同，值全为stair_height的列
                        stair_height_col = repmat(stair_height, height(combined_table), 1);
                        % 将这个新列添加到表格中
                        combined_table.stairHeight = stair_height_col;
                        
                        all_tables{end+1} = combined_table;
                    end
                    
                    if isempty(all_tables)
                        fprintf('  - 警告: 文件中没有可处理的步态周期，跳过。\n');
                        continue;
                    end

                    final_table = vertcat(all_tables{:});
                    
                    % --- 5. 创建输出路径并保存 ---
                    relative_path = fullfile('STRIDES', subject, [condition, '.csv']);
                    output_path = fullfile(output_dir, relative_path);
                    
                    [output_folder, ~, ~] = fileparts(output_path);
                    if ~exist(output_folder, 'dir')
                       mkdir(output_folder);
                    end
                    
                    writetable(final_table, output_path);
                    
                catch ME
                    fprintf('  - 错误: 处理文件时出错: %s\n', ME.message);
                    fprintf('    在第 %d 行\n', ME.stack(1).line);
                end
            else
                fprintf('信息: 文件未找到，跳过: %s\n', mat_path);
            end
        end
    end
    
    if files_found == 0
        fprintf('\n未找到任何文件。请检查您的输入路径和文件夹结构。\n');
    else
        fprintf('\n转换完成！共处理 %d 个文件。\n', files_found);
    end
end