# B6G_2 Optimization - Task List

## Implementation Tasks

- [ ] 1. **创建消融实验文档**
    - [x] 1.1. 初始化实验记录表格
        - *Goal*: 建立结构化的实验记录文档，用于跟踪各版本的性能指标
        - *Details*: 创建包含版本描述、loss、准确率等字段的表格
        - *Requirements*: 消融实验设计需求
    - [ ] 1.2. 记录原始版本性能
        - *Goal*: 运行原始代码并记录性能指标作为基准
        - *Details*: 使用指定命令运行训练，记录一个epoch后的loss和准确率
        - *Requirements*: 消融实验设计需求
- [ ] 2. **实现SVD特征提取优化**
    - [ ] 2.1. 在Encoder中添加SVD分解逻辑
        - *Goal*: 使Encoder能够从信道矩阵H中提取主奇异向量和奇异值特征
        - *Details*: 在Encoder的forward方法中实现SVD分解，并与原有特征融合
        - *Requirements*: SVD特征提取需求
    - [ ] 2.2. 验证SVD优化版本性能
        - *Goal*: 运行SVD优化版本并记录性能指标
        - *Details*: 使用指定命令运行训练，记录一个epoch后的loss和准确率，并更新实验文档
        - *Requirements*: 消融实验设计需求
- [ ] 3. **实现Curriculum Learning训练策略**
    - [ ] 3.1. 修改训练数据生成逻辑
        - *Goal*: 实现从高信噪比到低信噪比的渐进式训练策略
        - *Details*: 修改ChannelDataset类，使其支持分阶段调整信噪比范围
        - *Requirements*: Curriculum Learning策略需求
    - [ ] 3.2. 验证Curriculum Learning优化版本性能
        - *Goal*: 运行Curriculum Learning优化版本并记录性能指标
        - *Details*: 使用指定命令运行训练，记录一个epoch后的loss和准确率，并更新实验文档
        - *Requirements*: 消融实验设计需求
- [ ] 4. **实现组合优化版本**
    - [ ] 4.1. 合并SVD和Curriculum Learning优化
        - *Goal*: 创建同时包含两种优化的版本
        - *Details*: 在同一代码基础上应用SVD特征提取和Curriculum Learning策略
        - *Requirements*: 组合优化需求
    - [ ] 4.2. 验证组合优化版本性能
        - *Goal*: 运行组合优化版本并记录性能指标
        - *Details*: 使用指定命令运行训练，记录一个epoch后的loss和准确率，并更新实验文档
        - *Requirements*: 消融实验设计需求
- [ ] 5. **确定最佳优化策略**
    - [ ] 5.1. 分析各版本性能数据
        - *Goal*: 对比各实验版本的性能指标，找出最佳优化策略
        - *Details*: 比较各版本与原始版本的loss和准确率差异
        - *Requirements*: 消融实验分析需求
    - [ ] 5.2. 总结实验结果
        - *Goal*: 形成最终的优化方案建议
        - *Details*: 编写实验总结报告，说明各优化点的效果和推荐方案
        - *Requirements*: 实验总结需求

## Task Dependencies

- 任务1必须在其他任务之前完成，以建立性能基准
- 任务2和任务3可以并行进行
- 任务4依赖于任务2和任务3的完成
- 任务5需要所有实验任务完成后进行

## Estimated Timeline

- 任务1: 2小时
- 任务2: 4小时
- 任务3: 4小时
- 任务4: 2小时
- 任务5: 2小时
- **总计: 14小时**