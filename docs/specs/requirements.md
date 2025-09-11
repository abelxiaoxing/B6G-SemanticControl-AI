# B6G_2 Optimization - Requirements Document

6G/B6G 内生AI "控制语义"系统优化方案，包含SVD特征提取和Curriculum Learning训练策略

## Core Features

- 实现基于SVD的信道特征提取，提升Encoder对信道状态的感知能力
- 应用Curriculum Learning训练策略，从高信噪比场景开始训练，逐步降低难度
- 保持系统中Encoder、Transmitter、Receiver三个模块的协同工作
- 通过消融实验验证各优化策略的有效性

## User Stories

- As a system designer, I want to improve the channel state feedback mechanism, so that the transmitter can make better transmission decisions
- As a researcher, I want to apply curriculum learning to train the system, so that it can learn progressively from easy to difficult scenarios
- As a developer, I want to conduct ablation studies, so that I can identify which optimization techniques are most effective

## Acceptance Criteria

- [ ] Encoder能够有效提取信道的主奇异向量和奇异值特征
- [ ] 系统支持从高信噪比到低信噪比的渐进式训练
- [ ] 保持原有系统架构，不修改link_train模块
- [ ] 完成消融实验文档，记录各优化点的效果

## Non-functional Requirements

- Performance requirements: 系统训练和推理性能不应显著下降
- Compatibility requirements: 保持与原有代码和训练流程的兼容性
- Maintainability requirements: 优化方案应易于理解和维护