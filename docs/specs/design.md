# B6G_2 Optimization - Design Document

## Overview

本设计文档旨在优化6G/B6G内生AI"控制语义"系统，通过引入SVD特征提取和Curriculum Learning训练策略来提升系统性能。我们将保持原有系统架构，仅在Encoder和训练策略上进行优化，并通过消融实验验证各优化点的有效性。

## Architecture

系统保持原有的三个核心模块架构：
1. Encoder (fenc): 负责分析下行信道状态H和信噪比snrdl，生成上行控制信号U
2. Transmitter (ftx): 根据上行反馈I和snrdl处理原始数据bdata，生成发送信号X和控制比特bctrl
3. Receiver (frx): 根据接收信号Y、信道矩阵H、控制比特bctrl和snrdl恢复数据cdata

优化点主要在Encoder模块中引入SVD分解来提取信道特征，以及在训练过程中应用Curriculum Learning策略。

## Components and Interfaces

### Encoder优化
- 保持原有Encoder接口不变：`forward(self, h, snr)`
- 在forward方法中增加SVD分解步骤，提取信道矩阵H的主奇异向量和奇异值
- 将提取的特征与原有特征融合后输出

### Curriculum Learning策略
- 修改训练数据生成逻辑，从高信噪比开始训练
- 逐步降低训练数据的信噪比范围
- 保持训练流程的其他部分不变

### 消融实验设计
- 原始版本：不包含任何优化
- 版本1：仅包含SVD特征提取优化
- 版本2：仅包含Curriculum Learning训练策略
- 版本3：同时包含两个优化

## Data Models

### SVD特征数据结构
- 输入：信道矩阵H (Complex[Nrx, Ntx, Tdl, Sdl])
- 输出：提取的主奇异向量和奇异值特征
- 特征维度：与原有Encoder输出保持一致(96维)

### Curriculum Learning参数
- 初始信噪比范围：[10, 20] dB
- 最终信噪比范围：[-20, 20] dB
- 训练阶段数：4个阶段，每个阶段逐步扩大信噪比范围

## Error Handling

- 保持原有错误处理机制不变
- 在SVD分解过程中增加数值稳定性检查
- 在信噪比调整过程中确保参数在合理范围内

## Testing Strategy

- 通过消融实验验证各优化点的有效性
- 每个实验版本运行一个epoch，记录最终loss和准确率
- 使用Git管理版本，确保实验的可重现性
- 比较各版本与原始版本的性能差异，确定最佳优化策略