# 消融实验记录文档

## 实验设置
- 训练命令: `uv run python -m torch.distributed.run --nproc_per_node=8 train.py`
- 训练epoch数: 1
- 评估指标: 最终loss, 最终准确率

## 实验版本记录表

| 版本描述 | 最终Loss | 最终准确率 | 备注 |
|---------|---------|----------|------|
| 原始版本(基准) |         |          |      |
| SVD特征提取优化 |         |          |      |
| Curriculum Learning训练策略 |         |          |      |
| 组合优化(SVD+Curriculum) |         |          |      |
