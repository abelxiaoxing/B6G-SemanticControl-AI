import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import os
from submit_pt.modelDesign import *
import numpy as np
import math
from AdaMuon.opt_config import configure_optimizers
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
from rich import print as rich_print

# 初始化分布式训练
def setup_distributed():
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return torch.device("cuda", int(os.environ["LOCAL_RANK"]))

# 统一设备
device = setup_distributed() if 'RANK' in os.environ else torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 系统参数设置
NUM_UPLINK_SUBCARRIERS = 96 #上行链路子载波数
NUM_UPLINK_SYMBOLS = 1 #上行链路符号数

NUM_DOWNLINK_DATA_SUBCARRIERS = 144 #下行链路数据子载波数
NUM_DOWNLINK_DATA_SYMBOLS = 1 #下行链路数据符号数
NUM_DOWNLINK_CTRL_BITS = 5 #下行链路控制位数
NUM_DOWNLINK_TX = 32 #下行链路天线数
NUM_DOWNLINK_RX = 4 #下行链路天线数

SEPARATE_REAL_IMAG = 2 #分离实部和虚部
NUM_MAX_BITS = NUM_DOWNLINK_DATA_SUBCARRIERS * NUM_DOWNLINK_DATA_SYMBOLS * 32 #最大比特数

SNR_DL_RANGE = [-20, 20] #下行链路信噪比范围
SNR_UL_RANGE = [-20, 0] #上行链路信噪比范围

# 自定义数据集类
class ChannelDataset(torch.utils.data.Dataset):
    def __init__(self, h_data, num_samples, curriculum_phase=0):
        self.h_data = h_data
        self.num_samples = num_samples
        self.curriculum_phase = curriculum_phase
        # 定义不同阶段的信噪比范围
        self.snr_ranges = [
            [10, 20],    # 第0阶段：高信噪比
            [5, 15],     # 第1阶段：中高信噪比
            [0, 10],     # 第2阶段：中等信噪比
            [-10, 10],   # 第3阶段：低中等信噪比
            [-20, 20]    # 第4阶段：全范围信噪比（原始范围）
        ]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 随机选择一个信道样本
        h_sample = self.h_data[np.random.choice(self.h_data.shape[0], 1, replace=False)].squeeze(0)
        # 生成随机数据
        b_data = torch.randint(0, 2, (NUM_MAX_BITS,), dtype=torch.float32)
        
        # 根据curriculum_phase选择信噪比范围
        snr_dl_range = self.snr_ranges[self.curriculum_phase]
        snr_ul_range = [-20, 0]  # 上行链路信噪比范围保持不变
        
        # 生成指定范围内的随机信噪比
        snr_dl = torch.randn(1) * (snr_dl_range[1] - snr_dl_range[0]) + snr_dl_range[0]
        snr_ul = torch.randn(1) * (snr_ul_range[1] - snr_ul_range[0]) + snr_ul_range[0]
        
        # 转换为标量
        snr_dl = torch.tensor(snr_dl.item(), dtype=torch.float32)
        snr_ul = torch.tensor(snr_ul.item(), dtype=torch.float32)

        return torch.tensor(h_sample, dtype=torch.complex64), b_data, snr_dl, snr_ul

# 链路定义
class link_train(nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = Encoder()
        self._transmitter = Transmitter()
        self._receiver = Receiver()

        self._num_uplink_subcarriers = NUM_UPLINK_SUBCARRIERS
        self._num_uplink_symbols = NUM_UPLINK_SYMBOLS
        self._num_downlink_data_subcarriers = NUM_DOWNLINK_DATA_SUBCARRIERS
        self._num_downlink_data_symbols = NUM_DOWNLINK_DATA_SYMBOLS
        self._num_downlink_ctrl_bits = NUM_DOWNLINK_CTRL_BITS
        self._num_downlink_tx = NUM_DOWNLINK_TX

    def forward(self, h_train, b_data, snr_dl, snr_ul):
        batch_size = h_train.shape[0]
        H = h_train
        # 上行链路
        # 上行链路传输
        U = self._encoder(H, snr_dl)
        # 上行链路归一化
        energy = torch.mean(torch.abs(U) ** 2, dim=1, keepdim=True)
        U = U / torch.sqrt(energy)
        # 上行链路信道
        g = torch.complex(torch.randn_like(U, dtype=torch.float32) / np.sqrt(2), torch.randn_like(U, dtype=torch.float32) / np.sqrt(2))
        n_ul = g * torch.sqrt(torch.reshape(10 ** (-snr_ul / 10.0), [-1, 1]))
        I = U + n_ul

        # 下行链路传输
        X, b_ctrl = self._transmitter(b_data, I, snr_dl)
        # 维度检查
        if not torch.all(torch.eq(b_ctrl, b_ctrl * b_ctrl)):
            raise AssertionError("控制位格式错误!")
        # 下行链路归一化
        energy = torch.mean(torch.sum(torch.abs(X) ** 2, dim=1, keepdim=True), dim=(1, 2, 3), keepdim=True)
        X = X / torch.sqrt(energy)
        # 下行链路信道
        X = X.unsqueeze(1)
        Y = torch.sum(H * X, dim=2)
        g = torch.complex(torch.randn_like(Y, dtype=torch.float32) / np.sqrt(2), torch.randn_like(Y, dtype=torch.float32) / np.sqrt(2))
        n_dl = g * torch.sqrt(torch.reshape(10 ** (-snr_dl / 10.0), [-1, 1, 1, 1]))
        Y = Y + n_dl
        # 下行链路接收
        c_data = self._receiver(Y, H, b_ctrl, snr_dl)

        return c_data

class RampCosineLRSchedule(torch.optim.lr_scheduler.LambdaLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_ramp_steps: int,
        num_max_steps: int,
        min_val: float = 1e-12,
    ):
        self._num_ramp_steps = num_ramp_steps
        self._max_steps = num_max_steps
        self._min_val = min_val

        def step_fn(step):
            if step < num_ramp_steps:
                return max(min(step / num_ramp_steps, 1.0), min_val)
            else:
                angle = (step - num_ramp_steps) / num_max_steps * math.pi / 2
                return max(math.cos(angle), min_val)

        super().__init__(optimizer=optimizer, lr_lambda=step_fn)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

# 设置随机种子
def setup_seed(seed, rank=0):
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    np.random.seed(seed + rank)
    torch.backends.cudnn.deterministic = True

# 获取当前进程的rank
rank = int(os.environ.get("RANK", 0))
setup_seed(3407, rank)

# 数据加载
H_train = np.load('./data/H_train.npy')
print(H_train.shape)

# 创建数据集和数据加载器
NUM_TRAINING_SAMPLES = 500000
# 初始化为第0阶段（高信噪比）
dataset = ChannelDataset(H_train, NUM_TRAINING_SAMPLES, curriculum_phase=0)
BATCH_SIZE = 16

# 使用DistributedSampler
if 'RANK' in os.environ:
    sampler = DistributedSampler(dataset)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4)
else:
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

# 训练参数
NUM_EPOCHS = 1

# 模型、优化器和损失函数
model = link_train().to(device)
if 'RANK' in os.environ:
    model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])], output_device=int(os.environ["LOCAL_RANK"]), find_unused_parameters=True)

# 使用AdaMuon优化器
optimizers = configure_optimizers(model.named_parameters(), weight_decay=0.1, learning_rate=6e-4)
criterion = nn.BCEWithLogitsLoss()
# 为每个优化器创建学习率调度器
lr_schedulers = [RampCosineLRSchedule(optimizer, num_ramp_steps=20, num_max_steps=NUM_TRAINING_SAMPLES//BATCH_SIZE*NUM_EPOCHS) for optimizer in optimizers]

# 训练循环
# Curriculum Learning训练策略参数
NUM_CURRICULUM_PHASES = 5  # 训练阶段数
EPOCHS_PER_PHASE = 1  # 每个阶段的epoch数

for phase in range(NUM_CURRICULUM_PHASES):
    # 更新数据集的curriculum_phase
    dataset.curriculum_phase = phase
    
    # 重新创建数据加载器以使用更新后的数据集
    if 'RANK' in os.environ:
        sampler = DistributedSampler(dataset)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4)
    else:
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    
    print(f"Starting Curriculum Learning Phase {phase+1}/{NUM_CURRICULUM_PHASES}")
    print(f"SNR DL Range for this phase: {dataset.snr_ranges[phase]}")
    
    for epoch in range(EPOCHS_PER_PHASE):
        # 设置sampler的epoch
        if 'RANK' in os.environ:
            sampler.set_epoch(epoch)

        model.train()
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        # 创建进度条 (只在主进程中显示)
        progress = None
        train_task = None
        is_main_process = not 'RANK' in os.environ or rank == 0

        if is_main_process:
            progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeRemainingColumn(),
            )
            progress.start()
            train_task = progress.add_task(f"[green]Phase {phase+1}/{NUM_CURRICULUM_PHASES} - Epoch {epoch+1}/{EPOCHS_PER_PHASE}", total=len(dataloader))

        try:
            for batch_idx, (h_train, b_data, snr_dl, snr_ul) in enumerate(dataloader):
                # 将数据移到设备上
                h_train = h_train.to(device, dtype=torch.complex64)
                b_data = b_data.to(device, dtype=torch.float32)
                snr_dl = snr_dl.to(device, dtype=torch.float32)
                snr_ul = snr_ul.to(device, dtype=torch.float32)

                # 前向传播
                llr = model(h_train, b_data, snr_dl, snr_ul)

                # 计算损失
                loss = criterion(llr, b_data[:, :llr.shape[1]])

                # 反向传播和优化
                # 为所有优化器清零梯度
                for optimizer in optimizers:
                    optimizer.zero_grad()
                loss.backward()
                # 执行所有优化器的步骤
                for optimizer, lr_scheduler in zip(optimizers, lr_schedulers):
                    optimizer.step()
                    lr_scheduler.step()

                # 计算准确率
                acc = ((llr >= 0).float() == b_data[:, :llr.shape[1]].float()).sum() / (llr.shape[0] * llr.shape[1])

                total_loss += loss.item()
                total_acc += acc.item()
                num_batches += 1

                # 更新进度条
                if is_main_process:
                    progress.update(train_task, advance=1,
                                  description=f"[green]Phase {phase+1}/{NUM_CURRICULUM_PHASES} - Epoch {epoch+1}/{EPOCHS_PER_PHASE}[/green] - Loss: {loss.item():.4f}, Acc: {acc.item():.4f}")

            # 完成一个epoch后计算平均值
            avg_loss = total_loss / num_batches
            avg_acc = total_acc / num_batches

            # 显示epoch结果
            if is_main_process:
                rich_print(f'[bold green]Phase [{phase+1}/{NUM_CURRICULUM_PHASES}] - Epoch [{epoch+1}/{EPOCHS_PER_PHASE}] finished.[/bold green] Average Loss: {avg_loss:.4f}, Average Acc: {avg_acc:.4f}')

        finally:
            # 确保进度条正确关闭
            if progress:
                progress.stop()

# 保存模型 (只在主进程中保存)
if not 'RANK' in os.environ or rank == 0:
    torch.save(model.module._encoder.state_dict(), './submit_pt/modelSubmit/encoder.pth')
    torch.save(model.module._transmitter.state_dict(), './submit_pt/modelSubmit/transmitter.pth')
    torch.save(model.module._receiver.state_dict(), './submit_pt/modelSubmit/receiver.pth')
