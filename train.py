import torch
import torch.nn as nn
from submit_pt.modelDesign import *
import numpy as np
import math
from AdaMuon.opt_config import configure_optimizers

# 统一设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    
setup_seed(3407)
# 数据加载
H_train = np.load('./data/H_train.npy')
print(H_train.shape)

# 训练
BATCH_SIZE = 128
NUM_TRAINING_ITERATIONS = 500000
model = link_train().to(device)
# 使用AdaMuon优化器
optimizers = configure_optimizers(model.named_parameters(), weight_decay=0.1, learning_rate=1e-4)
criterion = nn.BCEWithLogitsLoss()
# 为每个优化器创建学习率调度器
lr_schedulers = [RampCosineLRSchedule(optimizer, num_ramp_steps=20, num_max_steps=NUM_TRAINING_ITERATIONS) for optimizer in optimizers]

for i in range(NUM_TRAINING_ITERATIONS):
    b_data = torch.randint(0, 2, (BATCH_SIZE, NUM_MAX_BITS), dtype=torch.float32, device=device)
    h_train = torch.tensor(H_train[np.random.choice(H_train.shape[0], BATCH_SIZE, replace=False)]).to(device)
    # snr_dl = torch.randn(BATCH_SIZE, device=device) * (SNR_DL_RANGE[1] - SNR_DL_RANGE[0]) + SNR_DL_RANGE[0]
    # snr_ul = torch.randn(BATCH_SIZE, device=device) * (SNR_UL_RANGE[1] - SNR_UL_RANGE[0]) + SNR_UL_RANGE[0]
    # 临时设置为无噪声：SNR 设置为极大值（如 1000 dB）
    snr_dl = torch.full((BATCH_SIZE,), 1000.0, device=device)
    snr_ul = torch.full((BATCH_SIZE,), 1000.0, device=device)

    llr = model(h_train, b_data, snr_dl, snr_ul)
    # loss = criterion(llr, b_data)
    loss = criterion(llr, b_data[:, :llr.shape[1]])
    # 为所有优化器清零梯度
    for optimizer in optimizers:
        optimizer.zero_grad()
    loss.requires_grad_(True)
    loss.backward()
    # 执行所有优化器的步骤
    for optimizer, lr_scheduler in zip(optimizers, lr_schedulers):
        optimizer.step()
        lr_scheduler.step()
    # acc = ((llr >= 0).float() == b_data.float()).sum() / llr.numel()
    acc = ((llr >= 0).float() == b_data[:, :llr.shape[1]].float()).sum() / llr.shape[0]/ llr.shape[1]
    print(f'迭代 {i}/{NUM_TRAINING_ITERATIONS}  损失: {loss.item():.4f} 准确率: {acc.item():.4f}')

torch.save(model._encoder.state_dict(), './submit_pt/modelSubmit/encoder.pth')
torch.save(model._transmitter.state_dict(), './submit_pt/modelSubmit/transmitter.pth')
torch.save(model._receiver.state_dict(), './submit_pt/modelSubmit/receiver.pth')