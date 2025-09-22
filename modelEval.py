#=======================================================================================================================
#=======================================================================================================================
import torch
import torch.nn as nn
from submit_pt.modelDesign import *
import numpy as np
import pickle
#=======================================================================================================================
#=======================================================================================================================
# 系统参数设置
NUM_UPLINK_SUBCARRIERS = 96
NUM_UPLINK_SYMBOLS = 1

NUM_DOWNLINK_DATA_SUBCARRIERS = 144
NUM_DOWNLINK_DATA_SYMBOLS = 1
NUM_DOWNLINK_CTRL_BITS = 5
NUM_DOWNLINK_TX = 32
NUM_DOWNLINK_RX = 4

SEPARATE_REAL_IMAG = 2
NUM_MAX_BITS = NUM_DOWNLINK_DATA_SUBCARRIERS * NUM_DOWNLINK_DATA_SYMBOLS * 32

SNR_DL_RANGE = [-20, 20]
SNR_UL_RANGE = [-20, 0]
#=======================================================================================================================
#=======================================================================================================================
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
        H = torch.tensor(h_train)
        # ==============================================================================================================
        # 上行链路========================================================================================================
        # ==============================================================================================================
        # 上行链路传输
        U = self._encoder(H, snr_dl)
        # 维度检查
        assert U.shape == (batch_size, self._num_uplink_subcarriers * self._num_uplink_symbols), "维度错误!"
        # 上行链路归一化
        energy = torch.mean(torch.abs(U) ** 2, dim=1, keepdim=True)
        U = U / torch.sqrt(energy)
        # 上行链路信道
        g = torch.complex(torch.randn_like(U, dtype=torch.float32) / np.sqrt(2), torch.randn_like(U, dtype=torch.float32) / np.sqrt(2))
        n_ul = g * torch.sqrt(torch.reshape(10 ** (-snr_ul / 10.0), [-1, 1]))
        I = U + n_ul
        # ==============================================================================================================
        # ==============================================================================================================
        # ==============================================================================================================


        # ==============================================================================================================
        # 下行链路======================================================================================================
        # ==============================================================================================================
        # 下行链路传输
        X, b_ctrl = self._transmitter(b_data, I, snr_dl)
        # 维度检查
        assert X.shape == (batch_size, self._num_downlink_tx, self._num_downlink_data_symbols, self._num_downlink_data_subcarriers), "维度错误!"
        assert b_ctrl.shape == (batch_size, self._num_downlink_ctrl_bits), "维度错误!"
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
        # =======================================================================================================================
        # =======================================================================================================================
        # =======================================================================================================================
        return c_data
#=======================================================================================================================
#=======================================================================================================================
# 数据加载
# 数据加载
H_train = np.load('./data/H_train.npy')
#=======================================================================================================================
#=======================================================================================================================
# 模型加载
model = link_train()
model._encoder.load_state_dict(torch.load('submit_pt/modelSubmit/encoder.pth'))
model._transmitter.load_state_dict(torch.load('submit_pt/modelSubmit/transmitter.pth'))
model._receiver.load_state_dict(torch.load('submit_pt/modelSubmit/receiver.pth'))
#=======================================================================================================================
#=======================================================================================================================
# 测试
NUM_TESTING_ITERATIONS = 2
score = 0.0
for i in range(NUM_TESTING_ITERATIONS):
    print(i)
    b_data = torch.randint(0, 2, (1, NUM_MAX_BITS), dtype=torch.float32)
    h_train = H_train[np.random.choice(H_train.shape[0], 1, replace=False)]
    snr_dl = torch.randn(1) * (SNR_DL_RANGE[1] - SNR_DL_RANGE[0]) + SNR_DL_RANGE[0]
    snr_ul = torch.randn(1) * (SNR_UL_RANGE[1] - SNR_UL_RANGE[0]) + SNR_UL_RANGE[0]

    llr = model(h_train, b_data, snr_dl, snr_ul)

    B_max = b_data.shape[1]
    B = llr.shape[1]
    B_c = torch.sum(((llr >= 0).float() == b_data[:, :B]).float())
    miu = 100.0 * (B_c + ((B_max - B) * 0.5)) / B_max

    score = score + miu
score = np.asarray(score / NUM_TESTING_ITERATIONS)
print('score = ' + str(score))
