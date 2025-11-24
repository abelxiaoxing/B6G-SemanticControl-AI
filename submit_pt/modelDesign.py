import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange

# ===================================================================
# 直通估计器 
# ===================================================================
class BinaryQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # 前向传播：硬阈值，输出严格的 0.0 或 1.0，满足 train.py 的断言检查
        return (input > 0.5).float()

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播：绕过阶跃函数，直接回传梯度
        # 也可以使用 F.hardtanh(grad_output) 进行截断，但直接回传通常足够
        return grad_output

class LowerBound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, bound):
        ctx.save_for_backward(inputs, inputs.new_ones(1)*bound )
        return inputs.clamp(min=bound)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, bound = ctx.saved_tensors
        pass_through_1 = (inputs >= bound)
        pass_through_2 = (grad_output < 0)
        pass_through = (pass_through_1 | pass_through_2)
        return pass_through.type(grad_output.dtype) * grad_output, None

class GDN(nn.Module):
    def __init__(self, num_features, inverse=False, gamma_init=.1, beta_bound=1e-6, gamma_bound=0.0, reparam_offset=2**-18):
        super(GDN, self).__init__()
        self._inverse = inverse
        self.num_features = num_features
        self.reparam_offset = reparam_offset
        self.pedestal = self.reparam_offset**2
        beta_init = torch.sqrt( torch.ones(num_features, dtype=torch.float) + self.pedestal )
        gama_init = torch.sqrt( torch.full( (num_features, num_features), fill_value=gamma_init, dtype=torch.float )
                                        * torch.eye(num_features, dtype=torch.float) + self.pedestal )
        self.beta = nn.Parameter( beta_init )
        self.gamma = nn.Parameter( gama_init )
        self.beta_bound = (beta_bound + self.pedestal) ** 0.5
        self.gamma_bound = (gamma_bound + self.pedestal) ** 0.5

    def _reparam(self, var, bound):
        var = LowerBound.apply( var, bound )
        return (var**2) - self.pedestal

    def forward(self, x):
        gamma = self._reparam( self.gamma, self.gamma_bound ).view(self.num_features, self.num_features, 1,1)
        beta = self._reparam( self.beta, self.beta_bound )
        norm_pool = F.conv2d( x**2, gamma, bias=beta, stride=1, padding=0)
        norm_pool = torch.sqrt(norm_pool)
        if self._inverse:
            norm_pool = x * norm_pool
        else:
            norm_pool = x / norm_pool
        return norm_pool

class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(BasicConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding='same', bias=False)
        self.gdn = GDN(out_channels)
        self.activation = nn.PReLU(num_parameters = out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.gdn(out)
        out = self.activation(out)
        return out

class BitTransformer(nn.Module):
    def __init__(self, s_qlen=4608, d_model=96, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,norm=nn.LayerNorm(d_model))
        self.pos_encoder = nn.Parameter(torch.empty(1, s_qlen, d_model))
        nn.init.trunc_normal_(self.pos_encoder, std=0.02)

    def forward(self, x):
        x = x + self.pos_encoder
        x = self.transformer_encoder(x)
        return x

class StaticQueryAttention(nn.Module):
    def __init__(self, d_model=96):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
    def forward(self, x):
        x = self.attention(x).squeeze(-1)
        return x

class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model=96, num_heads=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, bits, channel_info):
        batch_size, seq_len, _ = bits.shape
        channel_expanded = channel_info.unsqueeze(1).expand(-1, seq_len, -1)
        residual = bits
        q = self.query_proj(self.norm1(bits))
        k = self.key_proj(channel_expanded)
        v = self.value_proj(channel_expanded)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = self.output_proj(attn_output)
        bits = residual + attn_output
        residual = bits
        ffn_output = self.ffn(self.norm2(bits))
        bits = residual + ffn_output
        return bits

class CRBlock(nn.Module):
    def __init__(self, in_channels):
        super(CRBlock, self).__init__()
        self.conv_block1 = nn.Sequential(
            BasicConv(in_channels, in_channels, kernel_size = [1, 9], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [3, 1], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [1, 9], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [3, 1], stride= [1, 1]),
        )
        self.conv_block2 = nn.Sequential(
            BasicConv(in_channels, in_channels, kernel_size = [1, 5], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [3, 1], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [1, 5], stride= [1, 1]),
            BasicConv(in_channels, in_channels, kernel_size = [3, 1], stride= [1, 1]),
        )
        self.conv1x1 = BasicConv(in_channels * 2, in_channels, kernel_size=1)

    def forward(self, x):
        out1 = self.conv_block1(x)
        out2 = self.conv_block2(x)
        out = torch.cat((out1, out2), dim=1)
        out = self.conv1x1(out)
        out = out + x
        return out

# ===================================================================
# Encoder (最大化利用反馈信道)
# ===================================================================
class Encoder(torch.nn.Module):
    def __init__(self, num_re=96, num_tx_ant=32, num_rx_ant=4, num_data_subcarriers=144):
        super(Encoder, self).__init__()
        self.hidden_channels = 16
        self.conv_in = BasicConv(8, self.hidden_channels, kernel_size = 1, stride= 1)
        self.conv_body = nn.Sequential(
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels)
        )
        self.conv_out = nn.Conv2d(self.hidden_channels, num_rx_ant, kernel_size=3, padding=1)
        
        # 支持复数反馈
        self.linear = nn.Linear(num_tx_ant*num_data_subcarriers*num_rx_ant, num_re * 2) 

    def forward(self, h, snr):
        # h: [bs, 4, 32, 1, 144]
        h_real = torch.real(h).squeeze(-2)
        h_imag = torch.imag(h).squeeze(-2)
        h_in = torch.cat([h_real, h_imag], dim=1) # [bs, 8, 32, 144]
        
        x = self.conv_in(h_in)
        x = self.conv_body(x)
        x = self.conv_out(x) # [bs, 4, 32, 144]
        x = x.flatten(1)
        
        out = self.linear(x) # [bs, 192]
        
        # 将输出分为实部和虚部，构造复数张量
        u_real = out[:, :96]
        u_imag = out[:, 96:]
        
        # 返回复数，利用 train.py 中的 g*U 计算
        U = torch.complex(u_real, u_imag) # [bs, 96]
        return U

# ===================================================================
# Transmitter
# ===================================================================
class Transmitter(torch.nn.Module):
    def __init__(self, num_tx_ant=32, num_data_subcarriers=144, num_data_symbols=1):
        super(Transmitter, self).__init__()
        self._num_tx_ant = num_tx_ant
        self._num_data_subcarriers = num_data_subcarriers
        self._num_data_symbols = num_data_symbols
        feedback_dim = 96
        self.ctrl_bits = 5
        num_bits = num_tx_ant * num_data_subcarriers * num_data_symbols
        
        # 反馈处理：现在输入包含 SNR 和复数反馈
        self.channel_processor = nn.Sequential(
            nn.Linear(feedback_dim * 2 + 1, 192), # +1 for SNR
            nn.GELU(),
            nn.Linear(192, 96)
        )

        self.precoding_net = nn.Sequential(
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, num_tx_ant * num_tx_ant * 2)
        )
        
        # 控制位生成
        self._ctrl_head = nn.Linear(num_bits + 2*feedback_dim + 1, 64) # +1 for SNR
        self._ctrl_head2 = nn.Linear(64, self.ctrl_bits)
        
        self.conv_embedding_bit = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.PReLU(num_parameters=32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=64),
            nn.Conv1d(64, feedback_dim, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=feedback_dim),
        )

        self.transformer = BitTransformer(s_qlen = 4608, d_model=feedback_dim, num_heads=8, num_layers=2)
        self.cross_fusion = CrossAttentionFusion(d_model=feedback_dim, num_heads=4)
        
        self.symbol_mapper = nn.Sequential(
            nn.Linear(feedback_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def _generate_precoding_matrix(self, precoding_weights):
        """生成满足功率约束的预编码矩阵"""
        precoding_real = precoding_weights[:, :self._num_tx_ant*self._num_tx_ant]
        precoding_imag = precoding_weights[:, self._num_tx_ant*self._num_tx_ant:]
        precoding_matrix_real = precoding_real.view(-1, self._num_tx_ant, self._num_tx_ant)
        precoding_matrix_imag = precoding_imag.view(-1, self._num_tx_ant, self._num_tx_ant)
        precoding_matrix = torch.complex(precoding_matrix_real, precoding_matrix_imag)
        power = torch.sum(torch.abs(precoding_matrix) ** 2, dim=(-2, -1), keepdim=True)
        precoding_matrix = precoding_matrix / torch.sqrt(power + 1e-8)
        return precoding_matrix

    def forward(self, bits, feedback_info, snr):
        # snr: [bs] -> [bs, 1]
        snr = snr.view(-1, 1)
        snr_norm = snr / 20.0 # 归一化

        batch_size = bits.shape[0]
        original_bits = bits
        
        # 处理信道反馈
        feedback_real = torch.real(feedback_info)
        feedback_imag = torch.imag(feedback_info)
        # 修改：拼接 SNR
        feedback_features = torch.cat([feedback_real, feedback_imag, snr_norm], dim=-1)
        channel_features = self.channel_processor(feedback_features)
        
        precoding_weights = self.precoding_net(channel_features)
        precoding_matrix = self._generate_precoding_matrix(precoding_weights)
        
        # 比特处理
        bits = bits.unsqueeze(1)
        bits = self.conv_embedding_bit(bits)
        bits = bits.transpose(1, 2)
        bits = self.transformer(bits)

        feedback_info_stacked = torch.stack([torch.real(feedback_info), torch.imag(feedback_info)], dim=-1)
        feedback_info_embedded = torch.mean(feedback_info_stacked, dim=-1)
        
        fused_features = self.cross_fusion(bits, feedback_info_embedded)
        
        symbol_features = self.symbol_mapper(fused_features)
        symbols = torch.complex(symbol_features[:, :, 0], symbol_features[:, :, 1])
        
        x_out = symbols.view(batch_size, self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers)
        x_out_reshaped = x_out.view(batch_size, self._num_tx_ant, -1)
        x_out_precoded = torch.bmm(precoding_matrix, x_out_reshaped)
        x_out = x_out_precoded.view(batch_size, self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers)
        
        x_out = x_out * 2.0
        energy = torch.mean(torch.sum(torch.abs(x_out) ** 2, dim=1, keepdim=True), dim=(1, 2, 3), keepdim=True)
        x_out = x_out / torch.sqrt(energy + 1e-8)

        # 生成控制位
        ctrl_input_real = torch.real(feedback_info)
        ctrl_input_imag = torch.imag(feedback_info)
        # 加入 SNR 输入，增强控制判断
        ctrl_input_combined = torch.cat([original_bits, ctrl_input_real, ctrl_input_imag, snr_norm], dim=1)
        
        ctrl_hidden = F.relu(self._ctrl_head(ctrl_input_combined))
        ctrl_logits = self._ctrl_head2(ctrl_hidden)
        
        # 使用 BinaryQuantizer 判断,保持前向是 0/1，但反向有梯度
        ctrl_probs = torch.sigmoid(ctrl_logits)
        ctrl_bits = BinaryQuantizer.apply(ctrl_probs)
        
        x_out = x_out.to(torch.complex64)
        return x_out, ctrl_bits

# ===================================================================
# Receiver
# ===================================================================
class Receiver(torch.nn.Module):
    def __init__(self, num_data_subcarriers=144, ctrl_bits=5, num_rx_ant=4, **kwargs):
        super().__init__()
        self.hidden_channels = 32
        self.ctrl_bits = ctrl_bits
        self.num_data_subcarriers = num_data_subcarriers
        
        # 输入维度 +1 (SNR)
        self.ctrl_processor = nn.Sequential(
            nn.Linear(ctrl_bits + 1, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        self.channel_processor = nn.Sequential(
            BasicConv(num_rx_ant*2, 16, kernel_size=3, stride=1),
            BasicConv(16, 32, kernel_size=3, stride=1),
            nn.AdaptiveAvgPool2d((1, num_data_subcarriers))
        )
        
        self.equalizer = nn.Sequential(
            BasicConv(num_rx_ant*2, 32, kernel_size=1, stride=1),
            BasicConv(32, num_rx_ant*2, kernel_size=1, stride=1)
        )
        
        self.feature_extractor = nn.Sequential(
            BasicConv(num_rx_ant*4 + 32 + 64, self.hidden_channels, kernel_size=3, stride=1),
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels)
        )
        
        self.attention = nn.Sequential(
            nn.Conv2d(self.hidden_channels, self.hidden_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden_channels // 4, self.hidden_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.conv_out = BasicConv(self.hidden_channels, 1, kernel_size=1, stride=1)

    def _channel_equalization(self, y, h):
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h_combined = torch.cat([h_real, h_imag], dim=1)
        h_eq = self.equalizer(h_combined)
        
        y_real = torch.real(y)
        y_imag = torch.imag(y)
        y_combined = torch.cat([y_real, y_imag], dim=1)
        y_expanded = y_combined.unsqueeze(2).expand(-1, -1, h.shape[2], -1)
        
        y_eq = y_expanded * h_eq
        return y_eq

    def forward(self, y, h, ctrl_bits, snr):
        y = y.squeeze(2)
        h = h.squeeze(3)
        
        snr = snr.view(-1, 1)
        snr_norm = snr / 20.0
        
        # 1. 处理控制比特 (结合 SNR)
        ctrl_in = torch.cat([ctrl_bits, snr_norm], dim=1)
        ctrl_features = self.ctrl_processor(ctrl_in)
        ctrl_features = ctrl_features.unsqueeze(2).unsqueeze(3).expand(-1, -1, 32, self.num_data_subcarriers)
        
        # 2. 信道特征
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h_combined = torch.cat([h_real, h_imag], dim=1)
        channel_features = self.channel_processor(h_combined)
        channel_features = channel_features.expand(-1, -1, 32, -1)
        
        # 3. 均衡
        y_eq = self._channel_equalization(y, h)
        
        # 4. 组合
        y_real = torch.real(y)
        y_imag = torch.imag(y)
        y_combined = torch.cat([y_real, y_imag], dim=1)
        y_expanded = y_combined.unsqueeze(2).expand(-1, -1, h.shape[2], -1)
        
        x = torch.cat([y_expanded, y_eq, channel_features, ctrl_features], dim=1)

        # 5. 提取与输出
        x = self.feature_extractor(x)
        attention_weights = self.attention(x)
        x = x * attention_weights
        x = self.conv_out(x)
        llr = x.flatten(1)

        return llr