import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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
    def __init__(self,
                num_features,
                inverse=False,
                gamma_init=.1,
                beta_bound=1e-6,
                gamma_bound=0.0,
                reparam_offset=2**-18,
            ):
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
        gamma = self._reparam( self.gamma, self.gamma_bound ).view(self.num_features, self.num_features, 1,1) # expand to (C, C, 1, 1)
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
        self.gdn = GDN(out_channels)  # 归一化
        self.activation = nn.PReLU(num_parameters = out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.gdn(out)
        out = self.activation(out)
        return out


class BitTransformer(nn.Module):
    def __init__(self, s_qlen = 4608, d_model=96, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model*2,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 位置编码
        self.pos_encoder = nn.Parameter(torch.randn(1, s_qlen, d_model))

    def forward(self, x):
        """
        Args:
            x: [batch_size, 4608, 96]
        """
        x = x + self.pos_encoder
        output = self.transformer_encoder(x)

        return output

class AttentionPooling(nn.Module):
    def __init__(self, d_model=96):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
             [batch_size, seq_len]
        """
        # 计算每个位置的注意力分数
        x = self.attention(x).squeeze(-1)  # [bs, seq_len]

        return x


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model=96, num_heads=4, dropout=0.1, chunk_size=64):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.chunk_size = chunk_size

        # 降维投影以减少内存使用
        self.query_proj = nn.Linear(d_model, d_model // 2)
        self.key_proj = nn.Linear(d_model, d_model // 2)
        self.value_proj = nn.Linear(d_model, d_model // 2)
        self.output_proj = nn.Linear(d_model // 2, d_model)

        # 前馈网络 - 简化版本
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        # 层归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # 信道信息投影 - 移除不需要的投影

        # 位置编码 - 小块生成
        self.pos_encoding = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.1)

    def _scaled_dot_product_attention(self, q, k, v):
        """手动计算缩放点积注意力，避免内存爆炸"""
        # q: [bs, chunk_size, d_model//2]
        # k: [bs, seq_len, d_model//2]
        # v: [bs, seq_len, d_model//2]

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 使用softmax计算注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)

        # 应用注意力权重到value
        output = torch.matmul(attn_weights, v)

        return output

    def _chunked_attention(self, bits, channel_expanded):
        """分段计算注意力以减少内存使用"""
        batch_size, seq_len, d_model = bits.shape
        num_chunks = (seq_len + self.chunk_size - 1) // self.chunk_size

        outputs = []
        for i in range(num_chunks):
            start_idx = i * self.chunk_size
            end_idx = min((i + 1) * self.chunk_size, seq_len)

            # 提取当前chunk
            chunk_bits = bits[:, start_idx:end_idx, :]  # [bs, chunk_size, d_model]
            chunk_pos_encoding = self.pos_encoding[:, :end_idx-start_idx, :]  # [1, chunk_size, d_model]

            # 添加位置编码
            chunk_bits = chunk_bits + chunk_pos_encoding

            # 降维投影
            q = self.query_proj(self.norm1(chunk_bits))  # [bs, chunk_size, d_model//2]
            k = self.key_proj(channel_expanded)  # [bs, seq_len, d_model//2]
            v = self.value_proj(channel_expanded)  # [bs, seq_len, d_model//2]

            # 手动计算注意力
            attn_output = self._scaled_dot_product_attention(q, k, v)

            # 输出投影
            attn_output = self.output_proj(attn_output)

            outputs.append(attn_output)

        # 合并所有chunk
        return torch.cat(outputs, dim=1)  # [bs, seq_len, d_model]

    def forward(self, bits, channel_info):
        """
        Args:
            bits: [batch_size, seq_len, d_model] - 比特特征
            channel_info: [batch_size, d_model] - 信道信息
        Returns:
            fused_features: [batch_size, seq_len, d_model] - 融合特征
        """
        batch_size, seq_len, _ = bits.shape

        # 扩展信道信息到序列长度维度
        channel_expanded = channel_info.unsqueeze(1).expand(-1, seq_len, -1)  # [bs, seq_len, d_model]

        # 使用分段注意力计算
        attn_output = self._chunked_attention(bits, channel_expanded)

        # 残差连接
        bits = bits + self.dropout(attn_output)

        # 前馈网络 - 分段处理
        ffn_outputs = []
        for i in range((seq_len + self.chunk_size - 1) // self.chunk_size):
            start_idx = i * self.chunk_size
            end_idx = min((i + 1) * self.chunk_size, seq_len)

            chunk_bits = bits[:, start_idx:end_idx, :]
            ffn_output = self.ffn(self.norm2(chunk_bits))
            ffn_outputs.append(ffn_output)

        # 合并FFN输出
        ffn_output = torch.cat(ffn_outputs, dim=1)
        bits = bits + self.dropout(ffn_output)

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

class Encoder(torch.nn.Module):
    def __init__(self,
                num_re=96, # 编码后的特征维度
                num_tx_ant=32, # 发射天线数量
                num_rx_ant=4,  # 接收天线数量
                num_data_subcarriers=144,  # 子载波数量
                ):
        super(Encoder, self).__init__()
        self.hidden_channels = 16
        # forward
        self.conv_in = BasicConv(4, self.hidden_channels, kernel_size = 1, stride= 1)
        self.conv_body = nn.Sequential(
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels)
        )
        self.conv_out = nn.Conv2d(self.hidden_channels, num_rx_ant, kernel_size=3, padding=1)
        self.linear = nn.Linear(num_tx_ant*num_data_subcarriers*num_rx_ant*2, num_re)


    def forward(self, h, snr):
        # [bs, 4, 32, 1, 144]
        h_real = torch.real(h).squeeze(-2)  # [bs, 4, 32, 144]
        h_imag = torch.imag(h).squeeze(-2)  # [bs, 4, 32, 144]
        h = torch.cat([h_real, h_imag], dim=-1)
        # [bs, 4, 32, 288]
        h = self.conv_in(h)
        # [bs, hidden_channels, 32, 288]
        h = self.conv_body(h)
        # [bs, hidden_channels, 32, 288]
        h = self.conv_out(h)
        # [bs, 4, 32, 288]
        h = h.flatten(1)
        # [bs, 4*32*288]
        h = self.linear(h)
        # [bs, 96]
        return h

class Transmitter(torch.nn.Module):
    def __init__(self, num_tx_ant=32, num_data_subcarriers=144, num_data_symbols=1):
        super(Transmitter, self).__init__()
        self._num_tx_ant = num_tx_ant
        self._num_data_subcarriers = num_data_subcarriers
        self._num_data_symbols = num_data_symbols
        feedback_dim = 96
        ctrl_bits = 5
        num_bits = num_tx_ant * num_data_subcarriers * num_data_symbols
        
        # 信道状态信息处理网络
        self.channel_processor = nn.Sequential(
            nn.Linear(feedback_dim * 2, 384),  # 实部和虚部
            nn.ReLU(),
            nn.Linear(384, 384)
        )
        
        # MIMO预编码模块 - 基于信道信息生成预编码矩阵
        self.precoding_net = nn.Sequential(
            nn.Linear(384, 768),
            nn.ReLU(),
            nn.Linear(768, 1536),
            nn.ReLU(),
            nn.Linear(1536, num_tx_ant * num_tx_ant * 2)  # 实部和虚部
        )
        
        # 自适应调制编码模块
        self.modulation_head = nn.Sequential(
            nn.Linear(384, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4)  # BPSK, QPSK, 16QAM, 64QAM
        )
        
        # 数据速率控制模块
        self.rate_control = nn.Sequential(
            nn.Linear(384, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # 控制位生成网络 - 改进的实现
        # 输入维度: num_bits + 2*feedback_dim
        self._ctrl_head = nn.Linear(num_bits + 2*feedback_dim, 64)
        self._ctrl_head2 = nn.Linear(64, ctrl_bits)
        
        # 主网络处理输入
        self.conv_embedding_bit = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.PReLU(num_parameters=32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=64),
            nn.Conv1d(64, feedback_dim, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=feedback_dim),
        )

        self.transformer = BitTransformer(s_qlen = 4608, d_model=feedback_dim, num_heads=8, num_layers=2, dropout=0.1)
        self.pool = AttentionPooling(d_model=feedback_dim)

        # 使用交叉注意力融合
        self.cross_fusion = CrossAttentionFusion(d_model=feedback_dim, num_heads=4, dropout=0.1, chunk_size=64)
        
        # 符号映射网络
        self.symbol_mapper = nn.Sequential(
            nn.Linear(feedback_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # 实部和虚部
        )


    def _generate_precoding_matrix(self, precoding_weights):
        """生成满足功率约束的预编码矩阵"""
        # 分离实部和虚部
        precoding_real = precoding_weights[:, :self._num_tx_ant*self._num_tx_ant]
        precoding_imag = precoding_weights[:, self._num_tx_ant*self._num_tx_ant:]
        
        # 重塑为矩阵
        precoding_matrix_real = precoding_real.view(-1, self._num_tx_ant, self._num_tx_ant)
        precoding_matrix_imag = precoding_imag.view(-1, self._num_tx_ant, self._num_tx_ant)
        precoding_matrix = torch.complex(precoding_matrix_real, precoding_matrix_imag)
        
        # 使用SVD确保功率约束
        U, S, Vh = torch.linalg.svd(precoding_matrix, full_matrices=False)
        # 限制奇异值以满足功率约束
        S_normalized = S.to(torch.complex64) / (torch.norm(S, dim=-1, keepdim=True) + 1e-8)
        precoding_matrix_normalized = U @ torch.diag_embed(S_normalized) @ Vh
        
        return precoding_matrix_normalized

    def forward(self, bits, feedback_info, snr):
        batch_size = bits.shape[0]
        original_bits = bits  # 保存原始bits用于控制位生成
        
        # 处理信道状态信息
        feedback_real = torch.real(feedback_info)
        feedback_imag = torch.imag(feedback_info)
        feedback_features = torch.cat([feedback_real, feedback_imag], dim=-1)
        channel_features = self.channel_processor(feedback_features)  # [batch_size, 384]
        
        # MIMO预编码矩阵生成
        precoding_weights = self.precoding_net(channel_features)  # [batch_size, 2*num_tx_ant*num_tx_ant]
        precoding_matrix = self._generate_precoding_matrix(precoding_weights)  # [batch_size, num_tx_ant, num_tx_ant]
        
        # 自适应调制编码选择
        modulation_logits = self.modulation_head(channel_features)  # [batch_size, 4]
        modulation_probs = F.softmax(modulation_logits, dim=-1)
        
        # 数据速率控制
        rate_factor = self.rate_control(channel_features)  # [batch_size, 1]
        
        # 比特处理网络
        bits = bits.unsqueeze(1) # [bs, 1, 4608]
        bits = self.conv_embedding_bit(bits)  # [bs, 96, 4608]
        bits = bits.transpose(1, 2) # [bs, 4608, 96]
        bits = self.transformer(bits) # [bs, 4608, 96]

        # 信道信息处理 - 保持原始维度，不需要transpose
        feedback_info_stacked = torch.stack([torch.real(feedback_info), torch.imag(feedback_info)], dim=-1) # [bs, 96, 2]
        # 使用自适应平均池化代替fc_embedding_channel
        feedback_info_embedded = torch.mean(feedback_info_stacked, dim=-1)  # [bs, 96]

        # 使用交叉注意力融合替代原有的简单拼接
        fused_features = self.cross_fusion(bits, feedback_info_embedded)  # [bs, 4608, 96]

        # 符号映射
        symbol_features = self.symbol_mapper(fused_features)  # [bs, 4608, 2]
        symbols_real = symbol_features[:, :, 0]  # [bs, 4608]
        symbols_imag = symbol_features[:, :, 1]  # [bs, 4608]
        symbols = torch.complex(symbols_real, symbols_imag)  # [bs, 4608]
        
        # 重塑为天线维度 [batch_size, num_tx_ant, num_data_symbols, num_data_subcarriers]
        x_out = symbols.view(batch_size, self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers)
        
        # 应用MIMO预编码 (需要调整维度顺序)
        # x_out: [batch_size, num_tx_ant, num_data_symbols, num_data_subcarriers]
        # precoding_matrix: [batch_size, num_tx_ant, num_tx_ant]
        # 使用矩阵乘法应用预编码
        # 将x_out的前两个维度合并，然后应用预编码，最后再分离
        x_out_reshaped = x_out.view(batch_size, self._num_tx_ant, -1)  # [bs, num_tx_ant, num_data_symbols*num_data_subcarriers]
        x_out_precoded = torch.bmm(precoding_matrix, x_out_reshaped)  # [bs, num_tx_ant, num_data_symbols*num_data_subcarriers]
        x_out = x_out_precoded.view(batch_size, self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers)  # [bs, num_tx_ant, num_data_symbols, num_data_subcarriers]
        
        # 应用自适应调制因子
        # 根据调制方案调整信号幅度
        modulation_factor = torch.sum(modulation_probs * torch.tensor([1.0, np.sqrt(2), 2.0, 3.0], device=modulation_probs.device), dim=-1, keepdim=True)
        x_out = x_out * modulation_factor.unsqueeze(-1).unsqueeze(-1)
        
        # 应用数据速率控制
        x_out = x_out * rate_factor.unsqueeze(-1).unsqueeze(-1)
        
        # 功率归一化 - 与train.py中保持一致
        energy = torch.mean(torch.sum(torch.abs(x_out) ** 2, dim=1, keepdim=True), dim=(1, 2, 3), keepdim=True)
        x_out = x_out / torch.sqrt(energy + 1e-8)

        # 生成控制位 - 改进的实现
        ctrl_input_real = torch.real(feedback_info)  # [batch_size, feedback_dim]
        ctrl_input_imag = torch.imag(feedback_info)  # [batch_size, feedback_dim]
        # 将原始bits和feedback_info在特征维度上连接
        ctrl_input_combined = torch.cat([original_bits, ctrl_input_real, ctrl_input_imag], dim=1)
        ctrl_hidden = F.relu(self._ctrl_head(ctrl_input_combined))
        ctrl_logits = self._ctrl_head2(ctrl_hidden)
        ctrl_bits = torch.sigmoid(ctrl_logits)
        # 将连续值转换为二进制值(0或1)
        ctrl_bits = (ctrl_bits > 0.5).float()
        
        # 确保x_out是complex64类型
        x_out = x_out.to(torch.complex64)
        
        return x_out, ctrl_bits


class Receiver(torch.nn.Module):
    def __init__(self,
                 num_data_subcarriers=144,
                 num_data_symbols=1,
                 num_rx_ant=4,
                 num_tx_ant=32,
                 num_bits_to_decode=144*1*32,
                 ctrl_bits=5,
                 **kwargs):
        super().__init__()
        self.hidden_channels = 32
        self.ctrl_bits = ctrl_bits
        self.num_rx_ant = num_rx_ant
        self.num_tx_ant = num_tx_ant
        self.num_data_subcarriers = num_data_subcarriers
        
        # 控制信息处理网络 - 根据控制比特选择不同的处理路径
        self.ctrl_processor = nn.Sequential(
            nn.Linear(ctrl_bits, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # 信道处理网络
        self.channel_processor = nn.Sequential(
            BasicConv(num_rx_ant*2, 16, kernel_size=3, stride=1),
            BasicConv(16, 32, kernel_size=3, stride=1),
            nn.AdaptiveAvgPool2d((1, num_data_subcarriers))
        )
        
        # 均衡器网络 - 用于模拟信道均衡
        self.equalizer = nn.Sequential(
            BasicConv(num_rx_ant*2, 32, kernel_size=1, stride=1),
            BasicConv(32, num_rx_ant*2, kernel_size=1, stride=1)
        )
        
        # 特征提取主干网络
        self.feature_extractor = nn.Sequential(
            BasicConv(num_rx_ant*4 + 32 + 64, self.hidden_channels, kernel_size=3, stride=1),
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels)
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Conv2d(self.hidden_channels, self.hidden_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden_channels // 4, self.hidden_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 输出层
        self.conv_out = BasicConv(self.hidden_channels, 1, kernel_size=1, stride=1)

    def _channel_equalization(self, y, h):
        """简单的信道均衡处理"""
        # y: [bs, 4, 144]
        # h: [bs, 4, 32, 144]
        
        # 将h reshape为[bs, 8, 32, 144]
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h_combined = torch.cat([h_real, h_imag], dim=1)  # [bs, 8, 32, 144]
        
        # 应用均衡器
        h_eq = self.equalizer(h_combined)  # [bs, 8, 32, 144]
        
        # 将y扩展到与h相同的维度
        y_real = torch.real(y)
        y_imag = torch.imag(y)
        y_combined = torch.cat([y_real, y_imag], dim=1)  # [bs, 8, 144]
        y_expanded = y_combined.unsqueeze(2).expand(-1, -1, h.shape[2], -1)  # [bs, 8, 32, 144]
        
        # 简单的均衡操作（点乘）
        y_eq = y_expanded * h_eq  # [bs, 8, 32, 144]
        
        return y_eq

    def forward(self, y, h, ctrl_bits, snr):
        # y: [bs, 4, 1, 144]
        # h: [bs, 4, 32, 1, 144]
        # ctrl_bits: [bs, 5]

        y = y.squeeze(2) # [bs, 4, 144]
        h = h.squeeze(3) # [bs, 4, 32, 144]
        
        # 1. 处理控制比特
        ctrl_features = self.ctrl_processor(ctrl_bits)  # [bs, 64]
        ctrl_features = ctrl_features.unsqueeze(2).unsqueeze(3).expand(-1, -1, 32, self.num_data_subcarriers)  # [bs, 64, 32, 144]
        
        # 2. 信道特征提取
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h_combined = torch.cat([h_real, h_imag], dim=1)  # [bs, 8, 32, 144]
        channel_features = self.channel_processor(h_combined)  # [bs, 32, 1, 144]
        channel_features = channel_features.expand(-1, -1, 32, -1)  # [bs, 32, 32, 144]
        
        # 3. 信道均衡处理
        y_eq = self._channel_equalization(y, h)  # [bs, 8, 32, 144]
        
        # 4. 组合所有特征
        y_real = torch.real(y)
        y_imag = torch.imag(y)
        y_combined = torch.cat([y_real, y_imag], dim=1)  # [bs, 8, 144]
        y_expanded = y_combined.unsqueeze(2).expand(-1, -1, h.shape[2], -1)  # [bs, 8, 32, 144]
        
        # 拼接所有特征: 原始接收信号 + 均衡后的信号 + 信道特征 + 控制特征
        x = torch.cat([y_expanded, y_eq, channel_features, ctrl_features], dim=1)  # [bs, 8+8+32+64, 32, 144] = [bs, 112, 32, 144]

        # 5. 特征提取
        x = self.feature_extractor(x)  # [bs, hidden_channels, 32, 144]
        
        # 6. 注意力机制
        attention_weights = self.attention(x)  # [bs, hidden_channels, 32, 144]
        x = x * attention_weights  # [bs, hidden_channels, 32, 144]

        # 7. 输出层
        x = self.conv_out(x)  # [bs, 1, 32, 144]

        llr = x.flatten(1)  # [bs, 32*144] = [bs, 4608]

        return llr
