import torch
import torch.nn as nn
import torch.nn.functional as F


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
        self.conv_in = BasicConv(8, self.hidden_channels, kernel_size = 1, stride= 1)  # 输入通道数应为8（实部和虚部分别占4个通道，连接后为8）
        self.conv_body = nn.Sequential(
            CRBlock(self.hidden_channels),
            CRBlock(self.hidden_channels)
        )
        self.conv_out = nn.Conv2d(self.hidden_channels, num_rx_ant, kernel_size=3, padding=1)
        # 修正线性层的输入维度
        # 卷积输出的形状为[bs, 4, 32, 144]，展平后为[bs, 4*32*144] = [bs, 18432]
        self.linear = nn.Linear(num_rx_ant*num_tx_ant*num_data_subcarriers, num_re)
        
        # SVD特征提取层
        self.svd_linear = nn.Linear(324, num_re)  # 修正输入维度为324


    def forward(self, h, snr):
        # 根据h和snr切换方案
        # 方案1
        # [bs, 4, 32, 1, 144]
        h_matrix = h.squeeze()  # [bs, 4, 32, 144]
        
        # SVD分解提取特征
        # h_matrix shape: [bs, 4, 32, 144]
        batch_size = h_matrix.shape[0]
        svd_features = []
        
        # 选择部分子载波进行SVD以减少计算量
        # 例如，每10个子载波取一个样本
        step = max(1, h_matrix.shape[3] // 10)
        selected_indices = list(range(0, h_matrix.shape[3], step))[:10]  # 最多选择10个子载波
        
        for i in selected_indices:  # 对选定的子载波进行SVD
            # 取一个子载波的信道矩阵
            h_sub = h_matrix[:, :, :, i]  # [bs, 4, 32]
            
            # SVD分解
            try:
                # 对每个批次分别进行SVD
                U_batch, S_batch, Vh_batch = [], [], []
                for j in range(batch_size):
                    U, S, Vh = torch.linalg.svd(h_sub[j])  # U: [4, 4], S: [4], Vh: [4, 32]
                    U_batch.append(U)
                    S_batch.append(S)
                    Vh_batch.append(Vh)
                
                U_batch = torch.stack(U_batch, dim=0)  # [bs, 4, 4]
                S_batch = torch.stack(S_batch, dim=0)  # [bs, 4]
                Vh_batch = torch.stack(Vh_batch, dim=0) # [bs, 4, 32]
                
                # 提取主奇异向量和奇异值作为特征
                # 取前4个主奇异向量和奇异值
                U_main = U_batch[:, :, :4]    # [bs, 4, 4]
                Vh_main = Vh_batch[:, :4, :]  # [bs, 4, 32]
                
                # 展平特征
                U_flat = U_main.flatten(1)    # [bs, 16]
                S_flat = S_batch              # [bs, 4]
                Vh_flat = Vh_main.flatten(1)  # [bs, 128]
                
                # 合并实部和虚部
                U_real = torch.real(U_flat)
                U_imag = torch.imag(U_flat)
                S_real = torch.real(S_flat)
                S_imag = torch.imag(S_flat)
                Vh_real = torch.real(Vh_flat)
                Vh_imag = torch.imag(Vh_flat)
                
                # 组合所有特征
                svd_feature = torch.cat([U_real, U_imag, S_real, S_imag, Vh_real, Vh_imag], dim=1)  # [bs, 324]
                svd_features.append(svd_feature)
            except Exception as e:
                # 如果SVD失败，使用零特征
                svd_features.append(torch.zeros(batch_size, 324, device=h_matrix.device))
        
        # 平均所有子载波的特征
        if len(svd_features) > 0:
            svd_features = torch.stack(svd_features, dim=0).mean(dim=0)  # [bs, 324]
        else:
            svd_features = torch.zeros(batch_size, 324, device=h_matrix.device)
        
        # 通过线性层映射到目标维度
        svd_out = self.svd_linear(svd_features)  # [bs, 96]
        
        # 原有特征提取路径
        h_real = torch.real(h_matrix)
        h_imag = torch.imag(h_matrix)
        # 在连接实部和虚部之前，需要确保维度正确
        # h_real和h_imag的形状为[bs, 4, 32, 144]
        h_combined = torch.cat([h_real, h_imag], dim=1)  # 在通道维度连接，得到[bs, 8, 32, 144]
        # [bs, 8, 32, 144]
        h = self.conv_in(h_combined)
        # [bs, hidden_channels, 32, 144]
        h = self.conv_body(h)
        # [bs, hidden_channels, 32, 144]
        h = self.conv_out(h)
        # [bs, 4, 32, 144]
        h = h.flatten(1)
        # [bs, 4*32*144] = [bs, 18432]
        h = self.linear(h)
        # [bs, 96]
        
        # 融合SVD特征和原有特征
        h = h + svd_out
        
        return h

class Transmitter(torch.nn.Module):
    def __init__(self, num_tx_ant=32, num_data_subcarriers=144, num_data_symbols=1):
        super(Transmitter, self).__init__()
        self._num_tx_ant = num_tx_ant
        self._num_data_subcarriers = num_data_subcarriers
        self._num_data_symbols = num_data_symbols
        feedback_dim=96
        ctrl_bits=5
        num_bits=num_tx_ant*num_data_subcarriers*num_data_symbols
        # 控制位生成网络
        self._ctrl_head = nn.Linear(2*(num_bits+feedback_dim), ctrl_bits)
        # 主网络处理输入
        self.conv_embedding_bit = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.PReLU(num_parameters=32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=64),
            nn.Conv1d(64, feedback_dim, kernel_size=3, padding=1),
            nn.PReLU(num_parameters=feedback_dim),
        )

        self.fc_embedding_channel = nn.Linear(2, 4608)  # 将信道信息映射到与比特序列相同的长度

        self.transformer = BitTransformer(s_qlen = 4608, d_model=feedback_dim, num_heads=8, num_layers=2, dropout=0.1)
        self.pool = AttentionPooling(d_model=feedback_dim)

        self.fc_gate = nn.Linear(feedback_dim*2,  feedback_dim)


    def forward(self, bits, feedback_info, snr):
        # bits的维度都为[bs, 144*32*1]
        # feedback_info的维度为[bs, 96]
        ctrl_input = torch.cat([bits, feedback_info], dim=-1)
        bits = bits.unsqueeze(1) # [bs, 1, 4608]
        bits = self.conv_embedding_bit(bits)  # [bs, 96, 4608]
        bits = bits.transpose(1, 2) # [bs, 4608, 96]
        bits = self.transformer(bits) # [bs, 4608, 96]

        # 信道
        feedback_info = torch.stack([torch.real(feedback_info), torch.imag(feedback_info)], dim=-1) # [bs, 96, 2]
        feedback_info = self.fc_embedding_channel(feedback_info)  # [bs, 96, 4608]
        feedback_info = feedback_info.transpose(1, 2)  # [bs, 4608, 96]

        # 比特-信道的特征融合
        combined = torch.cat([bits, feedback_info], dim=-1)  # [bs, 4608, 192]
        gate = torch.sigmoid(self.fc_gate(combined))  # [bs, 4608, 96]
        fused_features = gate * bits + (1 - gate) * feedback_info  # [bs, 4608, 96]

        x_out = self.pool(fused_features)
        # [bs, 144*32*1]
        x_out = x_out.view(bits.shape[0], self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers)

        # 生成控制位
        ctrl_input_real = torch.real(ctrl_input)
        ctrl_input_imag = torch.imag(ctrl_input)
        ctrl_input = torch.cat([ctrl_input_real, ctrl_input_imag], dim=-1)
        ctrl_logits = self._ctrl_head(ctrl_input)
        ctrl_bits = torch.sigmoid(ctrl_logits)
        # 将连续值转换为二进制值(0或1)
        ctrl_bits = (ctrl_bits > 0.5).float()
        return x_out, ctrl_bits


class Receiver(torch.nn.Module):
    def __init__(self,
                 num_data_subcarriers=144,
                 num_data_symbols=1,
                 num_rx_ant=4,
                 num_tx_ant=32,
                 num_bits_to_decode=144*1*32,
                 **kwargs):
        super().__init__()
        self.hidden_channels = 16

        self.conv_in = BasicConv(num_rx_ant*4, self.hidden_channels, kernel_size=3, stride=1)

        # 加几层卷积来提取特征
        self.body = nn.Sequential(
            BasicConv(self.hidden_channels, self.hidden_channels, kernel_size=3, stride=1),
            BasicConv(self.hidden_channels, self.hidden_channels, kernel_size=3, stride=1)
        )
        self.conv_out = BasicConv(self.hidden_channels, 1, kernel_size=1, stride=1)

    def forward(self, y, h, ctrl_bits, snr):
        # y: [bs, 4, 1, 144]
        # h: [bs, 4, 32, 1, 144]

        y = y.squeeze(2) # [bs, 4, 144]
        h = h.squeeze(3) # [bs, 4, 32, 144]
        y_real = torch.real(y)
        y_imag = torch.imag(y)
        y = torch.cat([y_real, y_imag], dim=1)
        # y [bs, 8, 144]
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h = torch.cat([h_real, h_imag], dim=1)
        # h [bs, 8, 32, 144]
        y_expanded = y.unsqueeze(2).expand(-1, -1, h.shape[2], -1) # [bs, 8, 32, 144]

        # 正确的拼接
        x = torch.cat([y_expanded,h], dim=1)
        # -> [bs, 16, 32, 144]

        # 2. 卷积特征提取
        x = self.conv_in(x)
        # -> [bs, hidden_channels, 32, 144]
        x = self.body(x)
        # -> [bs, hidden_channels, 32, 144]
        x = self.conv_out(x)
        # -> [bs, 1, 32, 144]

        llr = x.flatten(1)

        return llr
