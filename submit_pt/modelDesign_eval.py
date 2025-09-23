import torch
from einops import rearrange
from torch.nn import functional as F
import torch.nn as nn
from torch.autograd import Function

class LowerBound(Function):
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
    
class GDN1d(nn.Module):
    def __init__(self, 
                num_features,
                inverse=False,
                gamma_init=.1,
                beta_bound=1e-6,
                gamma_bound=0.0,
                reparam_offset=2**-18,
            ):
        super(GDN1d, self).__init__()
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
        gamma = self._reparam( self.gamma, self.gamma_bound ).view(self.num_features, self.num_features, 1) # expand to (C, C, 1, 1)
        beta = self._reparam( self.beta, self.beta_bound )
        norm_pool = F.conv1d( x**2, gamma, bias=beta, stride=1, padding=0)
        norm_pool = torch.sqrt(norm_pool)

        if self._inverse:
            norm_pool = x * norm_pool 
        else:
            norm_pool = x / norm_pool  
        return norm_pool
    
class BasicConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(BasicConv1d, self).__init__()

        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding='same', bias=False)
        self.gdn = GDN1d(out_channels)  # 归一化
        self.activation = nn.PReLU(num_parameters = out_channels)

    def forward(self, x):
        out = self.conv(x)
        out = self.gdn(out)
        out = self.activation(out)
        
        return out 

class CRBlock1d(nn.Module):  
    def __init__(self, in_channels, out_channels):  
        super(CRBlock1d, self).__init__()  
        
        self.conv_block1 = BasicConv1d(in_channels, out_channels, kernel_size = 9)
        self.conv_block2 = BasicConv1d(in_channels, out_channels, kernel_size = 5)
        self.conv_block3 = BasicConv1d(in_channels, out_channels, kernel_size=3)
        

    def forward(self, x):  
          
        out1 = self.conv_block1(x) 
        out2 = self.conv_block2(x)         
        out3 = self.conv_block3(x)
        
        out = out1 + out2 + out3
        
        return out
    
class BitTransformer(nn.Module):
    def __init__(self, s_qlen = 4608, d_model=96, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model*2,
            dropout=dropout,
            activation='gelu',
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


     
'''​
1. ​把信道数据(h_train)直接扔给神经网络​​，
2. 让神经网络encoder自己​​从数据中学习​​信道的统计规律和特征。
3. 让神经网络自己​​发明出​​最适合当前信道的编码、调制、解调方式。
简单的说，Encoder 学习压缩信道信息，Transmitter 和 Receiver 根据信道信息动态调整策略
'''

# （H, SNR）完美可知

class Encoder(torch.nn.Module):
    def __init__(self,
                 num_re=96, # 编码后的特征维度
                 num_tx_ant=32, # 发射天线数量
                 num_rx_ant=4,  # 接收天线数量
                 num_data_subcarriers=144,  # 子载波数量
                 **kwargs):
        super(Encoder, self).__init__(**kwargs)

        self._num_re = num_re
        self._num_tx_ant = num_tx_ant
        self._num_rx_ant = num_rx_ant
        self._num_data_subcarriers = num_data_subcarriers

        self.d_model = 144
        
        self.pos = nn.Parameter(torch.randn(1, 256, self.d_model))
       
        depth = 2
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=self.d_model*2,
            dropout=0,
            activation='gelu',
            batch_first=True  
            )
            for _ in range(depth)])
        
        self.attention_pool = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        self.fc_out = nn.Linear(144, num_re)
        
        
    def forward(self, h, snr):
        '''
        input
            h: [bs, 4, 32, 1, 144]
            snr: [bs, 1]
        return: 
            x: [bs, 96]
        '''
        
        
        h = torch.cat([torch.real(h), torch.imag(h)], dim=1) # [bs, 8, 32, 1, 144]
        h = rearrange(h, 'bs a b c d -> bs (a b c) d')  # [bs, 256, 144] 
          
        h = h + self.pos    # [bs, 256, 144]
        
        for blk in self.blocks:
            res = h
            h = blk(h)  
            h = h + res

        # 全局注意力池化
        attn_weights = self.attention_pool(h)   # [bs, 256, 144]
        h = torch.mean(attn_weights * h, dim=1)  # [bs, 144]
        
        out = self.fc_out(h) # [bs, 96]
    

        return out


class Transmitter(nn.Module):
    def __init__(self, num_tx_ant=32, num_data_subcarriers=144, num_data_symbols=1):
        super().__init__()
        self.num_tx_ant = num_tx_ant
        self.num_data_subcarriers = num_data_subcarriers
        self.num_data_symbols = num_data_symbols
        
        self.d_model = 96
        
        self.conv_embedding_bit = nn.Sequential(
            CRBlock1d(1, 32),
            CRBlock1d(32, 64),
            CRBlock1d(64, self.d_model)
        )
        
        self.fc_embedding_channel = nn.Linear(2, 4608)  # 将信道信息映射到与比特序列相同的长度
        
        depth = 2
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=self.d_model*2,
            dropout=0,
            activation='gelu',
            batch_first=True  
            )
            for _ in range(depth)])
        
        self.pool =  nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.SiLU(),
            nn.Linear(self.d_model // 2, 1)
        )
        
        self.fc_gate = nn.Linear(self.d_model*2,  self.d_model)
        
    def forward(self, bits, channel_info, snr_dl):
        '''
        INPUT:
            bits: [bs, 4608]
            channel_info: [bs, 96]
        RETURN: 
            X:[bs, 32, 144, 1]
        '''

        # 比特 [bs, 4608] -> [bs, 4609, 96]
        bits = bits.unsqueeze(1) # [bs, 1, 4608]
        bits = self.conv_embedding_bit(bits)  # [bs, 96, 4608]
        bits = bits.transpose(1, 2) # [bs, 4608, 96]
        
        for blk in self.blocks:
            res = bits
            bits = blk(bits)  
            bits = bits + res
        
        # 信道
        channel_info = torch.stack([torch.real(channel_info), torch.imag(channel_info)], dim=-1) # [bs, 96, 2]
        channel_info = self.fc_embedding_channel(channel_info)  # [bs, 96, 4608]
        channel_info = channel_info.transpose(1, 2)  # [bs, 4608, 96]
        
        # 比特-信道的特征融合
        combined = torch.cat([bits, channel_info], dim=-1)  # [bs, 4608, 192]
        gate = self.fc_gate(combined)  # [bs, 4608, 96]
        fused_features = gate * bits + bits# [bs, 4608, 96]
        
        fused_features = self.pool(fused_features)  # [bs, 4608]
        
        fused_features = fused_features.view(-1, self.num_tx_ant, self.num_data_symbols, self.num_data_subcarriers)   # [bs, 32, 1, 144]
        
        # 生成控制比特（占位符，实际需根据feedback_info和snr_dl动态生成）
        ctrl_bits = torch.ones((fused_features.shape[0], 5), device=fused_features.device)
        
        return fused_features, ctrl_bits


class Receiver(nn.Module):
    def __init__(self, num_layers=4, num_bits_per_layer=2):
        super().__init__()
        self.num_layers = num_layers
        self.num_bits_per_layer = num_bits_per_layer
        
        
        self.conv_embedding_y = nn.Sequential(
            CRBlock1d(8, 64),
            CRBlock1d(64, 128),
            CRBlock1d(128, 256),
        )
        
        self.conv_embedding_h = nn.Sequential(
            CRBlock1d(256, 256),
            CRBlock1d(256, 256),

        )
        
        self.fc_gate = nn.Linear(288, 144)
        
        self.d_model = 144
        self.pos_bit = nn.Parameter(torch.randn(1, 256, self.d_model))
        
        depth = 3
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=self.d_model*2,
            dropout=0,
            activation='gelu',
            batch_first=True  
            )
            for _ in range(depth)])
        
        self.conv_out = nn.Conv1d(256, 32, kernel_size=5, padding=2)

        
    def forward(self, y, h, ctrl_bits, snr_dl):
        '''
        y: [bs, 4, 1, 144]
        h: [bs, 4, 32, 1, 144]
        llr: [bs, 1152]
        '''
        
        
        # 信号
        y = torch.cat([torch.real(y), torch.imag(y)], dim=1)  # [bs, 8, 1, 144]
        y = rearrange(y, 'bs a b c -> bs (a b) c') # [bs, 8, 144]
        y = self.conv_embedding_y(y)  # [bs, 256, 144] 
        
        # 信道 
        h = torch.cat([torch.real(h), torch.imag(h)], dim=1)    # [bs, 8, 32, 1, 144]
        h = rearrange(h, 'bs a b c d -> bs (a b c) d') # [bs, 256, 144]
        h = self.conv_embedding_h(h)  # [bs, 256, 144] # 0.69 -> 0.7

        # 信号-信道的特征融合
        combined = torch.cat([y, h], dim=-1) # [bs, 256, 288]
        gate = self.fc_gate(combined)  # [bs, 256, 144]
        fuse_info = gate * y + y # [bs, 256, 144]
         
        
        # Transformer
        fuse_info = fuse_info + self.pos_bit    # [bs, 256, 144]
        for blk in self.blocks:
            res = fuse_info
            fuse_info = blk(fuse_info)  # [bs, 4608, 96]
            fuse_info = fuse_info + res
       
        
        out = self.conv_out(fuse_info) # [bs, 32, 144]
        llr = out.view(out.shape[0], -1)    # [bs, 4608]
        
        # 根据SNR调整输出范围（高SNR时更自信）
        # llr = llr * (1 + snr_dl.unsqueeze(1) / 20.0)
        
        return llr
