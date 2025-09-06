import torch
import torch.nn as nn
import torch.nn.functional as F

def to_2tuple(x):
    if isinstance(x, tuple):
        return x
    else :
        return (x, x)
        
def apply_rot_embed_cat(x: torch.Tensor, emb):
    sin_emb, cos_emb = emb.tensor_split(2, -1)
    if sin_emb.ndim == 3:
        return x * cos_emb.unsqueeze(1).expand_as(x) + rot(x) * sin_emb.unsqueeze(1).expand_as(x)
    return x * cos_emb + rot(x) * sin_emb

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

class LayerNorm(nn.LayerNorm):
    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x

class SwiGLU(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.SiLU,
            norm_layer=None,
            bias=True,
            drop=0.,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1_g = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def init_weights(self):
        # override init of fc1 w/ gate portion set to weight near zero, bias=1
        nn.init.ones_(self.fc1_g.bias)
        nn.init.normal_(self.fc1_g.weight, std=1e-6)

    def forward(self, x):
        x_gate = self.fc1_g(x)
        x = self.fc1_x(x)
        x = self.act(x_gate) * x
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x
class PatchEmbed3D(nn.Module):

    def __init__(self, input_dim, embed_dim=96, norm_layer=None):
        super().__init__()
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim*input_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(3).transpose(1, 3)  # B h*w d C
        x = x.flatten(2) # B h*w d*C
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed3D(nn.Module):
    def __init__(self ,embed_dim):
        super().__init__()
        self.embed_dim=embed_dim

    def forward(self, x, x_size):
        B, DHW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1],x_size[2])  # B Ph*Pw C
        return x


class FReLU(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        self.depthwise_conv_bn = nn.Sequential(
            nn.Conv3d(in_channel, in_channel, 3, padding=1, groups=in_channel, bias=False),
            nn.BatchNorm3d(in_channel))

    def forward(self, x):
        funnel_x = self.depthwise_conv_bn(x)
        return torch.max(x, funnel_x)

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

class GDN3d(nn.Module):
    def __init__(self, 
                num_features,
                inverse=False,
                gamma_init=.1,
                beta_bound=1e-6,
                gamma_bound=0.0,
                reparam_offset=2**-18,
            ):
        super(GDN3d, self).__init__()
        self._inverse = inverse
        self.num_features = num_features
        self.reparam_offset = reparam_offset
        self.pedestal = self.reparam_offset**2

        beta_init = torch.sqrt( torch.ones(num_features, dtype=torch.float) + self.pedestal )
        gama_init = torch.sqrt( torch.full( (num_features, num_features), fill_value=gamma_init, dtype=torch.float ) * torch.eye(num_features, dtype=torch.float) + self.pedestal )

        self.beta = nn.Parameter( beta_init )
        self.gamma = nn.Parameter( gama_init )

        self.beta_bound = (beta_bound + self.pedestal) ** 0.5
        self.gamma_bound = (gamma_bound + self.pedestal) ** 0.5

    def _reparam(self, var, bound):
        var = LowerBound.apply( var, bound )
        return (var**2) - self.pedestal

    def forward(self, x):
        gamma = self._reparam( self.gamma, self.gamma_bound ).view(self.num_features, self.num_features, 1,1,1) # expand to (C, C, 1, 1)
        beta = self._reparam( self.beta, self.beta_bound )
        norm_pool = F.conv3d( x**2, gamma, bias=beta, stride=1, padding=0)
        norm_pool = torch.sqrt(norm_pool)

        if self._inverse:
            norm_pool = x * norm_pool 
        else:
            norm_pool = x / norm_pool  
        return norm_pool
    
class BasicConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(BasicConv3d, self).__init__()

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding='same', bias=False)
        self.gdn = GDN3d(out_channels)  
        self.activation = nn.SiLU()

    def forward(self, x):
        out = self.conv(x)
        out = self.gdn(out)
        out = self.activation(out)
        return out 


class EvaAttention(nn.Module):
    fused_attn: torch.jit.Final[bool]
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = True,
            qkv_fused: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            attn_head_dim = None,
            norm_layer = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads
        self.scale = head_dim ** -0.5

        if qkv_fused:
            self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
            self.q_proj = self.k_proj = self.v_proj = None
            if qkv_bias:
                self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
                self.register_buffer('k_bias', torch.zeros(all_head_dim), persistent=False)
                self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
            else:
                self.q_bias = self.k_bias = self.v_bias = None
        else:
            self.q_proj = nn.Linear(dim, all_head_dim, bias=qkv_bias)
            self.k_proj = nn.Linear(dim, all_head_dim, bias=False)
            self.v_proj = nn.Linear(dim, all_head_dim, bias=qkv_bias)
            self.qkv = None
            self.q_bias = self.k_bias = self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.norm = norm_layer(all_head_dim) if norm_layer is not None else nn.Identity()
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
            self,
            x,
            rope = None,
            attn_mask = None,
    ):
        B, N, C = x.shape

        if self.qkv is not None:
            qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias)) if self.q_bias is not None else None
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
            qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)  # B, num_heads, N, head_dim
        else:
            q = self.q_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)  # B, num_heads, N, C
            k = self.k_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
            v = self.v_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)

        if rope is not None:
            q = torch.cat([q[:, :, :1, :], apply_rot_embed_cat(q[:, :, 1:, :], rope)], 2).type_as(v)
            k = torch.cat([k[:, :, :1, :], apply_rot_embed_cat(k[:, :, 1:, :], rope)], 2).type_as(v)

        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class EvaBlock(nn.Module):

    def __init__(
            self,
            dim: int,
            num_heads: int,
            qkv_bias: bool = True,
            qkv_fused: bool = True,
            mlp_ratio: float = 4.,
            scale_attn_inner: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            drop_path: float = 0.,
            init_values = None,
            norm_layer = LayerNorm,
            attn_head_dim = None,
    ):

        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = EvaAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qkv_fused=qkv_fused,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            attn_head_dim=attn_head_dim,
            norm_layer=norm_layer if scale_attn_inner else None,
        )
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim)) if init_values is not None else None
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        hidden_features = int(dim * mlp_ratio)
        self.mlp = SwiGLU(
            in_features=dim,
            hidden_features=hidden_features,
            norm_layer= None,
            drop=proj_drop,
        )
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim)) if init_values is not None else None
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, rope = None, attn_mask = None):
        if self.gamma_1 is None:
            x = x + self.drop_path1(self.attn(self.norm1(x), rope=rope, attn_mask=attn_mask))
            x = x + self.drop_path2(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path1(self.gamma_1 * self.attn(self.norm1(x), rope=rope, attn_mask=attn_mask))
            x = x + self.drop_path2(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class EVA(nn.Module):
    def __init__(self, hidden_channels, streams, num_heads, depth):
        super(EVA, self).__init__()
        self.depth = depth
        self.block = EvaBlock(dim=hidden_channels*streams,
                                              num_heads=num_heads, 
                                              mlp_ratio=4, 
                                              qkv_bias=True, 
                                              qkv_fused=True,
                                              scale_attn_inner=True,
                                              proj_drop=0.,
                                              attn_drop=0.,
                                              drop_path=0.,
                                              norm_layer=LayerNorm,
                                              init_values=None)
    def forward(self, x, rope = None, attn_mask = None):
        for _ in range (self.depth):
            x = self.block(x, rope, attn_mask)
        return x


class LayerNorm(nn.LayerNorm):
    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x

class PatchEmbed3D(nn.Module):

    def __init__(self, input_dim, embed_dim=96, norm_layer=None):
        super().__init__()
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim*input_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(3).transpose(1, 3)  # B h*w d C
        x = x.flatten(2) # B h*w d*C
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed3D(nn.Module):
    def __init__(self ,embed_dim):
        super().__init__()
        self.embed_dim=embed_dim

    def forward(self, x, x_size):
        B, DHW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1],x_size[2])  # B Ph*Pw C
        return x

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

class GDN3d(nn.Module):
    def __init__(self, 
                num_features,
                inverse=False,
                gamma_init=.1,
                beta_bound=1e-6,
                gamma_bound=0.0,
                reparam_offset=2**-18,
            ):
        super(GDN3d, self).__init__()
        self._inverse = inverse
        self.num_features = num_features
        self.reparam_offset = reparam_offset
        self.pedestal = self.reparam_offset**2

        beta_init = torch.sqrt( torch.ones(num_features, dtype=torch.float) + self.pedestal )
        gama_init = torch.sqrt( torch.full( (num_features, num_features), fill_value=gamma_init, dtype=torch.float ) * torch.eye(num_features, dtype=torch.float) + self.pedestal )

        self.beta = nn.Parameter( beta_init )
        self.gamma = nn.Parameter( gama_init )

        self.beta_bound = (beta_bound + self.pedestal) ** 0.5
        self.gamma_bound = (gamma_bound + self.pedestal) ** 0.5

    def _reparam(self, var, bound):
        var = LowerBound.apply( var, bound )
        return (var**2) - self.pedestal

    def forward(self, x):
        gamma = self._reparam( self.gamma, self.gamma_bound ).view(self.num_features, self.num_features, 1,1,1) # expand to (C, C, 1, 1)
        beta = self._reparam( self.beta, self.beta_bound )
        norm_pool = F.conv3d( x**2, gamma, bias=beta, stride=1, padding=0)
        norm_pool = torch.sqrt(norm_pool)

        if self._inverse:
            norm_pool = x * norm_pool 
        else:
            norm_pool = x / norm_pool  
        return norm_pool

class BasicConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(BasicConv3d, self).__init__()

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding='same', bias=False)
        self.gdn = GDN3d(out_channels)  
        self.activation = nn.SiLU()

    def forward(self, x):
        out = self.conv(x)
        out = self.gdn(out)
        out = self.activation(out)
        return out 

class CRBlock3d(nn.Module):  
    def __init__(self, in_channels):  
        super(CRBlock3d, self).__init__()  
        
        self.conv_block1 = nn.Sequential(
            BasicConv3d(in_channels, in_channels, kernel_size = [3, 1, 9], stride= [1, 1, 1]),
            BasicConv3d(in_channels, in_channels, kernel_size = [3, 3, 1], stride= [1, 1, 1]),
        )

        self.conv_block2 = nn.Sequential(
            BasicConv3d(in_channels, in_channels, kernel_size = [3, 1, 5], stride= [1, 1, 1]),
            BasicConv3d(in_channels, in_channels, kernel_size = [3, 3, 1], stride= [1, 1, 1]),
        )
        self.conv1x1 = BasicConv3d(in_channels * 2, in_channels, kernel_size = [1, 1, 1], stride= [1, 1, 1])

    def forward(self, x):  
        out1 = self.conv_block1(x)  
        out2 = self.conv_block2(x)  
        out = torch.cat((out1, out2), dim=1)  
        out = self.conv1x1(out)  
        out = out + x
        return out

class Encoder(torch.nn.Module):
    def __init__(self,
                 num_re=96,
                 num_tx_ant=32,
                 num_rx_ant=4,
                 num_data_subcarriers=144,
                 **kwargs):
        super(Encoder, self).__init__(**kwargs)
        # forward
        self.complex_part = 2
        self.hidden_channels = 8
        self.conv_in = BasicConv3d(4, self.hidden_channels, kernel_size = 1, stride= 1)
        self.conv_before_body = CRBlock3d(self.hidden_channels)
        #forward_features
        self.patch_embed = PatchEmbed3D(input_dim=self.complex_part,embed_dim=self.hidden_channels,norm_layer=LayerNorm)
        self.blocks = EVA(self.hidden_channels, self.complex_part, num_heads = 2, depth = 4)
        self.norm = LayerNorm(self.hidden_channels*self.complex_part)
        self.patch_unembed = PatchUnEmbed3D(embed_dim=self.hidden_channels)
        self.linear = nn.Linear(self.hidden_channels*num_tx_ant*num_data_subcarriers, num_re)


    def forward(self, h, snr):
        # 根据h和snr切换方案
        # 方案1
        # [bs, 4, 32, 1, 144]
        h_real = torch.real(h)
        h_imag = torch.imag(h)
        h = torch.cat([h_real, h_imag], dim=-2)
        # [bs, 4, 32, 2, 144]
        h = h.permute(0,1,3,2,4)
        # [bs, 4, 2, 32, 144]
        h = self.conv_in(h)
        # [bs, hidden_channels, 2, 32, 144]
        # h = self.conv_before_body(h)
        # h_size = (h.shape[2], h.shape[3],h.shape[4])
        # h = self.patch_embed(h)
        # h = self.blocks(h)
        # h = self.norm(h)
        # h = self.patch_unembed(h, h_size)
        # [bs, hidden_channels, 2, 32, 144]
        h = h.permute(0,2,1,3,4)
        # [bs, 2, hidden_channels, 32, 144]
        h = h.flatten(2)
        # [bs, 2, hidden_channels*32*144]
        h = self.linear(h)
        # [bs, 2, 96]
        # 将线性层输出的实部和虚部重新组合为复数
        h_real = h[:, 0, :]  # 实部
        h_imag = h[:, 1, :]  # 虚部
        h = torch.complex(h_real, h_imag)  # 组合为复数
        # 方案2

        # 方案3
        return h

class Transmitter(torch.nn.Module):
    def __init__(self, num_tx_ant=32, num_data_subcarriers=144, num_data_symbols=1, feedback_dim=96, ctrl_bits=5, **kwargs):
        super(Transmitter, self).__init__(**kwargs)
        self._num_tx_ant = num_tx_ant
        self._num_data_subcarriers = num_data_subcarriers
        self._num_data_symbols = num_data_symbols
        num_bits=num_tx_ant*num_data_subcarriers*num_data_symbols
        
        # 输入维度 = 比特数 + 反馈维度
        input_dim = num_bits + feedback_dim * 2
        output_dim = num_tx_ant * num_data_subcarriers * num_data_symbols * 2  # *2 表示实部和虚部
        
        # 控制位生成网络
        self._ctrl_head = nn.Sequential(
            nn.Linear(input_dim, ctrl_bits),
        )
        # 主网络处理输入

        self._net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, output_dim)
        )


    def forward(self, bits, feedback_info, snr):
        # 根据feedback_info和snr切换方案
        # bits 和 feedback_info 的维度都为[bs, 144*32*1]
        # 方案1
        feedback_info_real = torch.real(feedback_info)
        feedback_info_imag = torch.imag(feedback_info)
        
        combined_input = torch.cat([feedback_info_real, feedback_info_imag, bits], dim=-1)
        # 生成发射信号
        x_out = self._net(combined_input)
        x_out = x_out.reshape(bits.shape[0], self._num_tx_ant, self._num_data_symbols, self._num_data_subcarriers, 2)
        x = torch.complex(x_out[..., 0], x_out[..., 1])

        # 生成控制位
        ctrl_logits = self._ctrl_head(combined_input)
        ctrl_bits = torch.sigmoid(ctrl_logits)
        # 方案2

        # 方案3
        return x, ctrl_bits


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

        self.conv_in = BasicConv3d(4, self.hidden_channels, kernel_size=3, stride=1)
        
        # 加几层卷积来提取特征
        self.body = nn.Sequential(
            BasicConv3d(self.hidden_channels, self.hidden_channels, kernel_size=3, stride=1),
            BasicConv3d(self.hidden_channels, self.hidden_channels, kernel_size=3, stride=1)
        )
        
        # 最终的线性层
        # 经过卷积后，维度不变，所以是 [bs, hidden_channels, num_rx_ant, num_tx_ant, num_data_subcarriers]
        feature_size = self.hidden_channels * num_rx_ant * num_tx_ant * num_data_subcarriers
        self._decoder = nn.Sequential(
            nn.Linear(feature_size, 1024), # 加一个中间层
            nn.GELU(),
            nn.Linear(1024, num_bits_to_decode),
        )

    def forward(self, y, h, ctrl_bits, snr):
        # y: [bs, 4, 1, 144]
        # h: [bs, 4, 32, 1, 144]
        
        # 让我们重新整理一下数据流，让它更清晰
        y = y.squeeze(2) # [bs, 4, 144]
        h = h.squeeze(3) # [bs, 4, 32, 144]
        
        y_expanded = y.unsqueeze(2).expand(-1, -1, h.shape[2], -1) # [bs, 4, 32, 144]
        
        # 把 rx_ant 看作是空间维度之一
        # [bs, 2 (real/imag), num_rx_ant, num_tx_ant, num_data_subcarriers]
        # y: [bs, 4, 32, 144] -> [bs, 1, 4, 32, 144] (real) + [bs, 1, 4, 32, 144] (imag)
        # h: [bs, 4, 32, 144] -> [bs, 1, 4, 32, 144] (real) + [bs, 1, 4, 32, 144] (imag)
        
        # 正确的拼接
        x = torch.stack([
            torch.real(y_expanded), 
            torch.imag(y_expanded), 
            torch.real(h), 
            torch.imag(h)
        ], dim=1) # -> [bs, 4, num_rx_ant, num_tx_ant, num_data_subcarriers]
        
        # 2. 卷积特征提取
        x = self.conv_in(x)
        x = self.body(x)
        
        # 3. 展平并解码
        x = x.flatten(1) # 从通道维度开始展平
        llr = self._decoder(x)
        
        return llr