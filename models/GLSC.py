"""GLSC: the complete counting network and its ablation variants.

Paper components: PDE/DEU, GGFR, GSI, ST-ASA, LWSA, GCI and GFC.
Input is a single clip shaped (T, C, H, W); output is (density, 0, 0).
GSI component ablations and a no-cross-frame-interaction control.
"""

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from timm.layers import DropPath, trunc_normal_
from collections import OrderedDict


# NORMALIZATION

class LayerNorm2D(nn.Module):

    def __init__(self, normalized_shape, eps=1e-06, data_format='channels_last'):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ['channels_last', 'channels_first']:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == 'channels_first':
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


# LAYERS

class HardSigmoid(nn.Module):

    def __init__(self, inplace=True):
        super(HardSigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class ConvLayerNorm(nn.Sequential):

    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.inp_channel = a
        self.out_channel = b
        self.ks = ks
        self.pad = pad
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.add_module('c', nn.Conv2d(a, b, ks, stride, pad, dilation, groups, bias=False))
        if norm_cfg is not None and norm_cfg['type'] == 'LN':
            ln = nn.LayerNorm(b, elementwise_affine=norm_cfg['requires_grad'])
            self.add_module('bn', ln)
        else:
            raise ValueError('Only LayerNorm is supported by this model.')

    def forward(self, x):
        x = self.c(x)
        if isinstance(self.bn, nn.LayerNorm):
            B, C, H, W = x.shape
            x = x.permute(0, 2, 3, 1)
            x = self.bn(x)
            x = x.permute(0, 3, 1, 2)
        else:
            x = self.bn(x)
        return x


class FeedForwardNetwork(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU, drop=0.0, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = ConvLayerNorm(in_features, hidden_features, norm_cfg=norm_cfg)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = ConvLayerNorm(hidden_features, out_features, norm_cfg=norm_cfg)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class AxialPositionalEmbedding(nn.Module):

    def __init__(self, dim, shape):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn([1, dim, shape]), requires_grad=True)

    def forward(self, x):
        B, C, N = x.shape
        x = x + F.interpolate(self.pos_embed, size=N, mode='linear', align_corners=False)
        return x


# BACKBONE

model_urls = {'convnext_tiny_1k': 'https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth', 'convnext_tiny_22k': 'https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_224.pth'}


class ConvNeXtBlock(nn.Module):

    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-06):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2D(dim, eps=1e-06)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x


class ConvNeXt(nn.Module):

    def __init__(self, in_channels=3, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0.1, layer_scale_init_value=1e-06, pretrained=True, in_22k=True, custom_ckpt_path=None):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4), LayerNorm2D(dims[0], eps=1e-06, data_format='channels_first'))
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(LayerNorm2D(dims[i], eps=1e-06, data_format='channels_first'), nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2)))
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(len(depths)):
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(dim=dims[i], drop_path=dp_rates[cur + j], layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]))
            cur += depths[i]
        self.apply(self._init_weights)
        if pretrained:
            self._load_pretrained_weights(in_22k, custom_ckpt_path)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _load_pretrained_weights(self, in_22k=True, custom_ckpt_path=None):
        if custom_ckpt_path:
            ckpt = torch.load(custom_ckpt_path, map_location='cpu', weights_only=True)
            state_dict = ckpt.get('model', ckpt)
            convnext_state_dict = {k: v for k, v in state_dict.items() if k.startswith(('downsample_layers.', 'stages.')) and k in self.state_dict() and (v.shape == self.state_dict()[k].shape)}
            self.load_state_dict(convnext_state_dict, strict=False)
        else:
            url_key = 'convnext_tiny_22k' if in_22k else 'convnext_tiny_1k'
            ckpt = torch.hub.load_state_dict_from_url(model_urls[url_key], map_location='cpu')
            self.load_state_dict(ckpt.get('model', ckpt), strict=False)

    def forward(self, x):
        x0 = self.stages[0](self.downsample_layers[0](x))
        x1 = self.stages[1](self.downsample_layers[1](x0))
        x2 = self.stages[2](self.downsample_layers[2](x1))
        x3 = self.stages[3](self.downsample_layers[3](x2))
        return (x0, x1, x2, x3)


# UPSAMPLING

class BaseModule(nn.Module):

    def __init__(self):
        super().__init__()

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)


class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-06, data_format='channels_last'):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ['channels_last', 'channels_first']:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == 'channels_first':
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class MixedUpsampling(BaseModule):

    def __init__(self, input_chans=768, output_chans=192):
        super().__init__()
        self.interpolation = nn.UpsamplingBilinear2d(scale_factor=2)
        self.conv = nn.Conv2d(in_channels=input_chans, out_channels=output_chans, kernel_size=1)
        self.trans_conv = nn.ConvTranspose2d(in_channels=input_chans, out_channels=output_chans, kernel_size=2, stride=2)
        self.apply(self.init_weights)

    def forward(self, x):
        return self.trans_conv(x) + self.conv(self.interpolation(x))


class ConvFirstMixedUpsampling(BaseModule):

    def __init__(self, input_chans=768, output_chans=192):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=input_chans, out_channels=output_chans, kernel_size=1)
        self.interpolation = nn.UpsamplingBilinear2d(scale_factor=2)
        self.trans_conv = nn.ConvTranspose2d(in_channels=output_chans, out_channels=output_chans, kernel_size=2, stride=2)
        self.apply(self.init_weights)

    def forward(self, x):
        x = self.conv(x)
        return self.trans_conv(x) + self.interpolation(x)


class MixedUpsamplingUnit(BaseModule):

    def __init__(self, input_chans=768, c_down_ratio=2, mode='mix_conv_first'):
        super().__init__()
        assert mode in ['normal', 'mix', 'mix_conv_first']
        upsample_layer = {'normal': lambda: nn.ConvTranspose2d(in_channels=input_chans, out_channels=input_chans // c_down_ratio, kernel_size=2, stride=2), 'mix': lambda: MixedUpsampling(input_chans=input_chans, output_chans=input_chans // c_down_ratio), 'mix_conv_first': lambda: ConvFirstMixedUpsampling(input_chans=input_chans, output_chans=input_chans // c_down_ratio)}[mode]()
        self.integrated_layer = nn.Sequential(LayerNorm(input_chans, eps=1e-06, data_format='channels_first'), upsample_layer, nn.GELU())
        self.apply(self.init_weights)

    def forward(self, x):
        return self.integrated_layer(x)


# PDE


EXPERIMENTS = {
    "A0_mixed": (True, "mixed"),
    "A2_transpose": (True, "transpose"),
    "A2_bilinear": (True, "bilinear"),
    "A2_nearest": (True, "nearest"),
    "A2_bicubic": (True, "bicubic"),
    "A1_no_shallow": (False, "mixed"),
    "GSI_none": (True, "mixed"),
    "GSI_st_only": (True, "mixed"),
    "GSI_lwsa_only": (True, "mixed"),
    "GSI_gci_only": (True, "mixed"),
    "GSI_lwsa_gci": (True, "mixed"),
    "GSI_full": (True, "mixed"),
    "A3_no_temporal": (True, "mixed"),
}

class ProjectionUpsampling(BaseModule):
    """Keep the original 1x1 projection, then select one upsampling branch."""
    def __init__(self, input_chans, output_chans, mode):
        super().__init__()
        self.conv = nn.Conv2d(input_chans, output_chans, 1)
        if mode == "transpose":
            self.resize = nn.ConvTranspose2d(output_chans, output_chans, 2, stride=2)
        elif mode == "bilinear":
            # Same bilinear convention as the mixed baseline (align_corners=True).
            self.resize = nn.UpsamplingBilinear2d(scale_factor=2)
        elif mode == "nearest":
            self.resize = nn.Upsample(scale_factor=2, mode="nearest")
        elif mode == "bicubic":
            self.resize = nn.Upsample(scale_factor=2, mode="bicubic", align_corners=True)
        else:
            raise ValueError(mode)
        self.apply(self.init_weights)

    def forward(self, x):
        return self.resize(self.conv(x))

class AlternativeUpsamplingUnit(BaseModule):
    def __init__(self, in_channels, channels, mode):
        super().__init__()
        self.integrated_layer = nn.Sequential(
            LayerNorm(in_channels, eps=1e-6, data_format="channels_first"),
            ProjectionUpsampling(in_channels, channels, mode),
            nn.GELU(),
        )
        self.apply(self.init_weights)

    def forward(self, x):
        return self.integrated_layer(x)

class DetailEnhancementUnit(nn.Module):
    def __init__(self, in_channels, use_shallow=True, upsampling="mixed"):
        super().__init__()
        channels = in_channels // 2
        self.use_shallow = use_shallow
        if upsampling == "mixed":
            self.upsample = MixedUpsamplingUnit(in_channels)
        else:
            self.upsample = AlternativeUpsamplingUnit(in_channels, channels, upsampling)
        fusion_input = channels * 2 if use_shallow else channels
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_input, channels, 3, padding=1),
            LayerNorm2D(channels, data_format="channels_first"),
            nn.ReLU(),
        )

    def forward(self, deep, shallow=None):
        deep = self.upsample(deep)
        if not self.use_shallow:
            return self.fusion(deep)
        if shallow is None:
            raise ValueError("Shallow features are required for this experiment")
        shallow = F.interpolate(shallow, size=deep.shape[-2:], mode="bilinear", align_corners=False)
        return self.fusion(torch.cat([deep, shallow], dim=1))



# ST_ASA

class SpatiotemporalAxialSqueezeAttention(nn.Module):

    def __init__(self, dim, key_dim, num_heads, dilation=1, attn_ratio=2.0, activation=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.num_heads = num_heads
        self.temporal_interaction = True
        self.scale = key_dim ** (-0.5)
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        self.to_weightw = ConvLayerNorm(dim, 1, 1, norm_cfg=norm_cfg)
        self.to_weighth = ConvLayerNorm(dim, 1, 1, norm_cfg=norm_cfg)
        self.proj_encode_row = torch.nn.Sequential(activation(), ConvLayerNorm(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))
        self.pos_emb_rowq = AxialPositionalEmbedding(nh_kd, 16)
        self.pos_emb_rowk = AxialPositionalEmbedding(nh_kd, 16)
        self.proj_encode_column = torch.nn.Sequential(activation(), ConvLayerNorm(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))
        self.pos_emb_columnq = AxialPositionalEmbedding(nh_kd, 16)
        self.pos_emb_columnk = AxialPositionalEmbedding(nh_kd, 16)
        self.proj_encode_columnt = torch.nn.Sequential(activation(), ConvLayerNorm(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))
        self.proj_encode_rowt = torch.nn.Sequential(activation(), ConvLayerNorm(self.dh, self.dh, bn_weight_init=0, norm_cfg=norm_cfg))

    def forward(self, x, q, k, v):
        B, C, H, W = x.shape
        ww = self.to_weightw(x)
        wh = self.to_weighth(x)
        qh = self.axis_weighted_pool(q, wh, axis='h')
        kh = self.axis_weighted_pool(k, wh, axis='h')
        vh = self.axis_weighted_pool(v, wh, axis='h')
        qw = self.axis_weighted_pool(q, ww, axis='w')
        kw = self.axis_weighted_pool(k, ww, axis='w')
        vw = self.axis_weighted_pool(v, ww, axis='w')
        qrow = self.pos_emb_rowq(qw).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)
        krow = self.pos_emb_rowk(kw).reshape(B, self.num_heads, -1, H)
        vrow = vw.reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)
        attn_row = torch.matmul(qrow, krow) * self.scale
        attn_row = attn_row.softmax(dim=-1)
        xx_row = torch.matmul(attn_row, vrow)
        xx_row = self.proj_encode_row(xx_row.permute(0, 1, 3, 2).reshape(B, self.dh, H, 1))
        qcolumn = self.pos_emb_columnq(qh).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)
        kcolumn = self.pos_emb_columnk(kh).reshape(B, self.num_heads, -1, W)
        vcolumn = vh.reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)
        attn_column = torch.matmul(qcolumn, kcolumn) * self.scale
        attn_column = attn_column.softmax(dim=-1)
        xx_column = torch.matmul(attn_column, vcolumn)
        xx_column = self.proj_encode_column(xx_column.permute(0, 1, 3, 2).reshape(B, self.dh, 1, W))
        if not self.temporal_interaction:
            return xx_row.add(xx_column)
        qrowt = qrow.permute(1, 2, 0, 3)
        krowt = krow.permute(1, 3, 2, 0)
        vrowt = vrow.permute(1, 2, 0, 3)
        attn_rowt = torch.matmul(qrowt, krowt)
        attn_rowt = attn_rowt.softmax(dim=-1)
        xx_rowt = torch.matmul(attn_rowt, vrowt)
        xx_rowt = self.proj_encode_rowt(xx_rowt.permute(2, 0, 3, 1).reshape(B, self.dh, H, 1))
        qcolunmt = qcolumn.permute(1, 2, 0, 3)
        kcolunmt = kcolumn.permute(1, 3, 2, 0)
        vcolunmt = vcolumn.permute(1, 2, 0, 3)
        attn_columnt = torch.matmul(qcolunmt, kcolunmt)
        attn_columnt = attn_columnt.softmax(dim=-1)
        xx_columnt = torch.matmul(attn_columnt, vcolunmt)
        xx_columnt = self.proj_encode_columnt(xx_columnt.permute(2, 0, 3, 1).reshape(B, self.dh, 1, W))
        xxt = xx_rowt.add(xx_columnt)
        xx = xx_row.add(xx_column) + xxt
        return xx

    def axis_weighted_pool(self, x, w, axis: str):
        """
            x: (T, C, H, W)
            w: (T, 1, H, W)
            """
        if axis == 'h':
            x_ = x.permute(0, 3, 1, 2)
            w_ = w.permute(0, 3, 2, 1)
            out = torch.matmul(x_, w_) / x.shape[2]
            out = out.squeeze(-1).permute(0, 2, 1)
        elif axis == 'w':
            x_ = x.permute(0, 2, 1, 3)
            w_ = w.permute(0, 2, 3, 1)
            out = torch.matmul(x_, w_) / x.shape[3]
            out = out.squeeze(-1).permute(0, 2, 1)
        else:
            raise ValueError("axis must be 'h' or 'w'")
        return out


# LWSA

class LocalWindowSpatiotemporalAttention(nn.Module):

    def __init__(self, dim, key_dim, num_heads, dilation=1, attn_ratio=2.0, activation=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.fold = nn.Unfold(kernel_size=3, padding=dilation, dilation=dilation)
        self.temporal_interaction = True

    def forward(self, q, k, v):
        t, c1, h, w = q.shape
        t, c2, h, w = v.shape
        if not self.temporal_interaction:
            # T remains a batch axis. Each attention matrix is 9x9, never (T*9)x(T*9).
            qlocal = rearrange(self.fold(q), 't (c k) hw -> t hw k c', c=c1)
            klocal = rearrange(self.fold(k), 't (c k) hw -> t hw c k', c=c1)
            vlocal = rearrange(self.fold(v), 't (c k) hw -> t hw k c', c=c2)
            score = torch.matmul(qlocal, klocal).softmax(dim=-1)
            return torch.matmul(score, vlocal).permute(0, 3, 1, 2)
        qfold = rearrange(self.fold(q), 't (c k2) hw -> hw t k2 c', c=c1)
        qfold = rearrange(qfold, 'hw t k2 c -> hw (t k2) c')
        kfold = rearrange(self.fold(k), 't (c k2) hw -> hw c t k2', c=c1)
        kfold = rearrange(kfold, ' hw c t k2 -> hw c (t k2) ')
        vfold = rearrange(self.fold(v), 't (c k2) hw -> hw t (k2 c)', c=c2)
        vfold = rearrange(vfold, 'hw t (k2 c) ->hw (t k2) c', c=c2)
        score1 = F.softmax(torch.matmul(qfold, kfold), dim=-1)
        vst = torch.matmul(score1, vfold)
        vst_re = rearrange(vst, 'hw (t k2) c -> t c hw k2', c=c2, k2=9)
        return vst_re


# GCI

class GlobalToLocalContextInjection(nn.Module):

    def __init__(self, dim, key_dim, num_heads, dilation=1, attn_ratio=2.0, activation=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.proj = torch.nn.Sequential(activation(), ConvLayerNorm(self.dh, dim, bn_weight_init=0, norm_cfg=norm_cfg))

    def forward(self, xx, vst_re, v):
        t, c2, h, w = v.shape
        xx_hw = rearrange(xx, 't c h w -> t c (h w)', c=c2)
        center = xx_hw.unsqueeze(-1)
        center = center.permute(0, 2, 1, 3)
        vst_hw = vst_re.permute(0, 2, 3, 1)
        score = torch.matmul(vst_hw, center)
        score = F.softmax(score, dim=-2)
        fused = torch.sum(vst_hw * score, dim=-2)
        fused = rearrange(fused, 't (h w) c -> t c h w', c=c2, h=h, w=w)
        xx = v.add(fused)
        xx = self.proj(xx)
        return xx


# GFC

class GatedFeatureCalibration(nn.Module):

    def __init__(self, dim, key_dim, num_heads, dilation=1, attn_ratio=2.0, activation=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.dwconv = ConvLayerNorm(self.dh + 2 * nh_kd, self.dh + 2 * nh_kd, ks=5, stride=1, pad=2, dilation=1, groups=self.dh + 2 * nh_kd, norm_cfg=norm_cfg)
        self.act = activation()
        self.pwconv = ConvLayerNorm(self.dh + 2 * nh_kd, dim, ks=1, norm_cfg=norm_cfg)
        self.sigmoid = HardSigmoid()

    def forward(self, q, k, v, injected):
        qkv = torch.cat([q, k, v], dim=1)
        qkv = self.act(self.dwconv(qkv))
        qkv = self.pwconv(qkv)
        return self.sigmoid(injected) * qkv


# GSI

class GlobalToLocalSpatiotemporalInjection(nn.Module):

    def __init__(self, dim, key_dim, num_heads, attn_ratio=2.0, activation=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.to_q = ConvLayerNorm(dim, key_dim * num_heads, norm_cfg=norm_cfg)
        self.to_k = ConvLayerNorm(dim, key_dim * num_heads, norm_cfg=norm_cfg)
        self.to_v = ConvLayerNorm(dim, int(attn_ratio * key_dim) * num_heads, norm_cfg=norm_cfg)
        args = dict(dim=dim, key_dim=key_dim, num_heads=num_heads, attn_ratio=attn_ratio, activation=activation, norm_cfg=norm_cfg)
        self.st_asa = SpatiotemporalAxialSqueezeAttention(**args)
        self.lwsa = LocalWindowSpatiotemporalAttention(**args)
        self.gci = GlobalToLocalContextInjection(**args)
        self.gfc = GatedFeatureCalibration(**args)
        self.variant = 'GSI_full'

    def configure(self, variant):
        self.variant = variant
        if variant == 'A3_no_temporal':
            self.st_asa.temporal_interaction = False
            self.st_asa.proj_encode_rowt = None
            self.st_asa.proj_encode_columnt = None
            self.lwsa.temporal_interaction = False
            return
        if variant not in {'GSI_full', 'GSI_st_only'}:
            self.st_asa = None
        if variant not in {'GSI_full', 'GSI_lwsa_only', 'GSI_lwsa_gci'}:
            self.lwsa = None
        if variant in {'GSI_st_only', 'GSI_lwsa_only'}:
            # This output projection is shared plumbing, not query-guided GCI aggregation.
            self.output_projection = self.gci.proj
            self.gci = None

    @staticmethod
    def raw_neighbors(v):
        t, c, h, w = v.shape
        return F.unfold(v, kernel_size=3, padding=1).reshape(t, c, 9, h*w).permute(0, 1, 3, 2)

    def forward(self, x):
        q, k, v = (self.to_q(x), self.to_k(x), self.to_v(x))
        if self.variant == 'GSI_st_only':
            injected = self.output_projection(v + self.st_asa(x, q, k, v))
            return self.gfc(q, k, v, injected)
        if self.variant == 'GSI_lwsa_only':
            local = self.lwsa(q, k, v).mean(dim=-1).reshape_as(v)
            injected = self.output_projection(v + local)
            return self.gfc(q, k, v, injected)
        global_context = self.st_asa(x, q, k, v) if self.st_asa is not None else v
        local_context = self.lwsa(q, k, v) if self.lwsa is not None else self.raw_neighbors(v)
        injected = self.gci(global_context, local_context, v)
        return self.gfc(q, k, v, injected)


# GGFR

class GlobalLocalGuidedFeatureReconstruction(nn.Module):

    def __init__(self, dim, key_dim, num_heads=8, mlp_ratio=4.0, attn_ratio=2.0, drop=0.0, drop_path=0.0, act_layer=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.gsi = GlobalToLocalSpatiotemporalInjection(dim, key_dim=key_dim, num_heads=num_heads, attn_ratio=attn_ratio, activation=act_layer, norm_cfg=norm_cfg)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.ffn = FeedForwardNetwork(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop, norm_cfg=norm_cfg)

    def forward(self, x1):
        if self.gsi is not None:
            x1 = x1 + self.drop_path(self.gsi(x1))
        x1 = x1 + self.drop_path(self.ffn(x1))
        return x1


class ReconstructionStage(nn.Module):

    def __init__(self, dim=768, depth=2, heads=8, attn_ratio=2.0):
        super().__init__()
        blocks = []
        for _ in range(depth):
            if dim == 768:
                blocks.append(GlobalLocalGuidedFeatureReconstruction(dim=768, key_dim=64, num_heads=heads, mlp_ratio=2.0, attn_ratio=attn_ratio, drop=0.0, drop_path=0.15, act_layer=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)))
            elif dim == 384:
                blocks.append(GlobalLocalGuidedFeatureReconstruction(dim=384, key_dim=48, num_heads=heads, mlp_ratio=2.0, attn_ratio=2, drop=0.0, drop_path=0.1, act_layer=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)))
            else:
                blocks.append(GlobalLocalGuidedFeatureReconstruction(dim=192, key_dim=32, num_heads=heads, mlp_ratio=2.0, attn_ratio=2, drop=0.0, drop_path=0.05, act_layer=nn.ReLU, norm_cfg=dict(type='LN', requires_grad=True)))
        self.blocks = nn.ModuleList(blocks)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x) + x
        return x


# REGRESSION

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False, ln=False, gelu=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, bias=bias)
        self.ln = LayerNorm2D(out_channels, data_format='channels_first') if ln else None
        self.gelu = nn.GELU() if gelu else None

    def forward(self, x):
        y = self.conv(x)
        if self.ln is not None:
            y = self.ln(y)
        if self.gelu is not None:
            y = self.gelu(y)
        return y


class DensityRegressionHead(nn.Sequential):

    def __init__(self, in_channels=192):
        super().__init__(ConvBlock(in_channels, in_channels // 2, kernel_size=1), ConvBlock(in_channels // 2, in_channels // 4, kernel_size=1), nn.Conv2d(in_channels // 4, 1, 1))


# CHECKPOINT

'Convert an original dsti state_dict to the paper-named GLSCNet layout.'


def convert_legacy_state_dict(state_dict):
    converted = OrderedDict()
    removed = []
    roots = {'ConvNeXt': 'backbone', 'upsample1': 'deu1.upsample', 'upsample2': 'deu2.upsample', 'prefuse1': 'deu1.fusion', 'prefuse2': 'deu2.fusion', 'Seabranch2': 'ggfr_stage1', 'Seabranch4': 'ggfr_stage2', 'regressionhead1': 'regression_head'}
    for original, value in state_dict.items():
        key = original.removeprefix('module.')
        if key.startswith(('regressionhead2.', 'fuse.')) or '.attn.fusion.' in key:
            removed.append(original)
            continue
        root, sep, rest = key.partition('.')
        key = roots.get(root, root) + sep + rest
        if key.startswith(('ggfr_stage1.', 'ggfr_stage2.')):
            key = key.replace('.mlp.', '.ffn.')
            if '.attn.' in key:
                prefix, suffix = key.split('.attn.', 1)
                member = suffix.split('.', 1)[0]
                if member.startswith(('pos_emb_', 'proj_encode_')) or member in {'to_weightw', 'to_weighth'}:
                    suffix = 'st_asa.' + suffix
                elif member in {'dwconv', 'pwconv', 'sigmoid'}:
                    suffix = 'gfc.' + suffix
                elif member == 'proj':
                    suffix = 'gci.' + suffix
                key = prefix + '.gsi.' + suffix
        if key in converted:
            raise ValueError(f'Duplicate converted key: {key}')
        converted[key] = value
    return (converted, removed)


def load_legacy_checkpoint(model, checkpoint, strict=True):
    """Accept a loaded checkpoint dictionary; torch.load remains caller-controlled."""
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint.get('model', checkpoint)))
    converted, removed = convert_legacy_state_dict(state)
    result = model.load_state_dict(converted, strict=strict)
    return (result, removed)


# GLSCNET

class GLSCNet(nn.Module):
    """GLSC with a T,C,H,W input of consecutive frames and legacy tuple output."""

    def __init__(self, in_channels=3, depths=(3, 3, 9, 3), dims=(96, 192, 384, 768), drop_path_rate=0.1, layer_scale_init_value=1e-06, frames=6, pretrained=True, custom_ckpt_path=None, experiment="A0_mixed"):
        super().__init__()
        if tuple(dims) != (96, 192, 384, 768):
            raise ValueError('The original reconstruction stages require Tiny channel dimensions.')
        self.backbone = ConvNeXt(in_channels=in_channels, depths=depths, dims=dims, drop_path_rate=drop_path_rate, layer_scale_init_value=layer_scale_init_value, pretrained=pretrained, custom_ckpt_path=custom_ckpt_path)
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        self.experiment = experiment
        use_shallow, upsampling = EXPERIMENTS[experiment]
        self.deu1 = DetailEnhancementUnit(dims[3], use_shallow, upsampling)
        self.ggfr_stage1 = ReconstructionStage(dims[2], depth=2)
        self.deu2 = DetailEnhancementUnit(dims[2], use_shallow, upsampling)
        self.ggfr_stage2 = ReconstructionStage(dims[1], depth=2)
        self.regression_head = DensityRegressionHead(dims[1])
        # Configure AFTER initialization so retained parameters share A0's seeded initialization.
        if experiment == 'GSI_none':
            for stage in [self.ggfr_stage1, self.ggfr_stage2]:
                for block in stage.blocks:
                    block.gsi = None  # Do not replace with Identity: that would add x a second time.
        elif experiment.startswith('GSI_') or experiment == 'A3_no_temporal':
            for stage in [self.ggfr_stage1, self.ggfr_stage2]:
                for block in stage.blocks:
                    block.gsi.configure(experiment)

    def forward(self, x):
        _, s2, s3, s4 = self.backbone(x)
        x = self.ggfr_stage1(self.deu1(s4, s3))
        x = self.ggfr_stage2(self.deu2(x, s2))
        return (self.regression_head(x), 0, 0)

GLSC = GLSCNet

__all__ = ["GLSC", "GLSCNet", "convert_legacy_state_dict", "load_legacy_checkpoint"]
