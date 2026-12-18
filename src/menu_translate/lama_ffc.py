"""Minimal Fast Fourier Convolution (FFCResNet) architecture for Big-LaMa inference.

Adapted from https://github.com/advimman/lama (Fast Fourier Convolution, NeurIPS 2020)
with zero dependency on ``saicinpainting``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_activation(kind: str | bool = "tanh") -> nn.Module:
    if kind == "tanh":
        return nn.Tanh()
    if kind == "sigmoid":
        return nn.Sigmoid()
    if kind is False:
        return nn.Identity()
    raise ValueError(f"Unknown activation kind {kind}")


def _instantiate_act(act_cls: Any) -> nn.Module:
    if act_cls is nn.Identity:
        return nn.Identity()
    try:
        return act_cls(inplace=True)
    except TypeError:
        return act_cls()


class FourierUnit(nn.Module):
    """Frequency-domain 1x1 convolution unit over real/imag FFT channels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 1,
        spatial_scale_factor: float | None = None,
        spatial_scale_mode: str = "bilinear",
        spectral_pos_encoding: bool = False,
        use_se: bool = False,
        se_kwargs: dict[str, Any] | None = None,
        ffc3d: bool = False,
        fft_norm: str = "ortho",
    ) -> None:
        super().__init__()
        _ = se_kwargs
        self.groups = groups
        self.conv_layer = nn.Conv2d(
            in_channels=in_channels * 2 + (2 if spectral_pos_encoding else 0),
            out_channels=out_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=self.groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)
        self.use_se = use_se
        self.spatial_scale_factor = spatial_scale_factor
        self.spatial_scale_mode = spatial_scale_mode
        self.spectral_pos_encoding = spectral_pos_encoding
        self.ffc3d = ffc3d
        self.fft_norm = fft_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        orig_size = x.shape[-2:]
        if self.spatial_scale_factor is not None:
            x = F.interpolate(
                x,
                scale_factor=self.spatial_scale_factor,
                mode=self.spatial_scale_mode,
                align_corners=False,
            )

        fft_dim = (-3, -2, -1) if self.ffc3d else (-2, -1)
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm=self.fft_norm)
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()
        ffted = ffted.view((batch, -1, *ffted.size()[3:]))

        if self.spectral_pos_encoding:
            height, width = ffted.shape[-2:]
            coords_vert = (
                torch.linspace(0, 1, height)[None, None, :, None]
                .expand(batch, 1, height, width)
                .to(ffted)
            )
            coords_hor = (
                torch.linspace(0, 1, width)[None, None, None, :]
                .expand(batch, 1, height, width)
                .to(ffted)
            )
            ffted = torch.cat((coords_vert, coords_hor, ffted), dim=1)

        ffted = self.relu(self.bn(self.conv_layer(ffted)))
        ffted = (
            ffted.view((batch, -1, 2, *ffted.size()[2:]))
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )
        ffted_c = torch.complex(ffted[..., 0], ffted[..., 1])

        ifft_shape_slice = x.shape[-3:] if self.ffc3d else x.shape[-2:]
        output = torch.fft.irfftn(
            ffted_c,
            s=ifft_shape_slice,
            dim=fft_dim,
            norm=self.fft_norm,
        )
        if self.spatial_scale_factor is not None:
            output = F.interpolate(
                output,
                size=orig_size,
                mode=self.spatial_scale_mode,
                align_corners=False,
            )
        return output


class SpectralTransform(nn.Module):
    """Global spectral branch combining full-frame and local FourierUnits."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        enable_lfu: bool = True,
        **fu_kwargs: Any,
    ) -> None:
        super().__init__()
        self.enable_lfu = enable_lfu
        self.downsample: nn.Module = (
            nn.AvgPool2d(kernel_size=(2, 2), stride=2) if stride == 2 else nn.Identity()
        )
        self.stride = stride
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels // 2,
                kernel_size=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(out_channels // 2, out_channels // 2, groups, **fu_kwargs)
        if self.enable_lfu:
            self.lfu = FourierUnit(out_channels // 2, out_channels // 2, groups)
        self.conv2 = nn.Conv2d(
            out_channels // 2,
            out_channels,
            kernel_size=1,
            groups=groups,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.downsample(x))
        output = self.fu(x)

        if self.enable_lfu:
            _n, c, h, _w = x.shape
            split_no = 2
            split_s = h // split_no
            xs = torch.cat(torch.split(x[:, : c // 4], split_s, dim=-2), dim=1).contiguous()
            xs = torch.cat(torch.split(xs, split_s, dim=-1), dim=1).contiguous()
            xs = self.lfu(xs).repeat(1, 1, split_no, split_no).contiguous()
        else:
            xs = 0
        return self.conv2(x + output + xs)


class FFC(nn.Module):
    """Fast Fourier Convolution coupling local spatial and global spectral streams."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        enable_lfu: bool = True,
        padding_type: str = "reflect",
        gated: bool = False,
        **spectral_kwargs: Any,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("Stride should be 1 or 2.")
        self.stride = stride

        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.global_in_num = in_cg

        mod_l2l: Any = nn.Identity if (in_cl == 0 or out_cl == 0) else nn.Conv2d
        self.convl2l = mod_l2l(
            in_cl,
            out_cl,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode=padding_type,
        )
        mod_l2g: Any = nn.Identity if (in_cl == 0 or out_cg == 0) else nn.Conv2d
        self.convl2g = mod_l2g(
            in_cl,
            out_cg,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode=padding_type,
        )
        mod_g2l: Any = nn.Identity if (in_cg == 0 or out_cl == 0) else nn.Conv2d
        self.convg2l = mod_g2l(
            in_cg,
            out_cl,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode=padding_type,
        )
        mod_g2g: Any = nn.Identity if (in_cg == 0 or out_cg == 0) else SpectralTransform
        self.convg2g = mod_g2g(
            in_cg,
            out_cg,
            stride,
            1 if groups == 1 else groups // 2,
            enable_lfu,
            **spectral_kwargs,
        )
        self.gated = gated
        mod_gate: Any = (
            nn.Identity if (in_cg == 0 or out_cl == 0 or not self.gated) else nn.Conv2d
        )
        self.gate = mod_gate(in_channels, 2, 1)

    def forward(self, x: Any) -> tuple[Any, Any]:
        x_l, x_g = x if isinstance(x, tuple) else (x, 0)
        out_xl: Any = 0
        out_xg: Any = 0

        if self.gated:
            parts = [x_l]
            if torch.is_tensor(x_g):
                parts.append(x_g)
            gates = torch.sigmoid(self.gate(torch.cat(parts, dim=1)))
            g2l_gate, l2g_gate = gates.chunk(2, dim=1)
        else:
            g2l_gate, l2g_gate = 1, 1

        if self.ratio_gout != 1:
            out_xl = self.convl2l(x_l) + self.convg2l(x_g) * g2l_gate
        if self.ratio_gout != 0:
            out_xg = self.convl2g(x_l) * l2g_gate + self.convg2g(x_g)
        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    """FFC + BatchNorm + Activation composite layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        norm_layer: Any = nn.BatchNorm2d,
        activation_layer: Any = nn.Identity,
        padding_type: str = "reflect",
        enable_lfu: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.ffc = FFC(
            in_channels,
            out_channels,
            kernel_size,
            ratio_gin,
            ratio_gout,
            stride,
            padding,
            dilation,
            groups,
            bias,
            enable_lfu,
            padding_type=padding_type,
            **kwargs,
        )
        lnorm = nn.Identity if ratio_gout == 1 else norm_layer
        gnorm = nn.Identity if ratio_gout == 0 else norm_layer
        global_channels = int(out_channels * ratio_gout)
        self.bn_l = lnorm(out_channels - global_channels)
        self.bn_g = gnorm(global_channels)

        lact = nn.Identity if ratio_gout == 1 else activation_layer
        gact = nn.Identity if ratio_gout == 0 else activation_layer
        self.act_l = _instantiate_act(lact)
        self.act_g = _instantiate_act(gact)

    def forward(self, x: Any) -> tuple[Any, Any]:
        x_l, x_g = self.ffc(x)
        return self.act_l(self.bn_l(x_l)), self.act_g(self.bn_g(x_g))


class FFCResnetBlock(nn.Module):
    """Residual block of two FFC_BN_ACT stages."""

    def __init__(
        self,
        dim: int,
        padding_type: str,
        norm_layer: Any,
        activation_layer: Any = nn.ReLU,
        dilation: int = 1,
        inline: bool = False,
        **conv_kwargs: Any,
    ) -> None:
        super().__init__()
        self.conv1 = FFC_BN_ACT(
            dim,
            dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            norm_layer=norm_layer,
            activation_layer=activation_layer,
            padding_type=padding_type,
            **conv_kwargs,
        )
        self.conv2 = FFC_BN_ACT(
            dim,
            dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            norm_layer=norm_layer,
            activation_layer=activation_layer,
            padding_type=padding_type,
            **conv_kwargs,
        )
        self.inline = inline

    def forward(self, x: Any) -> Any:
        if self.inline:
            x_l = x[:, : -self.conv1.ffc.global_in_num]
            x_g = x[:, -self.conv1.ffc.global_in_num :]
        else:
            x_l, x_g = x if isinstance(x, tuple) else (x, 0)

        id_l, id_g = x_l, x_g
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        out: Any = (id_l + x_l, id_g + x_g)
        if self.inline:
            out = torch.cat(out, dim=1)
        return out


class ConcatTupleLayer(nn.Module):
    """Merge ``(local, global)`` tuple back into a single feature tensor."""

    def forward(self, x: tuple[Any, Any]) -> torch.Tensor:
        x_l, x_g = x
        if not torch.is_tensor(x_g):
            return x_l
        return torch.cat(x, dim=1)


class FFCResNetGenerator(nn.Module):
    """Big-LaMa 4-channel (RGB + mask) -> 3-channel (RGB) generator."""

    def __init__(
        self,
        input_nc: int,
        output_nc: int,
        ngf: int = 64,
        n_downsampling: int = 3,
        n_blocks: int = 9,
        norm_layer: Any = nn.BatchNorm2d,
        padding_type: str = "reflect",
        activation_layer: Any = nn.ReLU,
        up_norm_layer: Any = nn.BatchNorm2d,
        up_activation: nn.Module | None = None,
        init_conv_kwargs: dict[str, Any] | None = None,
        downsample_conv_kwargs: dict[str, Any] | None = None,
        resnet_conv_kwargs: dict[str, Any] | None = None,
        add_out_act: str | bool = True,
        max_features: int = 1024,
        out_ffc: bool = False,
        out_ffc_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        init_kw = init_conv_kwargs or {}
        down_kw = downsample_conv_kwargs or {}
        res_kw = resnet_conv_kwargs or {}
        out_kw = out_ffc_kwargs or {}
        up_act = up_activation if up_activation is not None else nn.ReLU(True)

        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            FFC_BN_ACT(
                input_nc,
                ngf,
                kernel_size=7,
                padding=0,
                norm_layer=norm_layer,
                activation_layer=activation_layer,
                **init_kw,
            ),
        ]

        for i in range(n_downsampling):
            mult = 2**i
            cur_kw = dict(down_kw)
            if i == n_downsampling - 1:
                cur_kw["ratio_gout"] = res_kw.get("ratio_gin", 0)
            layers.append(
                FFC_BN_ACT(
                    min(max_features, ngf * mult),
                    min(max_features, ngf * mult * 2),
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    norm_layer=norm_layer,
                    activation_layer=activation_layer,
                    **cur_kw,
                )
            )

        feats_bottleneck = min(max_features, ngf * (2**n_downsampling))
        for _ in range(n_blocks):
            layers.append(
                FFCResnetBlock(
                    feats_bottleneck,
                    padding_type=padding_type,
                    activation_layer=activation_layer,
                    norm_layer=norm_layer,
                    **res_kw,
                )
            )
        layers.append(ConcatTupleLayer())

        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            out_ch = min(max_features, int(ngf * mult / 2))
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        min(max_features, ngf * mult),
                        out_ch,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                    ),
                    up_norm_layer(out_ch),
                    up_act,
                ]
            )

        if out_ffc:
            layers.append(
                FFCResnetBlock(
                    ngf,
                    padding_type=padding_type,
                    activation_layer=activation_layer,
                    norm_layer=norm_layer,
                    inline=True,
                    **out_kw,
                )
            )

        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            ]
        )
        if add_out_act:
            layers.append(get_activation("tanh" if add_out_act is True else add_out_act))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


BIG_LAMA_CONFIG: dict[str, Any] = {
    "input_nc": 4,
    "output_nc": 3,
    "ngf": 64,
    "n_downsampling": 3,
    "n_blocks": 18,
    "add_out_act": "sigmoid",
    "init_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
    "downsample_conv_kwargs": {"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
    "resnet_conv_kwargs": {"ratio_gin": 0.75, "ratio_gout": 0.75, "enable_lfu": False},
}


def make_big_lama() -> FFCResNetGenerator:
    """Instantiate an uninitialized Big-LaMa FFCResNetGenerator."""
    return FFCResNetGenerator(**BIG_LAMA_CONFIG)
