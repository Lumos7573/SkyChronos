"""SimVP adapted from A4Bio/SimVP with a shortcut-free image decoder."""
from typing import Dict, Sequence

import torch
from torch import nn


class BasicConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        transpose=False,
        act_norm=False,
    ):
        super(BasicConv2d, self).__init__()
        self.act_norm = act_norm
        if not transpose:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
            )
        else:
            self.conv = nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=stride // 2,
            )
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y


class ConvSC(nn.Module):
    def __init__(self, C_in, C_out, stride, transpose=False, act_norm=True):
        super(ConvSC, self).__init__()
        if stride == 1:
            transpose = False
        self.conv = BasicConv2d(
            C_in,
            C_out,
            kernel_size=3,
            stride=stride,
            padding=1,
            transpose=transpose,
            act_norm=act_norm,
        )

    def forward(self, x):
        y = self.conv(x)
        return y


class GroupConv2d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding, groups, act_norm=False
    ):
        super(GroupConv2d, self).__init__()
        self.act_norm = act_norm
        if in_channels % groups != 0:
            groups = 1
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.activate = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.activate(self.norm(y))
        return y


class Inception(nn.Module):
    def __init__(self, C_in, C_hid, C_out, incep_ker=[3, 5, 7, 11], groups=8):
        super(Inception, self).__init__()
        self.conv1 = nn.Conv2d(C_in, C_hid, kernel_size=1, stride=1, padding=0)
        layers = []
        for ker in incep_ker:
            layers.append(
                GroupConv2d(
                    C_hid,
                    C_out,
                    kernel_size=ker,
                    stride=1,
                    padding=ker // 2,
                    groups=groups,
                    act_norm=True,
                )
            )
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        y = 0
        for layer in self.layers:
            y += layer(x)
        return y


def stride_generator(N, reverse=False):
    strides = [1, 2] * 10
    if reverse:
        return list(reversed(strides[:N]))
    else:
        return strides[:N]


class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S):
        super(Encoder, self).__init__()
        strides = stride_generator(N_S)
        self.enc = nn.Sequential(
            ConvSC(C_in, C_hid, stride=strides[0]),
            *[ConvSC(C_hid, C_hid, stride=s) for s in strides[1:]],
        )

    def forward(self, x):
        return self.enc(x)


class Mid_Xnet(nn.Module):
    def __init__(self, channel_in, channel_hid, N_T, incep_ker=[3, 5, 7, 11], groups=8):
        super(Mid_Xnet, self).__init__()

        self.N_T = N_T
        enc_layers = [
            Inception(channel_in, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups)
        ]
        for i in range(1, N_T - 1):
            enc_layers.append(
                Inception(
                    channel_hid, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups
                )
            )
        enc_layers.append(
            Inception(
                channel_hid, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups
            )
        )

        dec_layers = [
            Inception(
                channel_hid, channel_hid // 2, channel_hid, incep_ker=incep_ker, groups=groups
            )
        ]
        for i in range(1, N_T - 1):
            dec_layers.append(
                Inception(
                    2 * channel_hid,
                    channel_hid // 2,
                    channel_hid,
                    incep_ker=incep_ker,
                    groups=groups,
                )
            )
        dec_layers.append(
            Inception(
                2 * channel_hid, channel_hid // 2, channel_in, incep_ker=incep_ker, groups=groups
            )
        )

        self.enc = nn.Sequential(*enc_layers)
        self.dec = nn.Sequential(*dec_layers)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T * C, H, W)

        # encoder
        skips = []
        z = x
        for i in range(self.N_T):
            z = self.enc[i](z)
            if i < self.N_T - 1:
                skips.append(z)

        # decoder
        z = self.dec[0](z)
        for i in range(1, self.N_T):
            z = self.dec[i](torch.cat([z.contiguous(), skips[-i].contiguous()], dim=1))

        y = z.reshape(B, T, C, H, W)
        return y


class ShortcutFreeDecoder(nn.Module):
    """Decode a complete future latent without an encoder feature shortcut."""

    def __init__(self, hidden_channels: int, output_channels: int, spatial_layers: int):
        super().__init__()
        strides = stride_generator(spatial_layers, reverse=True)
        self.dec = nn.Sequential(
            *[
                ConvSC(hidden_channels, hidden_channels, stride=stride, transpose=True)
                for stride in strides
            ]
        )
        self.readout = nn.Conv2d(hidden_channels, output_channels, kernel_size=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.readout(self.dec(latent))


class LatentAlignedSimVP(nn.Module):
    """Predict future encoder states and reconstruct frames without long skips."""

    def __init__(
        self,
        shape_in: Sequence[int],
        prediction_length: int | None = None,
        hid_s: int = 64,
        hid_t: int = 256,
        n_s: int = 4,
        n_t: int = 8,
        incep_ker: Sequence[int] = (3, 5, 7, 11),
        groups: int = 8,
    ):
        super().__init__()
        sequence_length, channels, _, _ = tuple(shape_in)
        self.sequence_length = int(sequence_length)
        self.prediction_length = (
            self.sequence_length if prediction_length is None else int(prediction_length)
        )
        if not 1 <= self.prediction_length <= self.sequence_length:
            raise ValueError(
                "prediction_length must be between 1 and the historical "
                f"sequence length ({self.sequence_length}), found "
                f"{self.prediction_length}."
            )
        self.hidden_channels = int(hid_s)

        # Keep these names compatible with the original SimVP checkpoint.
        self.enc = Encoder(channels, hid_s, n_s)
        self.hid = Mid_Xnet(
            self.sequence_length * hid_s,
            hid_t,
            n_t,
            list(incep_ker),
            groups,
        )
        self.dec = ShortcutFreeDecoder(hid_s, channels, n_s)

    def encode_sequence(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5:
            raise ValueError(
                f"Expected images with shape (B, T, C, H, W), found {tuple(images.shape)}."
            )
        batch, length, channels, height, width = images.shape
        latent_flat = self.enc(images.reshape(batch * length, channels, height, width))
        _, latent_channels, latent_height, latent_width = latent_flat.shape
        return latent_flat.reshape(
            batch,
            length,
            latent_channels,
            latent_height,
            latent_width,
        )

    def decode_sequence(self, latent: torch.Tensor) -> torch.Tensor:
        batch, length, channels, height, width = latent.shape
        frames = self.dec(latent.reshape(batch * length, channels, height, width))
        _, output_channels, output_height, output_width = frames.shape
        return frames.reshape(
            batch,
            length,
            output_channels,
            output_height,
            output_width,
        )

    def forward(
        self,
        historical_images: torch.Tensor,
        future_images: torch.Tensor | None = None,
        prediction_length: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        if historical_images.shape[1] != self.sequence_length:
            raise ValueError(
                f"Expected {self.sequence_length} historical frames, "
                f"found {historical_images.shape[1]}."
            )

        forecast_length = (
            self.prediction_length if prediction_length is None else int(prediction_length)
        )
        if not 1 <= forecast_length <= self.sequence_length:
            raise ValueError(
                f"prediction_length={forecast_length} must be between 1 and "
                f"{self.sequence_length}."
            )

        historical_latent = self.encode_sequence(historical_images)
        predicted_future_latent = self.hid(historical_latent)[:, :forecast_length]
        predicted_future_images = self.decode_sequence(predicted_future_latent)
        outputs = {
            "historical_latent": historical_latent,
            "predicted_future_latent": predicted_future_latent,
            "predicted_future_images": predicted_future_images,
        }

        if future_images is not None:
            if future_images.shape[1] < forecast_length:
                raise ValueError(
                    f"Need at least {forecast_length} future frames, found "
                    f"{future_images.shape[1]}."
                )
            # The target is an aligned coordinate in the same encoder space, but
            # gradients must not make the target chase the prediction.
            with torch.no_grad():
                outputs["target_future_latent"] = self.encode_sequence(
                    future_images[:, :forecast_length]
                )
        return outputs
