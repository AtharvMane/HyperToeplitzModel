import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import rfft2, irfft2
from torch.profiler import profile

from jaxtyping import jaxtyped, BFloat16, Float
from beartype import beartype as typechecker
from torch import Tensor


class RMSNorm2D(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim), requires_grad=True)
        self.eps = eps

    @jaxtyped(typechecker=typechecker)
    def forward(
            self,
            x: Float[Tensor, "B C H W"] | BFloat16[Tensor, "B C H W"],
        )-> Float[Tensor, "B C H W"] | BFloat16[Tensor, "B C H W"]:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.scale 


class SpatialSoftmax(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
            self,
            x: Float[Tensor, "B 1 H W"] | BFloat16[Tensor, "B 1 H W"],
            mask: Float[Tensor, "B 1 H W"] | BFloat16[Tensor, "B 1 H W"] | None = None
        ) -> Float[Tensor, "B 1 H W"] | BFloat16[Tensor, "B 1 H W"]:

        x_max = torch.amax(x, dim=(2, 3), keepdim=True)
        
        # 2. Compute exponentials
        x_exp = torch.exp(x - x_max)
        
        # 3. Sum over spatial dims and normalize
        x_sum = torch.sum(x_exp, dim=(2, 3), keepdim=True)
        return x_exp / x_sum


class HyperToeplitzMixerLayer(nn.Module):
    def __init__(
            self,
            input_dim: int,
            embed_dim: int,
            output_dim: int,
            activation: nn.Module = nn.GELU()
        ):
        super().__init__()
        self.input_projector = nn.Conv2d(input_dim, embed_dim, kernel_size=1)
        self.hyper_toeplitz_kernel_creator = nn.Conv2d(embed_dim, 1, kernel_size=5, padding=2)
        self.output_projector = nn.Conv2d(2*embed_dim, output_dim, kernel_size=1)

        self.norm = RMSNorm2D(embed_dim)
        self.softmax = SpatialSoftmax()

        self.dropout = nn.Dropout(0.1)
        self.activation = activation

    @jaxtyped(typechecker=typechecker)
    def forward(
            self,
            x: Float[Tensor, "B C H W"] | BFloat16[Tensor, "B C H W"],
            mask: Float[Tensor, "B 1 H W"] | BFloat16[Tensor, "B 1 H W"] | None = None,
        ) -> torch.Tensor:

        # Create Toeplitz parameters
        x = self.input_projector(x)
        toeplitz_params_key = self.softmax(self.toeplitz_kernel_creator(x))

        conv_output = self.fft_conv(x, toeplitz_params_key)
        conv_output = self.norm(conv_output)
        conv_output = self.activation(conv_output)


    
    
    @jaxtyped(typechecker=typechecker)
    def fft_conv(
            self,
            inp: Float[Tensor, "B C H W"] | BFloat16[Tensor, "B C H W"],
            ker: Float[Tensor, "B 1 H W"] | BFloat16[Tensor, "B 1 H W"],
        ) -> Tensor:
        B, C, H, W = inp.shape
        inp_fft = rfft2(inp)
        ker_fft = rfft2(ker)
        return irfft2(inp_fft*ker_fft, s = (H, W))




        