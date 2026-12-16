import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from torch_impl.spherical_dit import SphericalDiT


class SBLM(
    SphericalDiT,
    PyTorchModelHubMixin, 
    repo_url="SBLM",
    pipeline_tag="continuous-diffusion",
    license="mit",
):
    def __init__(self,):
        super().__init__()

    def forward(self, x):
        pass

config = {}
model = SBLM(**config)

model.save_pretrained("sblm")

model.push_to_hub("afrenkai/SBLM")

model = SBLM.from_pretrained("afrenkai/SBLM")
