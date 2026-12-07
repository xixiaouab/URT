import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class TransportAdapter(nn.Module):
    """Delta H = gamma * (GELU(H V) * sigmoid(W_g^T mean(H) + b_g)) U^T, added before a frozen block.

    Ablation switches (comma list in env URT_VARIANT): nogamma (gamma fixed to 1), nogate (a = 1), nolocal (no H V term),
    nostiefel (U unconstrained: no orthogonal init, no penalty), cls (gate reads the [CLS] token), gammanormal
    (gamma ~ N(0, 0.02)), cayley (U kept exactly orthonormal by a Cayley parametrization, no penalty)."""

    def __init__(self, dim, rank=16, channels_first=False):
        super().__init__()
        self.flags = set(os.environ.get("URT_VARIANT", "").split(",")) - {""}
        f = self.flags
        if "nolocal" not in f:
            self.local = nn.Linear(dim, rank, bias=False)      # V_l
            nn.init.kaiming_normal_(self.local.weight)
        if "nogate" not in f:
            self.gate = nn.Linear(dim, rank)                   # W_{g,l}, b_{g,l}
            nn.init.kaiming_normal_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        self.basis = nn.Parameter(torch.empty(dim, rank))      # U_l
        if "nostiefel" in f:
            if "nogamma" in f: nn.init.zeros_(self.basis)      # identity start must then come from U = 0
            else: nn.init.normal_(self.basis, std=dim ** -0.5)
        else:
            nn.init.orthogonal_(self.basis)                    # U^T U = I_r
        if "nogamma" in f:
            self.register_buffer("gamma", torch.ones(1))
        else:
            self.gamma = nn.Parameter(torch.zeros(1))          # gamma_l = 0
            if "gammanormal" in f: nn.init.normal_(self.gamma, std=0.02)
        if "cayley" in f:
            torch.nn.utils.parametrizations.orthogonal(self, "basis", orthogonal_map="cayley")
        self.channels_first = channels_first

    def forward(self, h):
        if self.channels_first:
            h = h.permute(0, 2, 3, 1)
        f = self.flags
        latent = F.gelu(self.local(h)) if "nolocal" not in f else None
        if "nogate" not in f:
            summary = h[:, :1] if "cls" in f else h.mean(dim=tuple(range(1, h.dim() - 1)), keepdim=True)
            g = torch.sigmoid(self.gate(summary))
            latent = g if latent is None else latent * g
        basis = self.basis.to(latent.dtype) if "cayley" in f else self.basis
        h = h + self.gamma * (latent @ basis.t())
        if self.channels_first:
            h = h.permute(0, 3, 1, 2)
        return h

    def orth_penalty(self):
        if self.flags & {"nostiefel", "cayley"}:
            return self.basis.new_zeros(())
        gram = self.basis.t() @ self.basis
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        return (gram - eye).pow(2).sum()


class AdaptedBlock(nn.Module):
    def __init__(self, block, adapter):
        super().__init__()
        self.adapter = adapter
        self.block = block

    def forward(self, x, *args, **kwargs):
        return self.block(self.adapter(x), *args, **kwargs)


def _wrap(blocks, dim, rank, channels_first=False):
    adapters = []
    for index in range(len(blocks)):
        adapter = TransportAdapter(dim, rank, channels_first)
        blocks[index] = AdaptedBlock(blocks[index], adapter)
        adapters.append(adapter)
    return adapters


class AdaptedModel(nn.Module):
    def __init__(self, backbone, num_classes, rank=16, checkpoint=None, image_size=None):
        super().__init__()
        kwargs = {"img_size": image_size} if image_size else {}
        self.net = timm.create_model(backbone, pretrained=checkpoint is None, num_classes=0, **kwargs)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            state = state.get("state_dict", state.get("model", state))
            state = {k.replace("module.", "").replace("base_encoder.", ""): v for k, v in state.items()}
            missing, unexpected = self.net.load_state_dict(state, strict=False)
            if any(not k.startswith(("head", "fc_norm")) for k in missing):
                raise RuntimeError(f"backbone weights missing: {missing[:8]}")
        self.backbone_params = sum(p.numel() for p in self.net.parameters())
        for p in self.net.parameters():
            p.requires_grad_(False)
        adapters = []
        if hasattr(self.net, "blocks"):                                  # isotropic ViT
            adapters += _wrap(self.net.blocks, self.net.embed_dim, rank)
        elif hasattr(self.net, "layers"):                                # Swin (NHWC)
            for stage in self.net.layers:
                adapters += _wrap(stage.blocks, stage.blocks[0].dim, rank)
        elif hasattr(self.net, "stages"):                                # ConvNeXt (NCHW)
            for stage in self.net.stages:
                dim = stage.blocks[0].conv_dw.in_channels
                adapters += _wrap(stage.blocks, dim, rank, channels_first=True)
        else:
            raise ValueError(f"unsupported backbone {backbone}")
        self.adapters = nn.ModuleList(adapters)
        self.head = nn.Linear(self.net.num_features, num_classes)
        self.net.eval()

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        return self

    def forward(self, x):
        return self.head(self.net(x))

    def regularizers(self):
        orth = sum(a.orth_penalty() for a in self.adapters)
        depth = sum(a.gamma.abs().sum() for a in self.adapters if "nogamma" not in a.flags) + 0.0 * orth
        return orth, depth

    def adapter_params(self):
        return sum(p.numel() for p in self.adapters.parameters())
