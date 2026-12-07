import torch, timm
from urt.model import AdaptedModel
torch.manual_seed(0); torch.set_num_threads(4)
x = torch.randn(2, 3, 224, 224)
for name in ["vit_base_patch16_224.orig_in21k", "vit_base_patch16_224.mae", "swin_base_patch4_window7_224.ms_in22k"]:
    ref = timm.create_model(name, pretrained=True, num_classes=0).eval()
    m = AdaptedModel(name, 10).eval()
    with torch.no_grad():
        d0 = (m.net(x) - ref(x)).abs().max().item()
        for a in m.adapters: a.gamma.fill_(0.1)
        d1 = (m.net(x) - ref(x)).abs().max().item()
    orth, depth = m.regularizers()
    L = len(m.adapters)
    print(name, "layers", L, "adapter_params", m.adapter_params(), "pct %.3f" % (100*m.adapter_params()/m.backbone_params),
          "identity_diff", d0, "gamma0.1_diff %.3f" % d1, "orth %.2e" % orth.item(), "depth %.2f" % depth.item())
m = AdaptedModel("vit_base_patch16_224.orig_in21k", 10)
print("formula L(3dr+r+1) =", 12*(3*768*16+16+1), "trainable", sorted({n.split('.')[0] for n,p in m.named_parameters() if p.requires_grad}))
