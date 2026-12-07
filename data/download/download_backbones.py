import timm, sys
for name in ["vit_large_patch16_224.orig_in21k", "vit_base_patch14_dinov2.lvd142m", "vit_large_patch14_dinov2.lvd142m",
             "convnext_base.fb_in22k", "vit_giant_patch14_dinov2.lvd142m"]:
    try:
        m = timm.create_model(name, pretrained=True, num_classes=0)
        print("OK", name, sum(p.numel() for p in m.parameters()), flush=True)
    except Exception as e:
        print("FAIL", name, repr(e)[:200], flush=True)
