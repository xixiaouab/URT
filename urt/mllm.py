"""Vision-tower adaptation of a frozen multimodal LLM (Qwen3-VL-8B / Qwen2.5-VL-7B / Qwen2-VL-7B, InternVL3.5-8B / InternVL3-8B / InternVL2-8B).
The language model and the projector stay frozen; pre-block adapters are inserted in every vision block and trained with
the answer-token language-modelling loss on a mix of TextVQA-train, DocVQA-train and COCO object-presence questions
(data/mllm/mix, POPE images excluded). One image per GPU step; gradients are averaged over GPUs.
Evaluation: POPE (F1), HallusionBench (aAcc / fAcc, yes-no string match), TextVQA val (VQA accuracy), DocVQA val (ANLS),
MMStar (accuracy), plus the held-out part of the training mix used for model selection.
  python -m torch.distributed.run --nproc_per_node=8 -m urt.mllm --model qwen --out DIR --rank 16 --lr 1e-4 --eval held
  ... --rank 0 --eval pope hallusion textvqa docvqa mmstar      (zero-shot frozen tower)"""
import argparse, glob, io, json, math, os, pickle, re, sys, time
R = os.environ.get("URT_ROOT", "work"); D = R + "/data/mllm"
import numpy as np, torch, torch.nn as nn
import torch.distributed as dist
from PIL import Image
from .model import TransportAdapter

SUF = "\nAnswer the question using a single word or phrase."
MIX = "mix"                                           # training-mix directory under data/mllm (set by --mix)


class Pre(nn.Module):
    """adapter before a vision block; handles both (batch, tokens, dim) and Qwen's flat (tokens, dim) layout (one image per call)"""
    def __init__(self, block, adapter):
        super().__init__(); self.block, self.adapter = block, adapter

    def forward(self, x, *args, **kwargs):
        h = x if x.ndim == 3 else x[None]
        h = self.adapter(h.float()).to(x.dtype)
        return self.block(h if x.ndim == 3 else h[0], *args, **kwargs)


def insert(blocks, dim, rank):
    ads = nn.ModuleList([TransportAdapter(dim, rank) for _ in blocks])
    for i in range(len(blocks)): blocks[i] = Pre(blocks[i], ads[i])
    return ads


class Qwen:
    NAMES = {"qwen": ("Qwen2-VL-7B-Instruct", "Qwen2VLForConditionalGeneration"), "qwen25": ("Qwen2.5-VL-7B-Instruct", "Qwen2_5_VLForConditionalGeneration"),
             "qwen3": ("Qwen3-VL-8B-Instruct", "Qwen3VLForConditionalGeneration")}

    def __init__(self, rank, name="qwen"):
        import transformers
        from transformers import AutoProcessor
        path = D + "/" + self.NAMES[name][0]
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = getattr(transformers, self.NAMES[name][1]).from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
        self.model.requires_grad_(False)
        vis = self.model.visual if hasattr(self.model, "visual") else self.model.model.visual
        self.tower_params = sum(p.numel() for p in vis.parameters())
        dim = getattr(vis.config, "embed_dim", None) or vis.config.hidden_size
        self.unit = (vis.config.patch_size * vis.config.spatial_merge_size) ** 2          # pixels per visual token fed to the LLM
        self.adapters = insert(vis.blocks, dim, rank).cuda() if rank else None

    def inputs(self, image, q, a, hires):
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": q}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
        tail = (a + "<|im_end|>") if a is not None else ""
        kw = {}
        if image is not None:                           # same visual-token budget for every Qwen generation: 256..1280 tokens (2560 for documents)
            lo, hi = 256 * self.unit, (2560 if hires else 1280) * self.unit; ip = self.proc.image_processor
            ip.min_pixels, ip.max_pixels, ip.size = lo, hi, {"shortest_edge": lo, "longest_edge": hi}
            kw = {"images": [image]}
        x = self.proc(text=[text + tail], return_tensors="pt", **kw).to("cuda")
        if a is None: return x, None
        n = len(self.proc.tokenizer(tail, add_special_tokens=False).input_ids)
        lab = x["input_ids"].clone(); lab[:, :-n] = -100
        return x, lab

    def loss(self, image, q, a, hires):
        x, lab = self.inputs(image, q, a, hires)
        return self.model(**x, labels=lab).loss

    @torch.no_grad()
    def answer(self, image, q, hires, n=32):
        x, _ = self.inputs(image, q, None, hires)
        o = self.model.generate(**x, max_new_tokens=n, do_sample=False)
        return self.proc.tokenizer.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class Intern:
    NAMES = {"intern": "InternVL2-8B", "intern3": "InternVL3-8B", "intern35": "InternVL3_5-8B"}

    def __init__(self, rank, name="intern"):
        from transformers import AutoModel, AutoTokenizer
        path = D + "/" + self.NAMES[name]
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True).cuda().eval()
        self.model.requires_grad_(False)
        from transformers import GenerationMixin
        cls = type(self.model.language_model)
        if not issubclass(cls, GenerationMixin): cls.__bases__ = cls.__bases__ + (GenerationMixin,)   # newer transformers no longer add generate() to PreTrainedModel
        vis = self.model.vision_model
        self.tower_params = sum(p.numel() for p in vis.parameters())
        self.adapters = insert(vis.encoder.layers, vis.config.hidden_size, rank).cuda() if rank else None
        self.mod = sys.modules[type(self.model).__module__]
        self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def tiles(self, im, max_num):
        """InternVL dynamic tiling: closest aspect-ratio grid of 448px tiles (up to max_num) plus a thumbnail."""
        w, h = im.size; ar = w / h
        grids = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if 1 <= i * j <= max_num}, key=lambda g: g[0] * g[1])
        best, diff = (1, 1), float("inf")
        for g in grids:
            d = abs(ar - g[0] / g[1])
            if d < diff: best, diff = g, d
            elif d == diff and w * h > 0.5 * 448 * 448 * g[0] * g[1]: best = g
        big = im.resize((448 * best[0], 448 * best[1]), Image.BICUBIC)
        out = [big.crop((448 * (k % best[0]), 448 * (k // best[0]), 448 * (k % best[0] + 1), 448 * (k // best[0] + 1))) for k in range(best[0] * best[1])]
        if len(out) > 1: out.append(im.resize((448, 448), Image.BICUBIC))
        x = torch.from_numpy(np.stack([np.asarray(t, dtype=np.float32) / 255 for t in out])).permute(0, 3, 1, 2)
        return ((x - self.mean) / self.std).to("cuda", torch.bfloat16)

    def inputs(self, image, q, a, hires):
        t = self.mod.get_conv_template(self.model.template); t.system_message = getattr(self.model, "system_message", None) or t.system_message
        t.append_message(t.roles[0], ("<image>\n" + q) if image is not None else q); t.append_message(t.roles[1], None)
        query = t.get_prompt(); pv = None
        if image is not None:
            pv = self.tiles(image, 12 if hires else 6)
            query = query.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (self.model.num_image_token * len(pv)) + "</img>", 1)
        tail = (a + t.sep.strip()) if a is not None else ""
        x = self.tok(query + tail, return_tensors="pt").to("cuda"); lab = None
        if a is not None:
            n = len(self.tok(query).input_ids); lab = x["input_ids"].clone(); lab[:, :n] = -100
        return x, pv, lab, t.sep.strip()

    def loss(self, image, q, a, hires):
        x, pv, lab, _ = self.inputs(image, q, a, hires)
        if pv is None: return self.model.language_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"], labels=lab).loss
        flags = torch.ones(len(pv), 1, dtype=torch.long, device="cuda")
        return self.model(pixel_values=pv, input_ids=x["input_ids"], attention_mask=x["attention_mask"], image_flags=flags, labels=lab).loss

    @torch.no_grad()
    def answer(self, image, q, hires, n=32):
        x, pv, _, sep = self.inputs(image, q, None, hires)
        lm = self.model.language_model; embed = lm.get_input_embeddings(); cur = embed(x["input_ids"])
        if pv is not None:                              # same splice as the model's own generate(): image features replace <IMG_CONTEXT> slots
            v = self.model.extract_feature(pv).reshape(-1, cur.shape[-1]).to(cur.dtype)
            cur = cur.clone(); cur[0, x["input_ids"][0] == self.model.img_context_token_id] = v
        stop, out, past = {self.tok.convert_tokens_to_ids(sep), self.tok.eos_token_id}, [], None
        for _ in range(n):                              # plain greedy decoding (the bundled generate() is incompatible with this transformers version)
            o = lm(inputs_embeds=cur, past_key_values=past, use_cache=True)
            t = int(o.logits[0, -1].float().argmax())
            if t in stop: break
            out.append(t); past = o.past_key_values; cur = embed(torch.tensor([[t]], device="cuda"))
        return self.tok.decode(out, skip_special_tokens=True).strip()


# ---------------------------------------------------------------- benchmarks
def table(pattern, cols=None):
    import pyarrow.parquet as pq
    return [r for f in sorted(glob.glob(f"{D}/{pattern}", recursive=True)) for r in pq.read_table(f, columns=cols).to_pylist()]


def bench(name):
    """-> list of dicts: image (bytes or None), q, hires, meta"""
    if name == "held": return [dict(r, hires=r["src"] == "docvqa", meta={"src": r["src"], "answers": r["answers"]}) for r in pickle.load(open(D + "/" + MIX + "/held.pkl", "rb"))]
    if name == "pope": return [{"image": r["image"]["bytes"], "q": r["question"] + SUF, "hires": False, "meta": {"cat": r["category"], "gt": r["answer"].strip().lower()}} for r in table("POPE/Full/*.parquet")]
    if name == "hallusion":
        return [{"image": r["image"]["bytes"] if isinstance(r["image"], dict) else None, "q": r["question"] + "\nPlease answer yes or no.", "hires": False,
                 "meta": {"gt": r["gt_answer"], "fig": "|".join([r["category"], r["subcategory"], r["set_id"], r["figure_id"]])}} for r in table("HallusionBench/data/*.parquet")]
    if name == "textvqa": return [{"image": r["image"]["bytes"], "q": r["question"].capitalize() + SUF, "hires": False, "meta": {"answers": r["answers"]}} for r in table("textvqa/data/validation-*", ["question", "answers", "image"])]
    if name == "docvqa": return [{"image": r["image"]["bytes"], "q": r["question"] + SUF, "hires": True, "meta": {"answers": r["answers"]}} for r in table("DocVQA/DocVQA/validation-*", ["question", "answers", "image"])]
    if name == "mmstar": return [{"image": r["image"], "q": r["question"] + "\nAnswer with the option's letter from the given choices directly.", "hires": False, "meta": {"gt": r["answer"], "cat": r["category"]}} for r in table("MMStar/mmstar.parquet")]
    if name == "mme": return [{"image": r["image"]["bytes"], "q": r["question"], "hires": False, "meta": {"gt": r["answer"].strip().lower(), "cat": r["category"], "id": r["question_id"]}} for r in table("MME/data/*.parquet")]
    if name == "infovqa": return [{"image": r["image"]["bytes"], "q": r["question"] + SUF, "hires": True, "meta": {"answers": r["answers"]}} for r in table("DocVQA/InfographicVQA/validation-*", ["question", "answers", "image"])]
    if name == "chartqa": return [{"image": r["image"]["bytes"], "q": r["question"] + SUF, "hires": False, "meta": {"answers": [r["answer"]], "cat": r["type"]}} for r in table("ChartQA/**/*.parquet")]
    if name == "ocrbench": return [{"image": r["image"]["bytes"], "q": r["question"], "hires": False, "meta": {"answers": list(r["answer"]), "cat": r["question_type"]}} for r in table("OCRBench/**/*.parquet")]
    if name == "aokvqa":                               # official validation split, same prompt format as the training questions, options shuffled with a fixed seed
        import random; rng = random.Random(7); out = []
        for r in table("A-OKVQA/data/validation-*", ["question", "choices", "correct_choice_idx", "image"]):
            order = list(range(len(r["choices"]))); rng.shuffle(order)
            out.append({"image": r["image"]["bytes"], "q": r["question"] + "\n" + "\n".join(f"{'ABCD'[k]}. {r['choices'][j]}" for k, j in enumerate(order)) + "\nAnswer with the option's letter from the given choices directly.",
                        "hires": False, "meta": {"gt": "ABCD"[order.index(r["correct_choice_idx"])]}})
        return out
    if name == "entropy": return bench("pope")[::18]   # 500 POPE questions; the "prediction" is the last-layer vision attention entropy of that image
    raise ValueError(name)


ENT = []
def attach(m):
    """Record H(T_L): mean Shannon entropy (nats) of the last vision block's attention rows, over heads and query tokens."""
    @torch.no_grad()
    def hook(mod, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        if hasattr(mod, "q_norm") or x.dim() == 3:      # InternViT: (tiles, N, C)
            B, N, C = x.shape; q, k, _ = mod.qkv(x).reshape(B, N, 3, mod.num_heads, C // mod.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
            if getattr(mod, "qk_normalization", False):
                q = mod.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B, N, mod.num_heads, -1).transpose(1, 2); k = mod.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B, N, mod.num_heads, -1).transpose(1, 2)
            p = ((q.float() * mod.scale) @ k.float().transpose(-2, -1)).softmax(-1)
            ENT.append(float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean()))
        else:                                           # Qwen3-VL: (N, C) with one segment per image, rotary position embedding on q and k
            fn = sys.modules[type(mod).__module__].apply_rotary_pos_emb_vision
            cu = args[1] if len(args) > 1 else kwargs["cu_seqlens"]; pe = kwargs.get("position_embeddings", args[3] if len(args) > 3 else None)
            q, k, _ = mod.qkv(x).reshape(x.shape[0], 3, mod.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = fn(q, k, pe[0], pe[1]); q, k = q.transpose(0, 1).float(), k.transpose(0, 1).float(); es = []
            for s0, s1 in zip(cu[:-1].tolist(), cu[1:].tolist()):
                p = ((q[:, s0:s1] * mod.scaling) @ k[:, s0:s1].transpose(-2, -1)).softmax(-1); es.append(-(p * p.clamp_min(1e-12).log()).sum(-1).mean())
            ENT.append(float(torch.stack(es).mean()))
    vis = m.model.vision_model if hasattr(m.model, "vision_model") else (m.model.visual if hasattr(m.model, "visual") else m.model.model.visual)
    blk = (vis.encoder.layers if hasattr(vis, "encoder") else vis.blocks)[-1]
    getattr(blk, "block", blk).attn.register_forward_pre_hook(hook, with_kwargs=True)


_P = re.compile(r"[^\w\s.]")
def norm(s):
    s = _P.sub("", s.lower().replace("\n", " ").strip()).rstrip(".").strip()
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))

def vqa(pred, answers):
    p, a = norm(pred), [norm(x) for x in answers]
    if len(a) < 2: return float(p in a)
    return float(np.mean([min(1.0, sum(x == p for x in a[:i] + a[i + 1:]) / 3.0) for i in range(len(a))]))

def lev(s, t):
    prev = list(range(len(t) + 1))
    for i, c in enumerate(s, 1):
        cur = [i]
        for j, d in enumerate(t, 1): cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (c != d)))
        prev = cur
    return prev[-1]

def anls(pred, answers):
    p = " ".join(pred.lower().split()); best = 0.0
    for x in answers:
        x = " ".join(x.lower().split()); d = lev(p, x) / max(len(p), len(x), 1); best = max(best, 1 - d if d < 0.5 else 0.0)
    return best

def yes(pred):
    w = re.findall(r"[a-z]+", pred.lower()); return bool(w) and (w[0] == "yes" or ("yes" in w and "no" not in w and "not" not in w))

def f1(rows):
    tp = sum(r["p"] and r["gt"] for r in rows); fp = sum(r["p"] and not r["gt"] for r in rows); fn = sum((not r["p"]) and r["gt"] for r in rows)
    return 100.0 * 2 * tp / max(1, 2 * tp + fp + fn)

def score(name, recs):
    """recs: list of (meta, prediction)"""
    if name == "pope":
        rows = [{"p": yes(p), "gt": m["gt"] == "yes", "cat": m["cat"]} for m, p in recs]
        out = {c: f1([r for r in rows if r["cat"] == c]) for c in ("random", "popular", "adversarial")}; out["avg"] = float(np.mean(list(out.values())))
        out["acc"] = 100.0 * float(np.mean([r["p"] == r["gt"] for r in rows])); out["yes_ratio"] = 100.0 * float(np.mean([r["p"] for r in rows])); return out
    if name == "hallusion":
        ok = [(m["fig"], yes(p) == (m["gt"] == "1")) for m, p in recs]; figs = {}
        for f, c in ok: figs.setdefault(f, []).append(c)
        return {"aAcc": 100.0 * float(np.mean([c for _, c in ok])), "fAcc": 100.0 * float(np.mean([all(v) for v in figs.values()]))}
    if name == "mme":                                  # official MME score per category: accuracy + accuracy+ (both questions of an image right), each in [0, 100]
        cats = {}
        for m, p in recs: cats.setdefault(m["cat"], {}).setdefault(m["id"], []).append(yes(p) == (m["gt"] == "yes"))
        out = {c: 100.0 * float(np.mean([x for v in d.values() for x in v])) + 100.0 * float(np.mean([all(v) for v in d.values()])) for c, d in cats.items()}
        cog = ("commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning")
        out["perception"] = float(sum(v for c, v in out.items() if c not in cog)); out["cognition"] = float(sum(out[c] for c in cog if c in out))
        out["hallucination"] = float(sum(out[c] for c in ("existence", "count", "position", "color"))); return out
    if name == "entropy": return {"H": float(np.mean([float(p) for _, p in recs]))}
    if name == "infovqa": return {"anls": 100.0 * float(np.mean([anls(p, m["answers"]) for m, p in recs]))}
    if name == "aokvqa": return {"acc": 100.0 * float(np.mean([p.strip()[:1].upper() == m["gt"] for m, p in recs]))}
    if name == "chartqa":                              # relaxed accuracy: numbers within 5 %, otherwise case-insensitive exact match
        def ok(p, t):
            p, t = p.strip().rstrip(".").strip(), t.strip()
            def num(x):
                try: return float(x.replace(",", "").rstrip("%").strip())
                except ValueError: return None
            a, b = num(p), num(t)
            return abs(a - b) <= 0.05 * abs(b) if a is not None and b is not None else p.lower() == t.lower()
        out = {c: 100.0 * float(np.mean([ok(p, m["answers"][0]) for m, p in recs if m["cat"] == c])) for c in sorted({m["cat"] for m, _ in recs})}
        out["acc"] = float(np.mean(list(out.values()))); return out
    if name == "ocrbench":                             # official rule: a ground-truth string contained in the prediction (formula questions compare without whitespace)
        def ok(p, m):
            if "Mathematical" in m["cat"]: return any("".join(x.split()) in "".join(p.split()) for x in m["answers"])
            return any(x.lower().strip().replace("\n", " ") in p.lower().strip().replace("\n", " ") for x in m["answers"])
        return {"score": int(sum(ok(p, m) for m, p in recs)), "acc": 100.0 * float(np.mean([ok(p, m) for m, p in recs]))}
    if name == "textvqa": return {"acc": 100.0 * float(np.mean([vqa(p, m["answers"]) for m, p in recs]))}
    if name == "docvqa": return {"anls": 100.0 * float(np.mean([anls(p, m["answers"]) for m, p in recs]))}
    if name == "mmstar":
        def letter(p):
            g = re.search(r"[A-D]", p.strip()[:3].upper()); return g.group(0) if g else ""
        return {"acc": 100.0 * float(np.mean([letter(p) == m["gt"] for m, p in recs]))}
    if name == "held":
        s = {}
        for m, p in recs:
            s.setdefault(m["src"], []).append(vqa(p, m["answers"]) if m["src"] == "textvqa" else anls(p, m["answers"]) if m["src"] == "docvqa"
                                              else float(p.strip()[:1].upper() == m["answers"][0]) if m["src"] == "aokvqa" else float(yes(p) == (m["answers"][0] == "yes")))
        out = {k: 100.0 * float(np.mean(v)) for k, v in s.items()}; out["mean"] = float(np.mean(list(out.values()))); return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["qwen", "qwen25", "qwen3", "intern", "intern3", "intern35"]); p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16, help="0 = frozen tower, no training"); p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--epochs", type=float, default=1.0); p.add_argument("--lam-orth", type=float, default=1e-2); p.add_argument("--lam-depth", type=float, default=1e-3)
    p.add_argument("--eval", nargs="*", default=["held"]); p.add_argument("--mix", default="mix"); p.add_argument("--limit", type=int, default=0); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    global MIX; MIX = a.mix
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    if world > 1:
        try: dist.init_process_group("nccl")
        except Exception as e:
            print("nccl unavailable, using gloo:", e); dist.init_process_group("gloo")
    barrier = (lambda: dist.barrier()) if world > 1 else (lambda: None)
    os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed)
    m = (Qwen if a.model.startswith("qwen") else Intern)(a.rank, a.model)
    last = os.path.join(a.out, "last.pt"); result, t0 = {"args": vars(a), "gpus": world, "tower_params": m.tower_params}, time.time()
    opened = lambda b: Image.open(io.BytesIO(b)).convert("RGB") if b is not None else None
    if a.rank and os.path.exists(last):
        m.adapters.load_state_dict(torch.load(last, map_location="cuda"))
    elif a.rank:
        data = pickle.load(open(f"{D}/{a.mix}/train_{rank % 8}.pkl", "rb"))
        if a.limit: data = data[:a.limit]
        tr = list(m.adapters.parameters())
        decay = [q for n, q in m.adapters.named_parameters() if q.ndim >= 2 and "basis" not in n]; plain = [q for n, q in m.adapters.named_parameters() if not (q.ndim >= 2 and "basis" not in n)]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr)
        total = int(a.epochs * len(data)); warm = max(1, total // 20); log, run, ok = [], 0.0, True
        sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
        order = np.random.RandomState(a.seed + rank).permutation(len(data))
        for step in range(total):
            r = data[order[step % len(data)]]
            for g in opt.param_groups: g["lr"] = a.lr * sched(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                task = m.loss(opened(r["image"]), r["q"], r["a"], r["src"] == "docvqa").float()
            orth = sum(x.orth_penalty() for x in m.adapters); depth = sum(x.gamma.abs().sum() for x in m.adapters)
            opt.zero_grad(set_to_none=True); (task + a.lam_orth * orth + a.lam_depth * depth).backward()
            if world > 1:                              # average adapter gradients over GPUs
                for q in tr:
                    if q.grad is None: q.grad = torch.zeros_like(q)
                    dist.all_reduce(q.grad); q.grad /= world
            torch.nn.utils.clip_grad_norm_(tr, 1.0); opt.step(); run += task.item()
            if not math.isfinite(run): ok = False; break
            if step == 0 and rank == 0: print("first step ok, loss %.4f" % task.item(), flush=True)
            if (step + 1) % 50 == 0:
                if rank == 0:
                    log.append({"iter": step + 1, "loss": run / 50, "seconds": time.time() - t0})
                    open(os.path.join(a.out, "progress.txt"), "a").write("%d %.4f %.0f\n" % (step + 1, run / 50, time.time() - t0))
                run = 0.0
        n_ad = sum(q.numel() for q in tr)
        result.update({"log": log, "finite": ok, "train_seconds": time.time() - t0, "adapter_params": n_ad, "params_pct": 100.0 * n_ad / m.tower_params})
        if rank == 0: torch.save(m.adapters.state_dict(), last)
    if a.rank: result.setdefault("adapter_params", sum(q.numel() for q in m.adapters.parameters())); result.setdefault("params_pct", 100.0 * result["adapter_params"] / m.tower_params)
    if "entropy" in a.eval: attach(m)
    for name in a.eval:
        rows = bench(name); rows = rows[:a.limit] if a.limit else rows; mine = []
        for i in range(rank, len(rows), world):
            r = rows[i]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ans = m.answer(opened(r["image"]), r["q"], r["hires"])
                if name == "entropy": ans = repr(ENT[-1]); ENT.clear()
                mine.append((i, r["meta"], ans))
        json.dump(mine, open(os.path.join(a.out, f"pred_{name}_{rank}.json"), "w")); barrier()
        if rank == 0:
            recs = sorted((x for k in range(world) for x in json.load(open(os.path.join(a.out, f"pred_{name}_{k}.json")))), key=lambda x: x[0])
            result[name] = score(name, [(mm, pp) for _, mm, pp in recs]); result[name]["n"] = len(recs)
            print(name, result[name], "examples", [pp for _, _, pp in recs[:5]], flush=True)
    if rank == 0:
        result["total_seconds"] = time.time() - t0; extra = set(a.eval) <= {"mme", "aokvqa", "chartqa", "ocrbench", "infovqa"}; tag = "eval_entropy" if a.eval == ["entropy"] else "eval_mme" if a.eval == ["mme"] else "eval_extra" if extra else "result" if "held" in a.eval or not a.rank else "eval"
        json.dump(result, open(os.path.join(a.out, tag + ".tmp"), "w")); os.replace(os.path.join(a.out, tag + ".tmp"), os.path.join(a.out, tag + ".json"))
    barrier(); sys.stdout.flush(); os._exit(0)          # some ranks otherwise hang at interpreter shutdown


if __name__ == "__main__":
    main()
