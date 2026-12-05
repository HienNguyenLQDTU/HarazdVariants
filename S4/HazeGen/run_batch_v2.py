"""Batch haze generation with the HazeGen stage-1 model.

Walks --src recursively, writes PNG results into --dst keeping the relative
folder layout, skips images that already exist (resumable), and can be split
into shards to run on several GPUs / processes.

Example:
  python run_batch.py --config configs/inference/stage1.yaml \
      --src ../data/VOC/images --dst ../out/hazegen --shard 0 --num_shards 1 --fp16
"""
import os
import time
import cv2
import copy
import torch
import torchvision
from tqdm import tqdm
from omegaconf import OmegaConf
from argparse import ArgumentParser
from diffbir.sampler import SpacedSampler
from diffbir.model import ControlLDM, Diffusion
from diffbir.pipeline import pad_to_multiples_of
from diffbir.utils.common import instantiate_from_config
from torchvision.transforms import ToTensor, Resize, InterpolationMode

EXTS = (".jpg", ".jpeg", ".png")
PROMPT = "hazy, foggy, misty, obscure, smoggy."


def list_images(src):
    files = []
    for root, _, names in os.walk(src):
        for n in names:
            if n.lower().endswith(EXTS):
                files.append(os.path.relpath(os.path.join(root, n), src))
    return sorted(files)


@torch.no_grad()
def main(args):
    device = torch.device("cuda:0")
    cfg = OmegaConf.load(args.config)

    cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)
    sd = torch.load(cfg.inference.sd_path, map_location="cpu")["state_dict"]
    cldm.load_pretrained_sd(sd)
    del sd
    cldm.load_controlnet_from_ckpt(torch.load(cfg.inference.controlnet_path, map_location="cpu"))
    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)
    cldm.eval()
    if args.fp16:
        cldm.half()  # fp16 weights: fp32 does not fit in 8 GB
    cldm.to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)
    rescaler = Resize(512, interpolation=InterpolationMode.BICUBIC, antialias=True)

    if args.list:
        with open(args.list) as fh:
            all_files = sorted(l.strip() for l in fh if l.strip())
    else:
        all_files = list_images(args.src)
    files = all_files[args.shard::args.num_shards]
    if args.limit:
        files = files[: args.limit]
    todo = [f for f in files if not os.path.exists(os.path.join(args.dst, os.path.splitext(f)[0] + ".png"))]
    print(f"shard {args.shard}/{args.num_shards}: {len(files)} images, {len(todo)} to do", flush=True)

    def process(rel):
        out_path = os.path.join(args.dst, os.path.splitext(rel)[0] + ".png")
        image = cv2.imread(os.path.join(args.src, rel))
        if image is None:
            raise ValueError("unreadable source image")
        image = ToTensor()(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        _, _, h, w = image.shape
        if h < 512 or w < 512:
            sc = min(512 / min(h, w), 1024 / max(h, w))  # cap long side: wide thin images OOM on 8 GB
            image = Resize((max(64, round(h * sc)), max(64, round(w * sc))), interpolation=InterpolationMode.BICUBIC, antialias=True)(image)
        _, _, h_, w_ = image.shape
        image = pad_to_multiples_of(image, multiple=64).to(device)
        if args.fp16:
            image = image.half()

        with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
            cond = cldm.prepare_condition(image, [args.prompt])
            uncond = {
                "c_img": torch.zeros_like(cond["c_img"]),
                "c_txt": copy.deepcopy(cond["c_txt"]),
            }
            z = sampler.sample(
                model=cldm, device=device, steps=args.steps,
                x_size=cond["c_img"].shape, cond=cond, uncond=uncond,
                cfg_scale=(args.w if args.w is not None else cfg.inference.w), progress=False,
            )
            result = (cldm.vae_decode(z) + 1) / 2
        result = result.float()[:, :, :h_, :w_].clip(0.0, 1.0)
        if not torch.isfinite(result).all():
            raise ValueError("non-finite output")
        result = Resize((h, w), interpolation=InterpolationMode.BICUBIC, antialias=True)(result)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + ".tmp.png"
        torchvision.utils.save_image(result.squeeze(0), tmp)
        os.replace(tmp, out_path)  # atomic, so a killed run never leaves half files

    failed_log = args.failed_log or os.path.join(os.path.dirname(os.path.abspath(args.dst)), "failed.txt")
    for rel in tqdm(todo):
        for attempt in (1, 2, 3):
            try:
                process(rel)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"OOM on {rel} (attempt {attempt}), retrying", flush=True)
                time.sleep(10)
            except Exception as e:  # bad image etc.: record and move on
                print(f"FAILED {rel}: {e!r}", flush=True)
                torch.cuda.empty_cache()
                break
        if not os.path.exists(os.path.join(args.dst, os.path.splitext(rel)[0] + ".png")):
            with open(failed_log, "a") as fh:
                fh.write(rel + "\n")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--list", default="", help="text file of paths relative to --src")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="0 = all")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--failed_log", default="")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--w", type=float, default=None)
    main(p.parse_args())
