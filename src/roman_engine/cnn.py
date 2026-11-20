"""Phase 1b: self-supervised CNN embedding (contrastive, SimCLR-style).

    roman-train --store store --band H158 --epochs 60

Positives are two views of one object: either two augmentations of the same stamp, or a stamp
and a repeat observation of the same sky position from another exposure. Augmentations target
the nuisances the PCA baseline could not remove:

- S/N degradation: signal scaled down by f, noise topped back up to unit variance, so the same
  object at different depths must map together (the PCA embedding tracked S/N at r = 0.9)
- 90-degree rotations and flips (exact: no interpolation smoothing of the noise texture)
- +/-1 px shifts
- neighbour pixels replaced with noise, as in the PCA preprocessing

With ``--scales 1 2`` each view also carries the 2x-wider binned stamp (``roman-widestamps``) as
a second channel, so objects larger than the stamp are seen whole. Every augmentation is
applied identically to all channels.

Training excludes the held-out sky region (``splits.holdout_mask``); embeddings are produced for
every object.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import torch
import torch.nn.functional as F
from torch import nn

from roman_engine.embed import SOFTENING, aperture, embeddings_dir, write_embeddings
from roman_engine.groups import REPEAT_RADIUS_ARCSEC, repeat_partners
from roman_engine.power import keep_awake
from roman_engine.splits import HOLDOUT_FRACTION, holdout_mask
from roman_engine.store import Store

EMBED_BATCH = 2048
PROGRESS_STEPS = (10, 50, 100, 300)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 60
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    temperature: float = 0.1
    p_repeat: float = 0.5
    min_snr_after_degrade: float = 10.0
    max_degrade: float = 10.0
    max_shift_px: int = 1
    repeat_radius_arcsec: float = REPEAT_RADIUS_ARCSEC
    p_depth_mismatch: float = 0.0
    """Fraction of positive pairs forced to opposite depth extremes: one view at full S/N, the
    other degraded by its maximum factor. Independent draws mostly give similar depths.
    Off by default: at 0.5, 2x-degraded galaxies found themselves in 10-NN 59% of the time vs
    95% without it (5x: 36% vs 31%), though injected trails/arcs ranked higher."""
    adv_weight: float = 0.0
    """Gradient-reversal strength for the depth adversary (0 disables it). The adversary predicts
    log f, the degradation factor, from the embedding; the encoder is trained to defeat it.
    Off by default: at weight 1 the encoder fooled the head (mse/var 0.99) yet 2x-degraded
    galaxies found themselves in 10-NN 49% of the time vs 95% without it."""
    adv_min_snr: float = 100.0
    """Only objects bright enough to take the full degradation range feed the adversary, so f is
    independent of the object and hiding it cannot remove intrinsic brightness-linked traits."""
    adv_warmup_epochs: int = 2
    scales: tuple[int, ...] = (1,)
    """Input channels: the stamp (1) and any wider binned views (``roman-widestamps``)."""
    embed_dim: int = 256
    proj_dim: int = 128
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip: nn.Module = (
            nn.Identity()
            if stride == 1 and cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.skip(x))


class Encoder(nn.Module):
    """64x64 -> ``dim``. A full-resolution stem conv, then four stride-2 residual stages
    (32, 16, 8, 4 px) and a global average pool. Halving before stage 1 is 4x faster than a
    full-resolution stage 1 (187 vs 736 ms per 1024-stamp step with channels_last)."""

    def __init__(self, dim: int, channels: int = 1) -> None:
        super().__init__()
        widths = (32, 64, 128, dim)
        layers: list[nn.Module] = [
            nn.Conv2d(channels, widths[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(),
        ]
        prev = widths[0]
        for w in widths:
            layers += [Block(prev, w, 2), Block(w, w, 1)]
            prev = w
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean(dim=(2, 3))


def projector(dim: int, out: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, out))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(sim, target)


def stretch(s: torch.Tensor, ap: torch.Tensor) -> torch.Tensor:
    """(B, C, s, s) noise-unit pixels -> (B, C, s, s) network input."""
    return (torch.asinh(s / SOFTENING) * ap).contiguous(memory_format=torch.channels_last)


class Sharded:
    """Row gathers across a store's memory-mapped shards, without loading them. Mapped pages
    are file-backed, so they don't count against the commit limit: a 3.8 GB in-RAM copy of the
    stamps had the trainer committing ~9.6 GB, enough to trip low-memory process reaping."""

    def __init__(self, shards: list[np.ndarray]) -> None:
        self.shards = shards
        self.starts = np.cumsum([0] + [len(s) for s in shards])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def take(self, rows: np.ndarray) -> np.ndarray:
        shard = np.searchsorted(self.starts, rows, side="right") - 1
        out = np.empty((len(rows), *self.shards[0].shape[1:]), dtype=self.shards[0].dtype)
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.shards[s][rows[sel] - self.starts[s]]
        return out


class Views:
    """Stamps and bit-packed neighbour masks stay memory-mapped on disk; each batch is gathered,
    moved to the GPU, unpacked and augmented there. (Holding ~480k stamps plus unpacked masks
    on the GPU would need ~6 GB of the 8 available.)"""

    def __init__(
        self,
        stamps: list[Sharded],
        packed_masks: list[Sharded],
        snr: torch.Tensor,
        cfg: TrainConfig,
        gen: torch.Generator,
        device: torch.device,
    ) -> None:
        self.stamps, self.packed, self.snr, self.cfg, self.gen = (
            stamps,
            packed_masks,
            snr,
            cfg,
            gen,
        )
        self.device = device
        self.size = stamps[0].shards[0].shape[-1]
        self.ap = torch.from_numpy(aperture(self.size)).to(device)
        # np.packbits is big-endian within a byte: the first pixel is the most significant bit.
        self.bits = (2 ** torch.arange(7, -1, -1, device=device)).to(torch.uint8)

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def _randn_like(self, x: torch.Tensor) -> torch.Tensor:
        return torch.randn(x.shape, generator=self.gen, device=x.device)

    def max_degrade(self, idx: torch.Tensor) -> torch.Tensor:
        """Largest factor that keeps S/N >= min_snr_after_degrade (at least 1)."""
        cfg = self.cfg
        return (self.snr[idx] / cfg.min_snr_after_degrade).clamp(1.0, cfg.max_degrade)

    def sample_degrade(self, idx: torch.Tensor) -> torch.Tensor:
        """Log-uniform degradation factors in [1, max_degrade]."""
        return torch.exp(self.rand(len(idx)) * torch.log(self.max_degrade(idx)))

    def __call__(self, idx: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Augmented views of stamps ``idx``, each degraded by its factor ``f``."""
        cfg = self.cfg
        host_idx = idx.cpu().numpy()
        n, size = len(idx), self.size
        s = torch.stack(
            [torch.from_numpy(st.take(host_idx)).to(self.device) for st in self.stamps], dim=1
        ).float()
        packed = torch.stack(
            [torch.from_numpy(pk.take(host_idx)).to(self.device) for pk in self.packed], dim=1
        )
        masks = ((packed[..., None] & self.bits) != 0).reshape(n, len(self.stamps), size, size)
        s = torch.where(masks, self._randn_like(s), s)

        f = f[:, None, None, None]
        s = s / f + torch.sqrt(1.0 - 1.0 / f**2) * self._randn_like(s)

        # The 8 elements of the dihedral group D4 = {transpose?} x {flip x?} x {flip y?}.
        for op in (lambda t: t.transpose(-1, -2), lambda t: t.flip(-1), lambda t: t.flip(-2)):
            s = torch.where(self.rand(n)[:, None, None, None] < 0.5, op(s), s)

        # Per-sample cyclic shift by up to max_shift_px (same for every channel), as one gather.
        n_shift = 2 * cfg.max_shift_px + 1
        shift = (self.rand(n, 2) * n_shift).long() - cfg.max_shift_px
        ar = torch.arange(size, device=s.device)
        rows = (ar[None, :, None] - shift[:, 0, None, None]) % size
        cols = (ar[None, None, :] - shift[:, 1, None, None]) % size
        b = torch.arange(n, device=s.device)[:, None, None, None]
        c = torch.arange(s.shape[1], device=s.device)[None, :, None, None]
        s = s[b, c, rows[:, None], cols[:, None]]
        return stretch(s, self.ap)


def pair_degrade(
    views: Views, idx: torch.Tensor, idx2: torch.Tensor, p_mismatch: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Degradation factors for the two views of each positive pair. With probability
    ``p_mismatch`` the pair is forced apart: one view at f = 1, the other at the largest
    factor both stamps allow, in random order."""
    f1, f2 = views.sample_degrade(idx), views.sample_degrade(idx2)
    hi = torch.minimum(views.max_degrade(idx), views.max_degrade(idx2))
    mismatch = views.rand(len(idx)) < p_mismatch
    swap = views.rand(len(idx)) < 0.5
    one = torch.ones_like(hi)
    f1 = torch.where(mismatch, torch.where(swap, hi, one), f1)
    f2 = torch.where(mismatch, torch.where(swap, one, hi), f2)
    return f1, f2


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: float) -> torch.Tensor:  # noqa: ANN401
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:  # noqa: ANN401
        return -ctx.weight * grad, None


def grad_reverse(x: torch.Tensor, weight: float) -> torch.Tensor:
    """Identity forward; gradient multiplied by -weight backward (Ganin & Lempitsky 2015)."""
    return _GradReverse.apply(x, weight)


def depth_adversary(dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 1))


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


@torch.no_grad()
def embed_stamps(
    encoder: Encoder,
    stamps: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
) -> np.ndarray:
    """Un-augmented (n, channels, size, size) stamps and masks -> unit-norm float32 vectors."""
    encoder.eval()
    ap = torch.from_numpy(aperture(stamps.shape[-1])).to(device)
    out = []
    for i in range(0, len(stamps), EMBED_BATCH):
        s = stamps[i : i + EMBED_BATCH].astype(np.float32)
        m = masks[i : i + EMBED_BATCH]
        s = np.where(m, rng.standard_normal(s.shape, dtype=np.float32), s)
        x = stretch(torch.from_numpy(s).to(device), ap)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            v = encoder(x)
        out.append(F.normalize(v.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def embed_all(
    store: Store, band: str, scales: tuple[int, ...], encoder: Encoder, device: torch.device
) -> np.ndarray:
    """Every stamp of ``band``, in stamp order, one shard at a time."""
    rng = np.random.default_rng(0)
    stamps = zip(*(store.stamp_shards(band, sc) for sc in scales), strict=True)
    masks = zip(*(store.mask_shards(band, sc) for sc in scales), strict=True)
    out = []
    for s, p in zip(stamps, masks, strict=True):
        s_all = np.stack([np.asarray(x) for x in s], axis=1)
        m_all = np.stack([store.unpack_masks(np.asarray(x)) for x in p], axis=1)
        out.append(embed_stamps(encoder, s_all, m_all, rng, device))
    return np.concatenate(out)


def checkpoint_path(store: Store, model: str) -> Path:
    return store.root / "models" / f"{model}.pt"


def load_encoder(store: Store, model: str, device: torch.device) -> Encoder:
    meta = store.manifest["models"][model]
    channels = len(meta.get("train", {}).get("scales", (1,)))
    encoder = Encoder(int(meta["dim"]), channels).to(device, memory_format=torch.channels_last)
    state = torch.load(checkpoint_path(store, model), map_location=device, weights_only=True)
    encoder.load_state_dict(state)
    return encoder


def parse_args() -> argparse.Namespace:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=Path("store"))
    p.add_argument("--band", default="H158")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch", type=int, default=d.batch)
    p.add_argument("--p-repeat", type=float, default=d.p_repeat)
    p.add_argument("--max-degrade", type=float, default=d.max_degrade)
    p.add_argument("--p-depth-mismatch", type=float, default=d.p_depth_mismatch)
    p.add_argument("--adv-weight", type=float, default=d.adv_weight)
    p.add_argument("--scales", type=int, nargs="+", default=list(d.scales))
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--name", help="model name (default cnn<dim>-<band>)")
    return p.parse_args()


@keep_awake
def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        epochs=args.epochs,
        batch=args.batch,
        p_repeat=args.p_repeat,
        max_degrade=args.max_degrade,
        p_depth_mismatch=args.p_depth_mismatch,
        adv_weight=args.adv_weight,
        scales=tuple(args.scales),
        seed=args.seed,
    )
    model = args.name or f"cnn{cfg.embed_dim}-{args.band}"
    device = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    store = Store.open(args.store)
    objs = store.objects(
        ["band", "ra", "dec", "exposure", "snr_auto", "stamp_shard", "stamp_index"]
    )
    objs = objs.filter(pc.equal(objs["band"], args.band))
    loc = objs["stamp_shard"].to_numpy().astype(np.int64) * store.manifest["shard_records"]
    loc += objs["stamp_index"].to_numpy()
    if not np.array_equal(loc, np.arange(len(loc))):
        raise ValueError("objects sorted by det_id are not in stamp order for this band")

    ra, dec = objs["ra"].to_numpy(), objs["dec"].to_numpy()
    exposure = np.unique(
        objs["exposure"].combine_chunks().cast("string").to_numpy(False), return_inverse=True
    )[1]
    held = holdout_mask(dec)
    partner = repeat_partners(ra, dec, exposure, cfg.repeat_radius_arcsec)
    partner[held] = -1
    partner[(partner >= 0) & held[np.maximum(partner, 0)]] = -1
    train_idx = np.flatnonzero(~held)
    print(
        f"{model}: {len(train_idx)} training stamps ({held.sum()} held out), "
        f"{(partner[train_idx] >= 0).mean():.0%} with a repeat partner"
    )

    if cfg.scales[0] != 1:
        raise ValueError("--scales must start with 1 (the stamp itself)")
    stamps = [Sharded(list(store.stamp_shards(args.band, sc))) for sc in cfg.scales]
    packed = [Sharded(list(store.mask_shards(args.band, sc))) for sc in cfg.scales]
    snr = torch.from_numpy(objs["snr_auto"].to_numpy().astype(np.float32)).to(device)
    partner_t = torch.from_numpy(partner).to(device)
    views = Views(stamps, packed, snr, cfg, gen, device)

    encoder = Encoder(cfg.embed_dim, len(cfg.scales))
    encoder = encoder.to(device, memory_format=torch.channels_last)
    head = projector(cfg.embed_dim, cfg.proj_dim).to(device)
    adversary = depth_adversary(cfg.embed_dim).to(device)
    params = [*encoder.parameters(), *head.parameters(), *adversary.parameters()]
    bright = snr >= cfg.adv_min_snr
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_idx) // cfg.batch
    total = cfg.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, total, cfg.warmup_epochs * steps_per_epoch)
    )

    train_t = torch.from_numpy(train_idx).to(device)
    t0 = time.perf_counter()
    loss_value = float("nan")
    adv_ramp = max(cfg.adv_warmup_epochs * steps_per_epoch, 1)
    for epoch in range(cfg.epochs):
        encoder.train()
        head.train()
        adversary.train()
        order = train_t[torch.randperm(len(train_t), generator=gen, device=device)]
        losses, adv_losses, adv_vars = [], [], []
        for b in range(steps_per_epoch):
            idx = order[b * cfg.batch : (b + 1) * cfg.batch]
            p = partner_t[idx]
            use_partner = (p >= 0) & (views.rand(len(idx)) < cfg.p_repeat)
            idx2 = torch.where(use_partner, p, idx)
            f1, f2 = pair_degrade(views, idx, idx2, cfg.p_depth_mismatch)
            x = torch.cat([views(idx, f1), views(idx2, f2)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = encoder(x)
                z = head(h)
            contrastive = nt_xent(z[: len(idx)], z[len(idx) :], cfg.temperature)
            loss = contrastive
            sel = torch.cat([bright[idx], bright[idx2]])

            if cfg.adv_weight > 0 and int(sel.sum()) >= 2:
                # The adversary learns to predict log f; reversed gradients push the encoder
                # to make that impossible. Ramped in so early features form first.
                weight = cfg.adv_weight * min(1.0, (epoch * steps_per_epoch + b) / adv_ramp)
                target = torch.log(torch.cat([f1, f2]))[sel]
                pred = adversary(grad_reverse(h.float()[sel], weight)).squeeze(1)
                adv_loss = F.mse_loss(pred, target)
                loss = loss + adv_loss
                adv_losses.append(adv_loss.detach())
                adv_vars.append(target.var().detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(contrastive.detach())
            if epoch == 0 and b in PROGRESS_STEPS:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                print(
                    f"    step {b}/{steps_per_epoch}: {elapsed:.0f} s, "
                    f"epoch ETA {elapsed / b * steps_per_epoch:.0f} s"
                )
        loss_value = float(torch.stack(losses).mean())
        adv = ""
        if adv_losses:
            # ~1 means the adversary does no better than guessing the mean: depth is hidden.
            ratio = float(torch.stack(adv_losses).mean() / torch.stack(adv_vars).mean())
            adv = f"  depth adversary mse/var {ratio:.2f}"
        print(
            f"  epoch {epoch + 1:3d}/{cfg.epochs}  loss {loss_value:.4f}{adv}  "
            f"[{time.perf_counter() - t0:.0f} s]"
        )

    ckpt = checkpoint_path(store, model)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.state_dict(), ckpt)

    vectors = embed_all(store, args.band, cfg.scales, encoder, device)
    out = embeddings_dir(store, model)
    out.mkdir(parents=True, exist_ok=True)
    write_embeddings(out / "part-00000.parquet", objs["det_id"].to_numpy(), vectors)
    store.set_model(
        model,
        {
            "kind": "cnn",
            "band": args.band,
            "dim": cfg.embed_dim,
            "n": len(vectors),
            "softening": SOFTENING,
            "train": cfg.to_dict(),
            "holdout": {"rule": "lowest-dec fraction", "fraction": HOLDOUT_FRACTION},
            "n_train": len(train_idx),
            "final_loss": loss_value,
            "train_seconds": round(time.perf_counter() - t0),
            "checkpoint": str(ckpt.relative_to(store.root)),
        },
    )
    print(f"wrote {len(vectors)} x {cfg.embed_dim} embeddings -> {out}")


if __name__ == "__main__":
    main()
