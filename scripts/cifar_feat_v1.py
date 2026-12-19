#!/usr/bin/env python3
"""
CIFAR-10 features for the anchor-graph experiment (GPU).

Fixed before any clustering run (2026-12-14):
  * CIFAR-10 train (50,000) then test (10,000), labels 0-9
  * torchvision ResNet-50, ImageNet weights IMAGENET1K_V1, last fully connected layer removed
    (2048-d global average pool)
  * images 32x32 -> 224x224 by bilinear interpolation on the GPU, ImageNet mean/std
  * StandardScaler, then PCA to 50 dimensions (random_state=0), as for MNIST
Output: cifar10_resnet50_pca50.npz (X 60000x50 float32, y) packed in a zip.
"""
import json
import os
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

VERSION = "cifar_feat v1 (2026-12-14)"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
STALL_S = int(os.environ.get("CIFAR_STALL_S", 15 * 60))
TEST = os.environ.get("CIFAR_FEAT_TEST") == "1"     # local code test only: random images, random weights, CPU
os.environ.setdefault("TORCH_HOME", os.path.join(DATA, "torch"))


def say(m):
    print(m, flush=True)


class Watchdog:
    def __init__(self):
        self.t = time.time()
        self.what = "start"

    def beat(self, what):
        self.t, self.what = time.time(), what

    def start(self):
        def loop():
            while True:
                time.sleep(20)
                if time.time() - self.t > STALL_S:
                    say(f"no progress for {STALL_S // 60} min (stuck at: {self.what}); exiting. Re-run the same command to resume")
                    os._exit(2)
        threading.Thread(target=loop, daemon=True).start()


def gpu_busy():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return max(int(x) for x in q.stdout.split()) > 20
    except Exception:
        return False


def main():
    import torch
    import torch.nn.functional as F
    import torchvision
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    wd = Watchdog()
    wd.start()
    os.makedirs(DATA, exist_ok=True)
    say(f"version {VERSION}  torch {torch.__version__}  torchvision {torchvision.__version__}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not TEST:
        say("no GPU detected; stopping (this step needs a GPU)")
        sys.exit(1)
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"

    say("[1/4] downloading CIFAR-10 (about 170 MB, first run only)")
    wd.beat("download CIFAR-10")
    if TEST:
        rng = np.random.RandomState(0)
        imgs = rng.randint(0, 256, size=(600, 32, 32, 3), dtype=np.uint8)
        y = np.repeat(np.arange(10), 60)
    else:
        tr = torchvision.datasets.CIFAR10(os.path.join(DATA, "cifar10"), train=True, download=True)
        te = torchvision.datasets.CIFAR10(os.path.join(DATA, "cifar10"), train=False, download=True)
        imgs = np.concatenate([tr.data, te.data])
        y = np.concatenate([np.asarray(tr.targets), np.asarray(te.targets)])
    say(f"  {imgs.shape[0]} images")

    say("[2/4] loading ResNet-50 (ImageNet weights, downloaded on first run)")
    wd.beat("load ResNet-50")
    if TEST:
        model = torchvision.models.resnet50(weights=None)
    else:
        try:
            model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        except AttributeError:
            model = torchvision.models.resnet50(pretrained=True)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    say("[3/4] extracting features")
    B = 250
    n = imgs.shape[0]
    nb = (n + B - 1) // B
    feats = np.empty((n, 2048), dtype=np.float32)
    busy, t0, t_busy_sleep = False, time.time(), 0.0
    for bi in range(nb):
        if dev == "cuda" and (bi == 0 or bi % 20 == 0):
            time.sleep(1.0)
            busy = gpu_busy()
        t1 = time.time()
        x = torch.from_numpy(imgs[bi * B:(bi + 1) * B]).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        with torch.no_grad():
            feats[bi * B:(bi + 1) * B] = model(x).float().cpu().numpy()
        if busy:
            s = 2.0 * (time.time() - t1)
            time.sleep(s)
            t_busy_sleep += s
        wd.beat(f"extract features {bi + 1}/{nb}")
        if (bi + 1) % 10 == 0 or bi + 1 == nb:
            el = time.time() - t0
            state = "paused (machine busy)" if busy else "running (machine idle)"
            say(f"  [{bi + 1}/{nb}] {state}  ETA {el / (bi + 1) * (nb - bi - 1) / 60:.1f} min")
    t_feat = time.time() - t0
    if not np.isfinite(feats).all():
        say("non-finite values in the features; stopping")
        sys.exit(1)

    say("[4/4] standardization and 50-dimensional PCA")
    wd.beat("PCA")
    Z = StandardScaler().fit_transform(feats.astype(np.float64))
    pca = PCA(n_components=50, random_state=0)
    X50 = pca.fit_transform(Z).astype(np.float32)
    out = os.path.join(HERE, "cifar10_resnet50_pca50.npz")
    meta = dict(version=VERSION, torch=torch.__version__, torchvision=torchvision.__version__, device=gpu,
                weights="none (code test)" if TEST else "IMAGENET1K_V1", n=int(n), resize="bilinear 224 align_corners=False",
                pca_explained_var=float(pca.explained_variance_ratio_.sum()), t_feat_s=round(t_feat, 1),
                t_busy_sleep_s=round(t_busy_sleep, 1), test_mode=TEST, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    np.savez_compressed(out, X=X50, y=y.astype(np.int16), meta=json.dumps(meta))
    zpath = os.path.join(HERE, "cifar10_resnet50_pca50.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out, os.path.basename(out))
    say(f"  PCA-50 explained variance {meta['pca_explained_var']:.3f}  feature extraction {t_feat / 60:.1f} min")
    say("all done")
    say(f"result archive: {zpath}")
    say("done")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        say(f"error: {e!r}; stopped. Re-run the same command to resume (downloaded files are kept)")
        sys.exit(1)
