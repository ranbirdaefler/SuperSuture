"""Run the Jmees (OSS 2025 Task 3 winner) KPNet training script unchanged, with one switch.

    python pipeline/baselines/jmees_train.py --repo third_party/oss25_sol [--as-released] <their train_kpnet.py args>

Their public KPNet builds the ConvNeXt encoder with timm pretrained=False, although the encoder they name
(convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384) is a pretrained checkpoint and the write-up describes a
pretrained backbone. By default we load those pretrained weights (timm pretrained=True); --as-released keeps the
code exactly as published (random init). Everything else is their train_kpnet.main().
"""
import functools
import sys
from pathlib import Path


def main():
    argv = sys.argv[1:]
    repo = Path("third_party/oss25_sol")
    if "--repo" in argv:
        i = argv.index("--repo"); repo = Path(argv[i + 1]); del argv[i:i + 2]
    as_released = "--as-released" in argv
    argv = [a for a in argv if a != "--as-released"]
    sys.path.insert(0, str((repo / "src").resolve()))
    import timm
    import oss25.models.kpnet as kp
    if not as_released:
        orig = timm.create_model

        @functools.wraps(orig)
        def create_model(name, *a, **k):
            k["pretrained"] = True
            return orig(name, *a, **k)
        kp.timm = type("timm_shim", (), {"create_model": staticmethod(create_model)})
        print("[jmees_train] encoder initialised from its pretrained weights (use --as-released for random init)")
    import oss25.train_kpnet as tk
    sys.argv = [str(repo / "src" / "oss25" / "train_kpnet.py")] + argv
    tk.main()


if __name__ == "__main__":
    main()
