# Devices

| Option | Meaning | Status |
|---|---|---|
| `--device cpu` | any machine | verified |
| `--device cuda` | NVIDIA GPU | written, **never run**: no GPU was available |
| `--device auto` | CUDA if present, else CPU. Never MPS. | default |
| `--device mps` | Apple GPU | does not work with PyTorch 1.13.1 |

Every `run.json` and experiment records the device, GPU name, CUDA version, thread count, platform
and package versions.

## What repeats exactly

The same machine, device, thread count and package versions give identical weights. Any change can
give different ones: `--threads 8` instead of 4 is already a different run. CPU and CUDA runs agree
only statistically, so **do not mix devices within one comparison**.

Initial weights and batch order are always drawn on the CPU, so they are the same everywhere.
PolyLUT's dropout masks are drawn on the training device, so they are not.

## First steps on a GPU machine

PyTorch 1.13.1 has CUDA 11.7 builds. Newer GPUs that need CUDA 12 would require a newer PyTorch and
Brevitas, and all checks repeated.

```bash
uv pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```

```bash
python tests/run.py
```

`test_device.Cuda` must say `OK` without `skipped`. It checks that:

- CPU and CUDA give the same codes (at most 0.1% may differ through rounding), loss and gradients;
- the PolyLUT and LogicNets ports match the **unmodified** originals, with their `.cuda()` calls
  active, on the same GPU.

Then train one configuration on both devices, and compare accuracies before moving a study.

```bash
lutens time --device cuda --config configs/polylut/xxs.yml --members 4
```

## Apple MPS

Tried on this Mac (`tests/probe_mps.py`, PyTorch 1.13.1):

- The forward pass fails for all five models: `aten::pow.Scalar_out`, needed by the Brevitas
  quantizers, has no MPS version.
- With PyTorch's own fallback (`PYTORCH_ENABLE_MPS_FALLBACK=1`) the process crashes with a bus error.

A newer PyTorch may work, but would need its own environment and a port of the pinned Brevitas. Not
recommended now.
