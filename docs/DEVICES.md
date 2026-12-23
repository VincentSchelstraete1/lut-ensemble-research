# Devices

| Option | Meaning | Status |
|---|---|---|
| `--device cpu` | any machine | verified |
| `--device cuda` | NVIDIA GPU | all tests pass on one RTX 3090 (2026-12-22). Two cards at once: not tested |
| `--device auto` | CUDA if present, else CPU. Never MPS. | default |
| `--device mps` | Apple GPU | does not work with PyTorch 1.13.1 |

Every `run.json` and experiment records the device, thread count, platform and package versions. On a GPU also
the card's name, memory, number and unique id, the driver and the CUDA version.

## What repeats exactly

The same machine, device, thread count and package versions give identical weights. Any change can
give different ones: `--threads 8` instead of 4 is already a different run. CPU and CUDA runs agree
only statistically, so **do not mix devices within one comparison**.

Initial weights and batch order are always drawn on the CPU, so they are the same everywhere.
PolyLUT's dropout masks are drawn on the training device, so they are not.

**Resuming.** `lutens resume RUN` continues a stopped run and gives the same `best.pt`, byte for byte, as a
run that never stopped. Tested by killing real CPU runs of all three architectures. It refuses if the
device, thread count, package versions, GPU model, driver or training code changed. It repeats one epoch as a
warm-up, because Brevitas compiles its quantizers and a new process rounds differently until that is done.

## Setting up a Linux machine with NVIDIA GPUs

Written for two RTX 3090 cards. Installed and tested on 2026-12-22 on one of them: Ubuntu 24.04, driver
595.99, all GPU tests passed. Queueing over two cards has not been tried.

**Requirements.** Linux x86-64 with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/) and git. PyTorch
1.13.1 brings its own CUDA 11.7, so only the NVIDIA driver must be there. Version 515.43 or newer is safe:

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
```

**Install**, in a clone of this repository. The download is about 2 GB.

```bash
uv venv --python 3.10 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install --require-hashes --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu117 -r docs/requirements-cuda.txt
```

```bash
uv pip install --no-build-isolation --no-deps 'brevitas @ git+https://github.com/Xilinx/brevitas.git@67be9b58c1c63d3923cac430ade2552d0db67ba5'
```

```bash
uv pip install --no-build-isolation --no-deps -e .
```

Then copy the dataset and set `LUTENS_JSC_CERNBOX` to its path. Its checksum is verified on every read.

**1. Is it correct?** Everything must pass, and the classes `Cuda`, `ResumeCuda` and `QueueCuda` must not say
`skipped`:

```bash
python tests/run.py
```

They check that CPU and CUDA give the same codes (at most 0.1% may differ through rounding), loss and
gradients, that the ports match the unmodified originals with their `.cuda()` calls, that a resumed GPU run
equals an uninterrupted one, and that each queued run gets the card it was given.

**2. Is it faster?** Small networks may gain little. Run both on that machine and compare:

```bash
lutens time --device cpu --config configs/neuralut/xs.yml configs/logicnets/s.yml configs/polylut/xxs.yml --members 1 4 8 16 --out runs/speed/cpu.json
```

```bash
lutens time --device cuda --config configs/neuralut/xs.yml configs/logicnets/s.yml configs/polylut/xxs.yml --members 1 4 8 16 --out runs/speed/cuda.json
```

To see whether two runs should share a card, start the second command twice at the same moment.

**3. Does it learn the same?** The same 18 runs on both devices. Seeds, initial weights and batches match, so
compare them pair by pair. Three seeds can reveal a large difference, not rule out a small one.

```bash
lutens queue plans/device-check.yml --out runs/device-check/cpu --device cpu --jobs 3
```

```bash
lutens queue plans/device-check.yml --out runs/device-check/cuda --device cuda --gpus 0 1
```

**4. Work.** Start a study in `tmux`, so that it survives a closed connection:

```bash
lutens queue plans/baseline.yml --device cuda --gpus 0 1
```

Each run uses one card. Training one model across both cards is not supported: these networks are small, and
independent runs already keep both cards busy.

## Apple MPS

Tried on this Mac (`tests/probe_mps.py`, PyTorch 1.13.1):

- The forward pass fails for all five models: `aten::pow.Scalar_out`, needed by the Brevitas
  quantizers, has no MPS version.
- With PyTorch's own fallback (`PYTORCH_ENABLE_MPS_FALLBACK=1`) the process crashes with a bus error.

A newer PyTorch may work, but would need its own environment and a port of the pinned Brevitas. Not
recommended now.
