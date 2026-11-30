# Forecasting periodic PDE solutions with Timestral

Code and data for the MACM 416 report. The solver uses 32 observed snapshots to forecast the spatial Fourier coefficients of transport, heat and Schrödinger solutions. Both the original Timestral-5M weights and the fine-tuned checkpoint selected at update 10,500 are included. [Figures](figures/) · [Fine-tuned checkpoint](runs/fourier-pulses-paired/model/) · [Benchmark data](results/)

## Setup

Use Git, uv and Python 3.13. From the repository root, create the environment and install the CPU build.

```sh
uv venv --python 3.13
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a Unix shell. For the original CUDA 13.0 training setup, use `uv pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130` as the PyTorch install command.

## Reproduce the figures and numbers

```sh
python make_figures.py
python report_numbers.py
```

The first command writes the four report figures to `output/figures/` using the included checkpoint and tables. The arrows and braces in the two method figures use pdfLaTeX, TikZ and the `standalone` class. Use `python make_figures.py --no-tex` to generate the Matplotlib panels alone. The second command prints the mean final-time error reduction, the timing comparison by initial condition, and the peak norms.

## Rerun the benchmarks

```sh
python -m fourier_adamw.evaluate --output output/accuracy
python -m fourier_adamw.timing --output output/timing
python -m fourier_adamw.stability --output output/stability
python make_figures.py --accuracy output/accuracy --timing output/timing --output output/new-figures
python report_numbers.py --accuracy output/accuracy --timing output/timing --stability output/stability/summary.json
```

Each benchmark uses the included fine-tuned model and the same 200 held-out cases per equation. Timing uses one CPU thread and varies by machine. Give each benchmark a fresh output directory.

## Train from the original weights

```sh
python -m fourier_adamw.train --device cuda --run output/trained
```

The generator creates tent and Gaussian initial conditions on demand from seed `4162026`. Training cycles through the three equations and spatial grids of 32, 64 and 128 points. Use `--device cpu` for CPU training. To evaluate your own checkpoint, add `--run output/trained` to the benchmark commands and to the figure command that reads their new tables. [Initial conditions](pulses.py) · [Sampling and splits](data.py) · [Training](fourier_adamw/train.py) · [Model weight license](pretrained/LICENSE)
