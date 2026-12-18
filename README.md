# Trajectory-Regularized Stochastic Optimal Control via KL Divergence

**Mintae Kim and Koushil Sreenath** · [Paper (arXiv v3)](https://arxiv.org/abs/2607.22201v3)

Official implementation of the numerical experiments in Section VIII. TRSOC uses a trajectory KL penalty to balance task performance with staying close to a reference trajectory distribution. Both experiments track a figure-eight with a stochastic double integrator.

| Experiment | Implementation | Paper figures |
| --- | --- | --- |
| Known reference | [Solve the affine LQ problem by backward dynamic programming](trsoc/experiment_1.py) | 1 and 3a |
| Learned reference | [Fit reference acceleration from simulated state transitions and optimize affine feedback through stochastic rollouts](trsoc/experiment_2.py) | 2, 3b, and 4 |

## Setup

Use Python 3.12. Both experiments run on CPU. Experiment 2 generates its training data locally.

```bash
git clone https://github.com/mintaeshkim/trsoc.git
cd trsoc
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux, you can install the CPU-only PyTorch wheel before the requirements with `python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu`. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v270)

## Reproduce the experiments

Run these commands from the repository root to use the settings and seeds in Appendix I.

```bash
python -m trsoc.experiment_1
python -m trsoc.plot_experiment_1

python -m trsoc.experiment_2
python -m trsoc.plot_experiment_2
```

Results go to `experiment_1_csv/` and `experiment_2_csv/`, with PNGs in each `figures/` subdirectory. Each `summary.csv` reports means and standard deviations over 100 rollouts per controller. The deviation metric estimates twice the discrete trajectory KL (Appendix II).

Experiment 2 trains a reference model and six policies, which can take several minutes on CPU. Use the quick run to check the workflow with smaller training and evaluation budgets.

```bash
python -m trsoc.experiment_2 --quick
python -m trsoc.plot_experiment_2 --data-dir experiment_2_quick
```

To choose a custom location, pass `--output-dir` to the experiment and `--data-dir` to the plotter.

## Citation

```bibtex
@misc{kim2026trsoc,
  title         = {Trajectory-Regularized Stochastic Optimal Control via {KL} Divergence},
  author        = {Kim, Mintae and Sreenath, Koushil},
  year          = {2026},
  eprint        = {2607.22201},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  url           = {https://arxiv.org/abs/2607.22201v3}
}
```
