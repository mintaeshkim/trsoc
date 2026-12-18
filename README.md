# Trajectory-Regularized Stochastic Optimal Control via KL Divergence

**Mintae Kim and Koushil Sreenath** · [Paper](https://arxiv.org/abs/2607.22201) (extended version)

Official code for the numerical experiments in Section VIII. Both experiments track a figure-eight with a stochastic double integrator and use a trajectory KL penalty to trade off task cost and reference deviation.

| [Known reference](trsoc/experiment_1.py) | [Learned reference](trsoc/experiment_2.py) |
| :---: | :---: |
| <img src="assets/known-reference-tradeoff.png" width="380" alt="Task cost versus deviation from the known reference"> | <img src="assets/learned-reference-tradeoff.png" width="380" alt="Task cost versus deviation from the learned reference"> |
| Backward dynamic programming · Figs. 1 and 3a | Reference learning and affine feedback · Figs. 2, 3b, and 4 |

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
@inproceedings{kim2026trsoc,
  title     = {Trajectory-Regularized Stochastic Optimal Control via {KL} Divergence},
  author    = {Kim, Mintae and Sreenath, Koushil},
  booktitle = {2026 IEEE 65th Conference on Decision and Control (CDC)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2607.22201}
}
```
