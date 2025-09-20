# Bayesian Optimization with Preference Exploration using a Monotonic Neural Network Ensemble (BOPE-MoNNE)
[![arXiv](https://img.shields.io/badge/📄_arXiv-2501.18792-b31b1b.svg)](https://arxiv.org/abs/2501.18792)
[![NeurIPS](https://img.shields.io/badge/🎓_NeurIPS-2025-blue.svg)](https://neurips.cc/Conferences/2025)
## Introduction 
Many real-world black-box optimization problems have multiple conflicting ob-
jectives. Rather than attempting to approximate the entire set of Pareto-optimal
solutions, interactive preference learning, i.e., optimization with a decision maker
in the loop, allows to focus the search on the most relevant subset. However, few
previous studies have exploited the fact that utility functions are usually monotonic.
In this paper, we address the Bayesian Optimization with Preference Exploration
(BOPE) problem and propose using a neural network ensemble as a utility surro-
gate model. This approach naturally integrates monotonicity and allows to learn
the decision maker’s preferences from pairwise comparisons. Our experiments
demonstrate that the proposed method outperforms state-of-the-art approaches and
exhibits robustness to noise in utility evaluations. An ablation study highlights the
critical role of monotonicity in enhancing performance.

## Installation
Our python version is 3.10.12.
```bash
git clone https://github.com/HanyangHenry-Wang/BOPE-MoNNE.git && cd BOPE-MoNNE
pip install -r requirements.txt --upgrade
pip install -e .
```

## Usage
Run the experiment with a random seed:
```bash
python experiment_NN.py 123
```
where `123` is the random seed.
## Configuration

### Test Problem Selection
Select the test problem by commenting/uncommenting the relevant lines in the `.py` file.

### Experiment Settings
You can modify the following parameters in the script:

- **Preference noise**: `preference_noise = 0.1`
- **Ensemble size**: `sample_num = 8` 
- **Monotonicity constraint**: `monotonic = True`
- 
You can modify the neural network model in `bope.model`, including:
- Loss function
- Activation function
- Network architecture
- Other model parameters

## Applications Beyond BOPE

The MoNNE model is applicable to any problem involving:
- Monotonic utility function modeling
- Pairwise comparison training data

**Example use cases:**
- Preference learning
- Ranking systems
- Recommendation engines
- Human-in-the-loop optimization
