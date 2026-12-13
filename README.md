# Physics ML: the Classic Examples

**A broad, hands-on overview of physics-informed and scientific machine learning.** Twenty-three Jupyter notebooks, one per method, cover the main families of the field side by side: numerical solvers, reduced-order models, nonlinear dimensionality reduction (manifold learning and autoencoders), equation discovery, neural ODEs, hybrid models, physics-informed neural networks, neural operators, Gaussian processes and Bayesian optimization, Kalman filtering and data assimilation, graph neural networks, symbolic regression, symmetry, spectral analysis, and generative models.

The goal is **breadth, not depth**: to show what each method is, how it works, what it's good for and where it falls short, so you can compare them and know which tool to reach for. Each method is taught **with the example it was originally taught with**, the textbook or paper example you'll meet again in courses and research. For depth on any single family, see [Going further](#going-further).

## Why physics ML?

Traditional data science and machine learning methods, such as linear and logistic regression, gradient-boosted trees, feedforward neural networks and convolutional neural networks, are **general-purpose**. They learn patterns from data and assume nothing about how the system works. That generality is their strength, and it works well when data is plentiful and predictions stay within the range of that data.

Physics, scientific and engineering problems are different. The system usually obeys **known laws**: conservation of mass, energy and momentum, symmetries, and differential equations that describe how it evolves. At the same time:
- **data is often scarce or expensive** (experiments, sensors and simulations cost time and money),
- **models must extrapolate** to new operating conditions, longer horizons or new designs,
- **predictions must be physically consistent**: a model that creates energy or predicts negative concentrations can't be trusted,
- **uncertainty matters**, because decisions depend on how confident the model is.

Physics-informed machine learning approaches modelling differently: it **embeds what is already known** (as equations, constraints, model structure or numerical solvers) and uses data to learn only what's missing. This typically makes models
- **more robust**, extrapolating better and staying physically consistent,
- **more data-efficient**, because the physics fills in what the data doesn't cover,
- **more interpretable**, because parts of the model are equations and parameters with physical meaning, not only network weights.

The methods in this repository are the main ways of doing that, together with the classical tools (solvers, filters, spectral analysis) they build on. General-purpose ML remains the right baseline: physics ML earns its place when it beats that baseline on accuracy, extrapolation, data efficiency or trust.

## At a glance

- **Standalone:** no notebook depends on another. Each one generates its own data, so you can study them in any order.
- **Complete and executed:** every notebook has the theory, the math, working code and all outputs and figures, so you can read it on GitHub without running anything.
- **Math first:** derivations are written out, with derivatives in full notation ($\frac{du}{dt}$, $\frac{\partial u}{\partial x}$, $\frac{\partial^2 u}{\partial x^2}$).
- **Honest results:** each notebook ends its experiments with "What to notice" notes, including where a method underperforms or a result differs from the paper.

## Contents

| # | Notebook | Classic example | Source of the example |
|---|---|---|---|
| 00 | Math review | SVD, least squares, ODEs, finite differences, FFT, Gaussian conditioning, autograd | — |
| 01 | Numerical solvers | harmonic oscillator, Van der Pol (stiff at μ = 1000), heat equation, spectral derivatives | numerical-methods courses |
| 02 | POD + DMD | flow past a cylinder (von Kármán street); Hankel DMD on Van der Pol | Brunton & Kutz; Kutz et al., *DMD* |
| 02b | Nonlinear dimensionality reduction | travelling Burgers shock (where POD fails); Swiss roll with kernel PCA, Isomap, diffusion maps; autoencoders; deep Koopman embedding | Tenenbaum et al. (2000); Coifman & Lafon (2006); Lee & Carlberg (2020); Lusch et al. (2018) |
| 03 | SINDy | Lorenz system; pendulum | Brunton, Proctor & Kutz (2016) |
| 04 | Neural ODEs | the spiral $\frac{dy}{dt} = Ay^3$ | Chen et al. (2018); torchdiffeq demo |
| 05 | Hybrid models / UDEs | Lotka–Volterra with unknown interactions | Rackauckas et al. (2020) |
| 06 | PINNs (forward) | damped oscillator; Burgers' equation | Moseley's tutorial; Raissi et al. (2019) |
| 07 | PINNs (inverse) | identifying λ₁, λ₂ in Burgers' equation | Raissi et al. (2019) |
| 07b | PINNs vs classical solvers | error-vs-cost curves for Poisson (FD, spectral, PINN) and Burgers (FD + BDF vs PINN); weak baselines | Grossmann et al. (2024); McGreivy & Hakim (2024) |
| 08 | FNO + DeepONet | antiderivative operator; Burgers | Lu et al. (2021); Li et al. (2021) |
| 09 | Gaussian processes + Bayesian optimization | 1D regression; Forrester and Branin functions | Rasmussen & Williams; Forrester et al. (2008) |
| 10 | Kalman filter → EKF | constant-velocity tracking; pendulum observed through sin θ | Kalman (1960); Särkkä (2013) |
| 11 | Data assimilation (capstone) | Lorenz-96 with the ensemble Kalman filter | Lorenz (1996); Evensen (1994) |
| 12 | PySINDy | Lorenz; SINDYc on forced Lotka–Volterra; constrained SINDy; PDE-FIND on Burgers | Kaiser et al. (2018); Rudy et al. (2017) |
| 13 | DeepXDE | heat equation; inverse diffusion; Burgers with adaptive sampling (RAR) | Lu et al. (2021) |
| 14 | NVIDIA PhysicsNeMo + neuraloperator | Darcy flow; physics-informed neural operator | PhysicsNeMo examples; Li et al. (PINO) |
| 15 | Graph neural networks | heat diffusion on unstructured meshes; MeshGraphNet | Pfaff et al. (2021) |
| 16 | torchdiffeq, BoTorch, FilterPy | spiral demo; Hartmann-6; constrained Branin; radar tracking with the UKF | the libraries' own examples; Labbe |
| 17 | Symbolic regression | Kepler's third law; Newton's gravitation (Feynman benchmark) | Udrescu & Tegmark (2020) |
| 18 | Symmetry | Lennard-Jones clusters; pendulum with a Hamiltonian neural network | Greydanus et al. (2019) |
| 19 | FFT and spectral analysis | aliasing, leakage, Welch PSD, spectrograms; natural frequencies of a 3-mass system; envelope analysis | Bendat & Piersol; Randall |
| 20 | Generative models | normalizing flow on two moons; diffusion on the Swiss roll; Boltzmann generator for a double well; probabilistic Lorenz forecasting | Dinh et al. (2017); Ho et al. (2020); Noé et al. (2019); Price et al. (2025) |

Notebooks 00–11 (including 02b and 07b) implement every method from scratch in PyTorch, NumPy and scikit-learn. 02b follows on from POD in 02, and 07b is a cost-and-accuracy benchmark of the PINNs in 06–07 against classical solvers. Notebooks 12–18 use the standard frameworks. Notebook 19 covers spectral analysis, and notebook 20 generative models (learning distributions instead of single answers).

## How to use

1. **Read** a notebook on GitHub, or open it in Jupyter. Each one explains the theory and math, then works through tasks with complete code and outputs.
2. **Run and experiment:** change parameters, noise levels or architectures and see what happens. The **"What to notice"** notes say what to look for.
3. **Practise:** most notebooks end with exercises that extend the example.

## Installation

```bash
conda create -n physml python=3.11
conda activate physml
pip install -r requirements.txt
jupyter lab
```

Or with conda: `conda env create -f environment.yml`.

Notes:
- **GPU:** for faster training in notebooks 13–15, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first. Everything also runs on a CPU.
- **DeepXDE (13)** uses the PyTorch backend; the notebook sets `DDE_BACKEND=pytorch` itself.
- **PySR (17)** downloads and installs Julia on its first import (internet required, a few minutes, once).

## Run times (CPU)

Most notebooks run in under 5 minutes. The longest, on a laptop CPU, are 06 and 07 (PINNs, about 4 minutes each), 08 (neural operators, about 9 minutes), 13, 14 and 15 (about 5–15 minutes each) 16 (about 11 minutes) and 20 (about 5 minutes). 02b and 07b take about 2 and 5 minutes respectively. 07b measures wall-clock times, so its numbers depend on your machine, but the ratios between methods should hold. Reduce the iteration counts in the training calls to go faster while learning.

## Repository layout

```
notebooks/        23 complete notebooks
requirements.txt  pip dependencies
environment.yml   conda environment
LICENSE           MIT license (with a third-party notice)
CITATION.cff      how to cite this repository
```

## Going further

Each notebook is a starting point. For depth on one family of methods:

| Topic | Where to go deeper |
|---|---|
| Deep learning with simulations, differentiable physics, generative models | *Physics-based Deep Learning* (Thuerey et al.), online book with notebooks: https://physicsbaseddeeplearning.org |
| SVD/POD, DMD, SINDy, Koopman, control | Brunton & Kutz, *Data-Driven Science and Engineering*, with companion code: https://github.com/dynamicslab/databook_python |
| Equation discovery | PySINDy: https://github.com/dynamicslab/pysindy · PySR: https://github.com/MilesCranmer/PySR |
| PINNs | DeepXDE examples: https://github.com/lululxvi/deepxde |
| Neural operators and large-scale physics ML | NVIDIA PhysicsNeMo: https://github.com/NVIDIA/physicsnemo · neuraloperator: https://github.com/neuraloperator/neuraloperator |
| Universal differential equations and the Julia SciML ecosystem | https://sciml.ai |
| Gaussian processes and Bayesian optimization | Rasmussen & Williams (free online) · BoTorch tutorials: https://botorch.org |
| Filtering and data assimilation | Labbe, *Kalman and Bayesian Filters in Python*: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python · Särkkä, *Bayesian Filtering and Smoothing* |
| Papers and tools across the field | awesome-scientific-machine-learning: https://github.com/MartinuzziFrancesco/awesome-scientific-machine-learning |

## Contributing

Corrections and improvements are welcome: open an issue for errors (in the math, the code or the references) or send a pull request. Please keep each notebook standalone, and attribute any new method to its original paper.

## Acknowledgements

This course was developed with AI assistance (Claude, by Anthropic). All notebooks were run, reviewed and curated by [ktgster](https://github.com/ktgster).

The methods and examples are not new: they come from the papers and books below, whose authors deserve the credit for them. This repository contributes the curation, the explanations and the implementations. The spiral demo in notebook 16 is adapted from the example in the [torchdiffeq](https://github.com/rtqichen/torchdiffeq) repository (Copyright (c) 2018 Ricky Tian Qi Chen, MIT License). The planetary data in notebook 17 is standard public astronomical data; all other data is simulated inside the notebooks.

## References

**Overviews and textbooks**
- S. L. Brunton and J. N. Kutz, *Data-Driven Science and Engineering*, 2nd ed., Cambridge University Press, 2022.
- G. E. Karniadakis et al., "Physics-informed machine learning", *Nature Reviews Physics* 3, 422–440, 2021.
- N. Thuerey et al., *Physics-based Deep Learning*, 2021. arXiv:2109.05237.

**Numerical methods (00, 01, 07b, 19)**
- E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, Springer, 1996.
- B. van der Pol, "On relaxation-oscillations", *Philosophical Magazine* 2, 978–992, 1926.
- L. N. Trefethen and D. Bau, *Numerical Linear Algebra*, SIAM, 1997.
- L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM, 2000.

**POD and DMD (02)**
- L. Sirovich, "Turbulence and the dynamics of coherent structures", *Quarterly of Applied Mathematics* 45, 1987.
- P. J. Schmid, "Dynamic mode decomposition of numerical and experimental data", *Journal of Fluid Mechanics* 656, 5–28, 2010.
- J. H. Tu et al., "On dynamic mode decomposition: theory and applications", *Journal of Computational Dynamics* 1, 391–421, 2014. arXiv:1312.0041.
- J. N. Kutz, S. L. Brunton, B. W. Brunton and J. L. Proctor, *Dynamic Mode Decomposition*, SIAM, 2016.
- T. Krüger et al., *The Lattice Boltzmann Method: Principles and Practice*, Springer, 2017.

**Nonlinear dimensionality reduction (02b)**
- B. Schölkopf, A. Smola and K.-R. Müller, "Nonlinear component analysis as a kernel eigenvalue problem", *Neural Computation* 10, 1299–1319, 1998.
- J. B. Tenenbaum, V. de Silva and J. C. Langford, "A global geometric framework for nonlinear dimensionality reduction", *Science* 290, 2319–2323, 2000.
- R. R. Coifman and S. Lafon, "Diffusion maps", *Applied and Computational Harmonic Analysis* 21, 5–30, 2006.
- P. Baldi and K. Hornik, "Neural networks and principal component analysis: learning from examples without local minima", *Neural Networks* 2, 53–58, 1989.
- K. Lee and K. T. Carlberg, "Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders", *Journal of Computational Physics* 404, 108973, 2020.
- B. Lusch, J. N. Kutz and S. L. Brunton, "Deep learning for universal linear embeddings of nonlinear dynamics", *Nature Communications* 9, 4950, 2018.
- K. Champion, B. Lusch, J. N. Kutz and S. L. Brunton, "Data-driven discovery of coordinates and governing equations", *PNAS* 116, 22445–22451, 2019.

**SINDy and equation discovery (03, 12)**
- S. L. Brunton, J. L. Proctor and J. N. Kutz, "Discovering governing equations from data by sparse identification of nonlinear dynamical systems", *PNAS* 113, 3932–3937, 2016. arXiv:1509.03580.
- S. H. Rudy, S. L. Brunton, J. L. Proctor and J. N. Kutz, "Data-driven discovery of partial differential equations", *Science Advances* 3, e1602614, 2017. arXiv:1609.06401.
- E. Kaiser, J. N. Kutz and S. L. Brunton, "Sparse identification of nonlinear dynamics for model predictive control in the low-data limit", *Proceedings of the Royal Society A* 474, 20180335, 2018. arXiv:1711.05501.
- J.-C. Loiseau and S. L. Brunton, "Constrained sparse Galerkin regression", *Journal of Fluid Mechanics* 838, 42–67, 2018. arXiv:1611.03271.
- A. A. Kaptanoglu et al., "PySINDy: A comprehensive Python package for robust sparse system identification", *Journal of Open Source Software* 7, 3994, 2022.
- E. N. Lorenz, "Deterministic nonperiodic flow", *Journal of the Atmospheric Sciences* 20, 130–141, 1963.

**Neural ODEs and hybrid models (04, 05, 16)**
- R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, "Neural ordinary differential equations", *NeurIPS*, 2018. arXiv:1806.07366.
- C. Rackauckas et al., "Universal differential equations for scientific machine learning", 2020. arXiv:2001.04385.

**PINNs (06, 07, 07b, 13)**
- M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", *Journal of Computational Physics* 378, 686–707, 2019.
- L. Lu, X. Meng, Z. Mao and G. E. Karniadakis, "DeepXDE: A deep learning library for solving differential equations", *SIAM Review* 63, 208–228, 2021. arXiv:1907.04502.
- B. Moseley, "So, what is a physics-informed neural network?", blog post, 2021.
- T. G. Grossmann, U. J. Komorowska, J. Latz and C.-B. Schönlieb, "Can physics-informed neural networks beat the finite element method?", *IMA Journal of Applied Mathematics* 89, 143–174, 2024. arXiv:2302.04107.
- N. McGreivy and A. Hakim, "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations", *Nature Machine Intelligence* 6, 2024. arXiv:2407.07218.
- N. Rahaman et al., "On the spectral bias of neural networks", *ICML*, 2019. arXiv:1806.08734.
- A. S. Krishnapriyan et al., "Characterizing possible failure modes in physics-informed neural networks", *NeurIPS*, 2021. arXiv:2109.01050.
- M. Tancik et al., "Fourier features let networks learn high frequency functions in low dimensional domains", *NeurIPS*, 2020. arXiv:2006.10739.
- S. Wang, H. Wang and P. Perdikaris, "On the eigenvector bias of Fourier feature networks", *Computer Methods in Applied Mechanics and Engineering* 384, 113938, 2021. arXiv:2012.10047.

**Neural operators (08, 14)**
- T. Chen and H. Chen, "Universal approximation to nonlinear operators by neural networks with arbitrary activation functions and its application to dynamical systems", *IEEE Transactions on Neural Networks* 6, 911–917, 1995.
- L. Lu, P. Jin, G. Pang, Z. Zhang and G. E. Karniadakis, "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators", *Nature Machine Intelligence* 3, 218–229, 2021. arXiv:1910.03193.
- Z. Li et al., "Fourier neural operator for parametric partial differential equations", *ICLR*, 2021. arXiv:2010.08895.
- Z. Li et al., "Physics-informed neural operator for learning partial differential equations", 2021. arXiv:2111.03794.
- NVIDIA PhysicsNeMo: https://github.com/NVIDIA/physicsnemo · neuraloperator: https://github.com/neuraloperator/neuraloperator

**Gaussian processes and Bayesian optimization (09, 16)**
- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.
- A. I. J. Forrester, A. Sóbester and A. J. Keane, *Engineering Design via Surrogate Modelling*, Wiley, 2008.
- D. R. Jones, M. Schonlau and W. J. Welch, "Efficient global optimization of expensive black-box functions", *Journal of Global Optimization* 13, 455–492, 1998.
- J. R. Gardner et al., "Bayesian optimization with inequality constraints", *ICML*, 2014.
- M. Balandat et al., "BoTorch: A framework for efficient Monte-Carlo Bayesian optimization", *NeurIPS*, 2020. arXiv:1910.06403.
- S. Ament et al., "Unexpected improvements to expected improvement for Bayesian optimization", *NeurIPS*, 2023. arXiv:2310.20708.

**Filtering and data assimilation (10, 11, 16)**
- R. E. Kalman, "A new approach to linear filtering and prediction problems", *Journal of Basic Engineering* 82, 35–45, 1960.
- S. Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013.
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation", *IEEE AS-SPCC Symposium*, 2000.
- R. R. Labbe, *Kalman and Bayesian Filters in Python*, online book: https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python
- G. Evensen, "Sequential data assimilation with a nonlinear quasi-geostrophic model using Monte Carlo methods to forecast error statistics", *Journal of Geophysical Research* 99, 10143–10162, 1994.
- E. N. Lorenz, "Predictability: a problem partly solved", *ECMWF Seminar on Predictability*, 1996.
- G. Gaspari and S. E. Cohn, "Construction of correlation functions in two and three dimensions", *Quarterly Journal of the Royal Meteorological Society* 125, 723–757, 1999.

**Graph neural networks (15)**
- T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez and P. W. Battaglia, "Learning mesh-based simulation with graph networks", *ICLR*, 2021. arXiv:2010.03409.
- A. Sanchez-Gonzalez et al., "Learning to simulate complex physics with graph networks", *ICML*, 2020. arXiv:2002.09405.
- M. Fey and J. E. Lenssen, "Fast graph representation learning with PyTorch Geometric", 2019. arXiv:1903.02428.

**Symbolic regression (17)**
- S.-M. Udrescu and M. Tegmark, "AI Feynman: A physics-inspired method for symbolic regression", *Science Advances* 6, eaay2631, 2020. arXiv:1905.11481.
- M. Cranmer, "Interpretable machine learning for science with PySR and SymbolicRegression.jl", 2023. arXiv:2305.01582.
- M. Cranmer et al., "Discovering symbolic models from deep learning with inductive biases", *NeurIPS*, 2020. arXiv:2006.11287.
- gplearn: https://gplearn.readthedocs.io

**Symmetry (18)**
- S. Greydanus, M. Dzamba and J. Yosinski, "Hamiltonian neural networks", *NeurIPS*, 2019. arXiv:1906.01563.
- K. T. Schütt et al., "SchNet: A continuous-filter convolutional neural network for modeling quantum interactions", *NeurIPS*, 2017.
- S. Batzner et al., "E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials", *Nature Communications* 13, 2453, 2022.
- I. Batatia et al., "MACE: Higher order equivariant message passing neural networks for fast and accurate force fields", *NeurIPS*, 2022.

**Spectral analysis and vibration (19)**
- J. S. Bendat and A. G. Piersol, *Random Data: Analysis and Measurement Procedures*, 4th ed., Wiley, 2010.
- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra", *IEEE Transactions on Audio and Electroacoustics* 15, 70–73, 1967.
- R. B. Randall, *Vibration-based Condition Monitoring*, Wiley, 2011.

**Generative models (20)**
- J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan and S. Ganguli, "Deep unsupervised learning using nonequilibrium thermodynamics", *ICML*, 2015. arXiv:1503.03585.
- L. Dinh, J. Sohl-Dickstein and S. Bengio, "Density estimation using Real NVP", *ICLR*, 2017. arXiv:1605.08803.
- J. Ho, A. Jain and P. Abbeel, "Denoising diffusion probabilistic models", *NeurIPS*, 2020. arXiv:2006.11239.
- Y. Song et al., "Score-based generative modeling through stochastic differential equations", *ICLR*, 2021. arXiv:2011.13456.
- Y. Lipman et al., "Flow matching for generative modeling", *ICLR*, 2023. arXiv:2210.02747.
- F. Noé, S. Olsson, J. Köhler and H. Wu, "Boltzmann generators: Sampling equilibrium states of many-body systems with deep learning", *Science* 365, eaaw1147, 2019.
- I. Price et al., "Probabilistic weather forecasting with machine learning" (GenCast), *Nature*, 2025.
- T. Gneiting and A. E. Raftery, "Strictly proper scoring rules, prediction, and estimation", *Journal of the American Statistical Association* 102, 359–378, 2007.

## License

Released under the [MIT License](LICENSE). You're free to use, adapt and share this material, including in courses, as long as the copyright notice is kept. If you use it, please also cite the original papers for the methods.
