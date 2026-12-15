# Method and assumptions

## Simulation

Sample the four inputs independently and uniformly (NumPy generator seed 17).

| Symbol | Variable | Unit | Domain |
|---|---|---|---|
| v | Cutting speed | m/min | 60–300 |
| f | Feed | mm/rev | 0.05–0.30 |
| a | Depth | mm | 0.2–2.0 |
| r | Nose radius | mm | 0.4–1.2 |

The illustrative response law is defined here for reproducibility. Its coefficients have not been identified from physical tests.

```text
g = 1000 f² / (32 r)                                    [µm]
nominal = g (1 + 0.65 exp(−(v−60)/64)) + 0.08 + 0.095 a^1.45 (v/160)^0.4
Ra = nominal exp(e),   e ~ Normal(0, 0.07²)
MRR = v f a                                             [cm³/min]
```

The factor of 1000 converting metres to millimetres cancels the conversion from cubic millimetres to cubic centimetres in MRR. The geometric term assumes an ideal circular nose. The simulation adds speed and depth dependence and multiplicative noise. It omits physical constraints, material-specific effects and wear.

## Regression

Permutation seed 9 fixes the train, validation, calibration and test partitions. No validation, calibration or test labels enter the weight fit. The validation set provides a separate diagnostic. Model settings are fixed. Residuals for bias are prediction minus observation.

- Linear and full quadratic least squares use an intercept. The hybrid regresses on [1, g, gs, gs², gs³, a, a², as] with s = (v − 180)/120.
- Forest: 48 bootstrap trees, three random candidate features per split, maximum depth 12. Boosting: 100 depth-four trees with squared loss, shrinkage 0.12 and unit L2 leaf penalty.
- RBF epsilon-SVR uses scaled coordinates, gamma 1.6, C = 12 and epsilon = 0.08 µm. A fixed 500 accelerated proximal iterations approximate the dual. There is no convergence certificate.
- The 4–12–8–1 network uses training-only standardization, tanh hidden layers, a linear output and 1,600 full-batch Adam updates at 0.01. This differs from MATLAB trainlm.
- A split conformal interval uses the 109th smallest absolute residual of 120 calibration samples. The half-width is 0.314 µm. On this test split 172/180 observations fall inside. The nominal 90% target is marginal under exchangeability. The plotted lower endpoint is clipped at zero for a nonnegative response. Coverage at optimizer-selected inputs is unknown.

## Interpretation

Interventional SHAP enumerates all 16 feature subsets. Absent features are replaced jointly from 64 training rows. Each marginal contribution receives weight 1 / (4 × choose(3, subset size)). The baseline and four effects reconstruct each prediction. See [row-level values](results/shap.csv). Mean absolute attribution is largest for feed. This is a property of this model and input distribution.

Sensitivity estimates the local derivative using centered differences clipped to the domain, then multiplies its mean absolute magnitude by 1% of the corresponding feature range. SHAP and sensitivity answer different questions. Neither establishes causality.

## Multi-objective search

Minimize predicted Ra and maximize estimated MRR. NSGA-II uses a population of 96, 70 generations and seed 7. Binary tournaments favor better rank, then greater crowding distance. Each coordinate uses a blend weight in [−0.2, 1.2] and has a 25% chance of Gaussian perturbation with standard deviation 7% of its range. Coordinates are clipped, duplicate candidates removed and survivors selected from the combined pool.

The [front](results/pareto.csv) is a stochastic approximation. Radius is continuous here. Because a larger radius improves the modelled finish without reducing MRR, the search tends toward the upper radius bound. The dashboard rounds candidates to slider resolution and rechecks the mean limit. The displayed optimum is limited to those candidates.

## Further reading

- Deb et al. (2002), [A fast and elitist multiobjective genetic algorithm: NSGA-II](https://doi.org/10.1109/4235.996017).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- Angelopoulos and Bates (2021), [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
