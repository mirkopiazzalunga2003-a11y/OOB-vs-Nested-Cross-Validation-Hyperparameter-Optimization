
# OOB vs Nested Cross-Validation: Hyperparameter Optimization in Random Forests

## Project Overview

This repository contains an experimental research project investigating the reliability of **Out-of-Bag (OOB) hyperparameter optimization** compared with **Nested Cross-Validation (Nested CV)** for Random Forest models.

The study aims to determine whether OOB-based optimization can identify hyperparameter configurations with predictive performance comparable to those selected through Nested CV, while requiring fewer computational resources and less energy.

The experiments are conducted across 10 Electronic Health Record (EHR) datasets, considering different dataset characteristics and computational settings.

## Research Question

**Under which dataset conditions can OOB-based hyperparameter optimization achieve predictive performance comparable to Nested CV, while reducing computational and energy costs?**

The central idea is to investigate whether differences in the estimation procedures affect the selection of hyperparameters and, consequently, the predictive performance of the resulting models.

## Experimental Design

For each dataset, the experiment follows three main steps:

1. **Data Splitting:** Divide the observations into a training set and an independent test set.
2. **Hyperparameter Optimization:** Apply two alternative optimization strategies to the training set:
   - **OOB Optimization:** Select hyperparameters using the Out-of-Bag error.
   - **Nested CV Optimization:** Select hyperparameters through an inner cross-validation procedure.
3. **Independent Evaluation:** Evaluate the resulting models on the same independent test set to compare their predictive performance.

The computational cost of both optimization strategies is also recorded, including execution time, energy consumption and CO₂ emissions.

## Research Objectives

The study focuses on four main aspects:

- **Predictive Performance:** Determine whether OOB optimization identifies configurations with test performance comparable to Nested CV.
- **Optimization Reliability:** Investigate whether both procedures identify similar high-quality hyperparameter configurations, despite possible differences in estimation bias and variability.
- **Computational Efficiency:** Compare the computational resources and energy required by the two optimization strategies.
- **Dataset Characteristics:** Examine how sample size, dimensionality, feature correlation and class imbalance influence the reliability of OOB-based optimization.

An additional aspect is the stability of hyperparameter selection across different random seeds, assessing how sensitive each optimization strategy is to randomness.

## Expected Contribution

The objective is not simply to establish whether OOB error provides an unbiased estimate of generalization performance. Instead, the study investigates whether OOB can still be a reliable **optimization criterion**, even when its error estimates exhibit bias.

In particular, the research aims to identify the conditions under which OOB optimization can achieve predictive results comparable to Nested CV at a lower computational and environmental cost.

## References

- Janitza, S. and Hornung, R. (2018). [On the overestimation of random forest's out-of-bag error](https://doi.org/10.1371/journal.pone.0201904). *PLOS ONE*.
- Probst, P., Wright, M. N. and Boulesteix, A.-L. (2019). [Hyperparameters and tuning strategies for random forest](https://doi.org/10.1002/widm.1301). *WIREs Data Mining and Knowledge Discovery*.
- Zhang, G. Y., Zhang, C. X. and Zhang, J. S. (2010). [Out-of-bag estimation of the optimal hyperparameter in SubBag ensemble method](https://doi.org/10.1080/03610918.2010.521277).
