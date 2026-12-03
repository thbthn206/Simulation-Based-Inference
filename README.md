# Amortized Simulation-Based Inference (SBI) for Leaky Competing Accumulator Models

This repository contains the technical report and presentation slides for an amortized Bayesian inference pipeline built to evaluate competing double-response trigger mechanisms in speeded decision-making tasks.

## Overview
* **Problem:** Stochastic Differential Equation (SDE) cognitive models such as the 9-parameter **Leaky Competing Accumulator (LCA)** have analytically intractable likelihoods, making traditional MCMC fitting computationally prohibitive across multiple subjects and model variants.
* **Methodology:** Implemented an offline, amortized Simulation-Based Inference (SBI) pipeline using **BayesFlow 2.0.13** (DeepSet summary network with multi-head attention pooling + Conditional Coupling Flow inference network) on a **PyTorch / Keras 3** backend.
* **Scale & Validation:** Generated and validated **6 million simulated trials** ($20{,}000$ parameter draws $\times$ $300$ trials per mechanism) using Euler-Maruyama integration, prior predictive checks, parameter recovery ($r > 0.92$ for core decision parameters), and Simulation-Based Calibration (SBC).
* **Key Findings:** Empirical evaluation on lexical-decision data (Evans et al., 2020; $40{,}000$ total trials) revealed a **rate-vs.-shape trade-off** between the *primary* and *alternative* trigger rules and demonstrated through ablation studies that attention-pooled DeepSets capture rare-event signals ($1\text{--}3\%$) without handcrafted summary statistics.

## Repository Contents
* `Simulation Based Inference Report.pdf` – Full technical report covering the generative SDE model, neural architecture, SBC diagnostics, ablation study, and posterior predictive checks.
* `Simulation Based Inference Presentation.pdf` – Executive presentation slides summarizing the pipeline architecture, empirical findings, and diagnostic results.

## Tech Stack
`Python 3.12` · `BayesFlow 2.0.13` · `PyTorch 2.5` · `Keras 3` · `NumPy` · `SciPy` · `Matplotlib`
