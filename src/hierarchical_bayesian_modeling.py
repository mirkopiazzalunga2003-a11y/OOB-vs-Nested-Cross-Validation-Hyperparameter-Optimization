pip install pytensor
pip install arviz

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import pickle

# hierarchical bayesian - demo 

# analysis of metrics 
metric = "MCC"

# Prepare the data: one row per dataset and 50 repetitions per row
datasets = df_test["dataset"].unique()

Y = np.stack([
    df_test.loc[df_test["dataset"] == dataset, "difference"].to_numpy()
    for dataset in datasets
])

D, m = Y.shape


# Set prior hyperparameters (provisional values)
mu_d = 0.0
sigma_d = 0.05

alpha_k = 2
beta_k = 0.2

a_rho = 1
b_rho = 4

alpha_sigma = 4
beta_sigma = 0.005

sigma_tau = 0.01

alpha_tau = 4
beta_tau = 0.0003
# inv gamma tau parameters choose to have the same expected value as an half normal with 0.01

# Define the hierarchical Bayesian model
with pm.Model() as model:

    # Global mean of the dataset-specific effects
    mu = pm.Normal("mu", mu=mu_d, sigma=sigma_d)
    
    '''
    # Between-dataset standard deviation
    tau = pm.HalfNormal("tau",sigma=sigma_tau)

    # Between-dataset variance
    tau2 = pm.Deterministic("tau2",tau**2)
    '''

    # Dataset-specific variances
    tau2 = pm.InverseGamma("tau2",
        alpha=alpha_tau,
        beta=beta_tau
    )

    '''
    # Dataset-specific means
    mu_i = pm.Normal(
        "mu_i",
        mu=mu,
        sigma=pt.sqrt(tau2),
        shape=D
    )
    '''
    # for better numerical examples
    # Sample standardized dataset-specific effects
    z_i = pm.Normal("z_i", mu=0, sigma=1, shape=D)

    # Construct dataset-specific means
    mu_i = pm.Deterministic("mu_i",
        mu + pt.sqrt(tau2) * z_i)
    
    # Dataset-specific variances
    sigma2_i = pm.InverseGamma("sigma2_i",
        alpha=alpha_sigma,
        beta=beta_sigma,
        shape=D
    )

    # Global mean correlation
    rho_mean = pm.Beta("rho_mean",
        alpha=a_rho,
        beta=b_rho
    )

    # Concentration of dataset-specific correlations
    rho_concentration = pm.Gamma("rho_concentration",
        alpha=alpha_k,
        beta=beta_k
    )

    # Dataset-specific correlations
    rho_i = pm.Beta("rho_i",
        alpha=rho_mean * rho_concentration,
        beta=(1 - rho_mean) * rho_concentration,
        shape=D
    )

    # Build dataset-specific correlation matrices
    R = ((1 - rho_i[:, None, None]) * pt.eye(m)
        + rho_i[:, None, None] * pt.ones((m, m)))

    # Build covariance matrices
    Sigma = sigma2_i[:, None, None] * R

    # Model the 50 observations jointly for each dataset
    y_obs = pm.MvNormal("y_obs",
        mu=mu_i[:, None] * pt.ones((1, m)),
        cov=Sigma,observed=Y)

    # sample from posterior
    idata = pm.sample(
        # number of samples for each chain
        draws=2000,
        # number of samples to tune the posterior before sampling from it
        tune=2000,
        # number of chain 
        chains=4,
        # number of cpus
        cores=4,
        # acceptance rate to define the dimension path 
        target_accept=0.95,
        # return the output for as arivz
        return_inferencedata=True, 

        random_seed=123,
        )

# save hierarchical bayesian fit data
with open(f"results/bayesian_inference/{metric}_hierarchical_model.pkl", "wb") as f:
    pickle.dump(idata, f)

# open data
with open(f"results/bayesian_inference/{metric}_hierarchical_model.pkl", "rb") as f:
    idata = pickle.load(f)


# Summarize posterior estimates 
summary_est = az.summary(
        idata,
        var_names=["mu", "tau2", "mu_i", "sigma2_i","rho_i"],
        ci_prob=0.95, 
        round_to=4)
print(summary_est)

# diagnostic to check the convergence 
summary = az.summary(
    idata,
    var_names=["mu", "mu_i", "tau2", "sigma2_i", "rho_concentration","rho_i"],
    kind="diagnostics"
)

# R_hat better closer to 1, worse going upper 1.01
# ess bulk, number of independent samples in the center of the distribution 
# ess tail, number of independent samples in the tails
print("Convergence diagnostics:")
print(summary[["ess_bulk", "ess_tail", "r_hat"]])

# Inspect the sampling traces
az.plot_trace(
    idata,
    var_names=["mu"]
)
plt.tight_layout()
plt.show()

# inspect plot pairs
az.plot_pair(
    idata,
    var_names=["mu", "tau2"]
)

# ------------posterior predictive check ------------------------
# Generate replicated datasets from the posterior
with model:
    pm.sample_posterior_predictive(
        idata,
        extend_inferencedata=True,
        random_seed=123
    )

# Compare observed and replicated data
az.plot_ppc_dist(
    idata,
    var_names=["y_obs"],
    num_samples=100
)

plt.tight_layout()
plt.show()


# looking the differences between data distribution and posterior distribution
# Empirical dataset means
empirical_means = (
    df_test.groupby("dataset")["difference"]
    .mean()
    .reindex(datasets)
)

mu_samples = idata.posterior["mu"].values.flatten()
tau_samples = np.sqrt(idata.posterior["tau2"].values.flatten())

# values from predictive distribution
rng = np.random.default_rng(123)
mu_new = rng.normal(
    loc=mu_samples,
    scale=tau_samples
)

# Empirical distribution
x_emp = empirical_means.values
kde_emp = gaussian_kde(x_emp)

# Hierarchical predictive distribution
from scipy.stats import gaussian_kde
kde_pred = gaussian_kde(mu_new)

# Common evaluation grid
x = np.linspace(
    min(x_emp.min(), mu_new.min()),
    max(x_emp.max(), mu_new.max()),
    500
)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x, kde_emp(x), label="Empirical dataset means")
ax.plot(x, kde_pred(x), label="Hierarchical predictive distribution")

ax.axvline(0, color="grey", linestyle="--")
ax.set_xlabel("Mean difference (NCV - OOB)")
ax.set_ylabel("Density")
ax.set_title("Between-dataset heterogeneity")
ax.legend()

plt.tight_layout()
plt.show()

# questo chart mostra principalmente 2 cose interessanti: 
# 1 distribuzione posterior ha più dispersione in quanto la struttura dell'inferenza ha correlazione 
# 2 la distribuzione empirica porta effettivamente a misture di modelli


# ---------- COMPARISION OF VARIANCE BETWEEN OBSERVED AND POSTERIOR ----------------
# SIGMA^2 i 
# Calculate observed standard deviations by dataset
observed_sd = np.std(Y, axis=1)
# Calculate replicated standard deviations by dataset
replicated_sd = (
    idata.posterior_predictive["y_obs"]
    .values
    .std(axis=3)
)
# Summarize posterior predictive standard deviations
predicted_sd_median = np.median(replicated_sd, axis=(0, 1))
predicted_sd_lower = np.quantile(replicated_sd, 0.025, axis=(0, 1))
predicted_sd_upper = np.quantile(replicated_sd, 0.975, axis=(0, 1))

comparison = pd.DataFrame({
    "dataset": df_test["dataset"].drop_duplicates().values,
    "observed_sd": observed_sd,
    "predicted_sd_median": predicted_sd_median,
    "predicted_sd_lower": predicted_sd_lower,
    "predicted_sd_upper": predicted_sd_upper
})
print(comparison)

# MU i
# Calculate posterior summaries for dataset means
mu_i_samples = idata.posterior["mu_i"].values
mu_i_median = np.median(mu_i_samples, axis=(0, 1))

mu_i_lower = np.quantile(
    mu_i_samples, 0.025, axis=(0, 1)
)

mu_i_upper = np.quantile(
    mu_i_samples, 0.975, axis=(0, 1)
)

observed_means = Y.mean(axis=1)

comparison_means = pd.DataFrame({
    "dataset": df_test["dataset"].drop_duplicates().values,
    "observed_mean": observed_means,
    "posterior_mu_median": mu_i_median,
    "posterior_mu_lower": mu_i_lower,
    "posterior_mu_upper": mu_i_upper
})

print(comparison_means)

# TAU^2
# Calculate observed means by dataset
observed_means = Y.mean(axis=1)
# Calculate replicated means by dataset
replicated_means = (
    idata.posterior_predictive["y_obs"]
    .values
    .mean(axis=3)
)
# Calculate standard deviation across datasets
observed_between_sd = np.std(observed_means, ddof=1)

predicted_between_sd = np.std(
    replicated_means,
    axis=2,
    ddof=1
)
print("Observed between-dataset SD:", observed_between_sd)
print("Predicted between-dataset SD median:",
      np.median(predicted_between_sd))
print("Predicted between-dataset SD 95% interval:",
      np.quantile(predicted_between_sd, [0.025, 0.975]))

latent_between_sd = np.std(
    mu_i_samples,
    axis=2,
    ddof=1
)

print("Latent between-dataset SD:")
print("Median:", np.median(latent_between_sd))
print("95% interval:", np.quantile(
    latent_between_sd, [0.025, 0.975]
))


# --------------- validate prior parameters ------------------------

# for mu 
mu_samples = idata.posterior["mu"].values.flatten()

median = np.median(mu_samples)
lower, upper = np.quantile(mu_samples, [0.025, 0.975])

plt.figure(figsize=(8, 5))

plt.hist(mu_samples, bins=50, density=True, color="gray")

plt.axvline(median, linestyle="--", label=f"Median = {median:.4f}")
plt.axvline(lower, linestyle=":", label=f"95% HDI limits")
plt.axvline(upper, linestyle=":")

plt.axvline(0, color="black", linewidth=1)

plt.xlabel(r"$\mu$")
plt.ylabel("Posterior density")
plt.title("Posterior distribution of global mean")
plt.legend()
plt.tight_layout()
plt.show()

print(f"Posterior median: {median:.4f}")
print(f"95% credible interval: [{lower:.4f}, {upper:.4f}]")

# per mu i
mu_i_samples = idata.posterior["mu_i"].values

# Calculate posterior medians and credible intervals
medians = np.median(mu_i_samples, axis=(0, 1))
lower = np.quantile(mu_i_samples, 0.025, axis=(0, 1))
upper = np.quantile(mu_i_samples, 0.975, axis=(0, 1))

y = np.arange(len(medians))

plt.figure(figsize=(8, 6))

plt.errorbar(
    medians,
    y,
    xerr=[medians - lower, upper - medians],
    fmt="o",
    capsize=4
)

plt.axvline(0, linestyle="--", linewidth=1)
plt.yticks(y, datasets)
plt.xlabel(r"$\mu_i$")
plt.ylabel("Dataset")
plt.title("Posterior means by dataset (95% credible intervals)")
plt.tight_layout()
plt.show()

