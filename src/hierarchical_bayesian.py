import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az

# hierarchical bayesian - demo 

# Prepare the data: one row per dataset and 50 repetitions per row
datasets = df_test["dataset"].unique()

Y = np.stack([
    df_test.loc[df_test["dataset"] == dataset, "difference"].to_numpy()
    for dataset in datasets
])

D, m = Y.shape
print("Data shape:", Y.shape)

# Set prior hyperparameters (provisional values)
sigma_d = 0.05

alpha_tau = 2
beta_tau = 0.002

alpha_sigma = 3
beta_sigma = 0.01

a_rho = 1.0
b_rho = 4.0

# Define the hierarchical Bayesian model
with pm.Model() as model:

    # Global mean of the dataset-specific effects
    mu = pm.Normal("mu", mu=0, sigma=sigma_d)

    # Between-dataset variance
    tau2 = pm.InverseGamma(
        "tau2",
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
    mu_i = pm.Deterministic(
        "mu_i",
        mu + pt.sqrt(tau2) * z_i
    )
    

    # Dataset-specific variances
    sigma2_i = pm.InverseGamma(
        "sigma2_i",
        alpha=alpha_sigma,
        beta=beta_sigma,
        shape=D
    )

    # Transform a Beta variable to the valid correlation interval
    '''
    u = pm.Beta("u", alpha=a_rho, beta=b_rho)

    rho = pm.Deterministic(
        "rho",
        -1 / (m - 1) + (m / (m - 1)) * u
    )
    '''
    rho = pm.Beta(
        "rho", alpha=a_rho, beta=b_rho
    )

    # Build the equicorrelation matrix
    R = (1 - rho) * pt.eye(m) + rho * pt.ones((m, m))

    # Build one covariance matrix for each dataset
    Sigma = sigma2_i[:, None, None] * R[None, :, :]

    # Model the 50 observations jointly for each dataset
    y_obs = pm.MvNormal(
        "y_obs",
        mu=mu_i[:, None] * pt.ones((1, m)),
        cov=Sigma,
        observed=Y)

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
        target_accept=0.90,
        # return the output for as arivz
        return_inferencedata=True, 

        random_seed=123,
        )



# Summarize posterior estimates and convergence diagnostics
summary = az.summary(
        idata,
        var_names=["mu", "tau2", "mu_i", "sigma2_i", "rho"],
        ci_prob=0.95, 
        round_to=4)
print(summary)

# Calculate the posterior probability that NCV performs better
mu_samples = idata.posterior["mu"].values.flatten()
prob_ncv_better = np.mean(mu_samples > 0)

print("P(mu > 0 | Y):", prob_ncv_better)


# inference to check the convergence 

# Check the total number of divergent transitions
divergences = int(idata.sample_stats["diverging"].sum().values)
print("Divergences:", divergences)

# Check the effective sample size
print("BFMI:", az.bfmi(idata))

# Inspect the sampling traces
az.plot_trace(
    idata,
    var_names=["mu", "tau2", "rho"]
)
plt.tight_layout()
plt.show()

# Inspect the rank plots across chains
az.plot_rank(
    idata,
    var_names=["mu", "tau2", "rho"]
)
plt.tight_layout()
plt.show()

# Inspect the energy distribution
az.plot_energy(idata)
plt.tight_layout()
plt.show()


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

# --------------- validate prior parameters ------------------------
print(prior_idata)
print(prior_idata.groups())


# Generate simulated data from the prior distributions
with model:
    prior_idata = pm.sample_prior_predictive(
        draws=1000,
        random_seed=123
    )

# Inspect the simulated observations
az.plot_ppc_dist(
    prior_idata,
    group="prior_predictive",
    var_names=["y_obs"],
    num_samples=100
)

plt.tight_layout()
plt.show()

# per p 
rho_samples = idata.posterior["rho"].values.flatten()

plt.figure(figsize=(8, 5))
plt.hist(rho_samples, bins=50, density=True)
plt.xlabel(r"$\rho$")
plt.ylabel("Posterior density")
plt.title("Posterior distribution of rho")
plt.show()

lower, upper = np.quantile(rho_samples, [0.025, 0.975])
median = np.median(rho_samples)

print(f"Posterior median: {median:.4f}")
print(f"95% credible interval: [{lower:.4f}, {upper:.4f}]")

# per t
tau2_samples = idata.posterior["tau2"].values.flatten()

plt.figure(figsize=(8, 5))
plt.hist(tau2_samples, bins=50, density=True)
plt.xlabel(r"$\tau^2$")
plt.ylabel("Posterior density")
plt.title("Posterior distribution of tau^2")
plt.show()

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