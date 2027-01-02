import importlib.util
import subprocess
import sys
import os

# Check and install required libraries
libraries = {
    "numpy": "numpy",
    "pandas": "pandas",
    "pymc": "pymc",
    "pytensor": "pytensor",
    "arviz": "arviz",
    "matplotlib": "matplotlib"
}

for library, package in libraries.items():

    if importlib.util.find_spec(library) is None:
        print(f"Installing {package}...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", package
        ])

# Import required libraries
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
import pickle


def fit_hierarchical_model(
    # dataframe with "dataset" and "difference" between two methods
    df_test,

    # number of k_fold used
    k_fold,

    # metric measured
    metric,

    # name of output file
    name,

    # determinism of rho or not, None = estimated
    rho = None,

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

    seed=123,
    output_dir="results/bayesian_inference"
):

    # Prepare the data
    datasets = df_test["dataset"].unique()

    Y = np.stack([
        df_test.loc[
            df_test["dataset"] == dataset, "difference"
        ].to_numpy()
        for dataset in datasets
    ])

    D, m = Y.shape

    if not np.isfinite(Y).all():
        raise ValueError("Y contains missing or infinite values.")

    if not np.all([
        len(df_test.loc[df_test["dataset"] == dataset]) == m
        for dataset in datasets
    ]):
        raise ValueError("Datasets must have the same number of observations.")

    # Set prior parameters
    # prior defined based on the paper : Benavoli et al.
    # Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis
    # https://jmlr.org/papers/volume18/16-305/16-305.pdf

    # mu prior, setted base on support of metric
    if metric == "MCC": 
        mu_low = -2
        mu_up = 2
    else : 
        mu_low = -1
        mu_up = 1

    # with value greater than 1, the distribution of mu will be concentrated at 0 
    a_mu = 1

    tau_low = 0
    tau_up = 1000 * np.std(Y.mean(axis=1), ddof=1)

    sigma_i_low = 0
    sigma_i_up = 1000 * Y.std(axis=1, ddof=1).mean()

    alpha_v_low = 0.5
    alpha_v_up = 5

    beta_b_low = 0.05
    beta_b_up = 0.15

    # Define the hierarchical Bayesian model
    with pm.Model() as model:

        # Global mean of the dataset-specific effects
        x_mu = pm.Beta("x_mu", alpha=a_mu, beta=a_mu)
        mu = pm.Deterministic(
            "mu",
            mu_low + (mu_up - mu_low) * x_mu
        )
                
        # Between-dataset standard deviation
        tau = pm.Uniform("tau",lower = tau_low, upper = tau_up)

        # Parameter of t student
        alpha_v = pm.Uniform("alpha_v",lower = alpha_v_low, upper = alpha_v_up)
        beta_v = pm.Uniform("beta_v",lower = beta_b_low, upper = beta_b_up)

        v = pm.InverseGamma("v", alpha = alpha_v, beta = beta_v)

        # Construct dataset-specific means
        # mu_i = pm.StudentT("mu_i",mu=mu,sigma = tau,nu=v, shape = D)
        
        # for a better convergence, the model still the same
        z = pm.StudentT("z",mu=0,sigma=1,nu=v,shape=D)

        mu_i = pm.Deterministic("mu_i",mu + tau * z)

        # Dataset-specific variances
        sigma_i = pm.Uniform("sigma_i",lower = sigma_i_low, upper = sigma_i_up, shape = D)

        sigma2_i = pm.Deterministic("sigma2_i", sigma_i**2)

        # Correlation within repetitions
        if rho is not None:
            R = (
                (1 - rho) * pt.eye(m)
                + rho * pt.ones((m, m))
            )
            R = pt.broadcast_to(R, (D, m, m))

        else:
            rho = pm.Uniform(
                "rho",
                lower=-1 / (m - 1),
                upper=1
            )

            R = (
                (1 - rho) * pt.eye(m)
                + rho * pt.ones((m, m))
            )
       
        # Build covariance matrices
        Sigma = sigma2_i[:, None, None] * R

        # Model the 50 observations jointly for each dataset
        y_obs = pm.MvNormal("y_obs",
            mu=mu_i[:, None] * pt.ones((1, m)),
            cov=Sigma,observed=Y)

        # Sample from posterior
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=cores,
            target_accept=target_accept,
            return_inferencedata=True,
            random_seed=seed
        )
    # Generate replicated datasets from the posterior for the posterior predictive check
    with model:
        pm.sample_posterior_predictive(
            idata,
            extend_inferencedata=True,
            random_seed=seed
        )

    # Save the posterior inference data
    output_path = os.path.abspath(output_dir)
    os.makedirs(output_path, exist_ok=True)

    file_path = os.path.join(
        output_path,
        f"{metric}_k{k_fold}_{name}.pkl"
    )

    with open(file_path, "wb") as f:
        pickle.dump(idata, f)

    print(f"Model saved successfully: {file_path}")

    return idata

# other info and code usefull for diagnostic 
'''
# ---------- COMPARISION OF VARIANCE BETWEEN OBSERVED AND POSTERIOR ----------------
# SIGMA^2 i 
# Calculate observed standard deviations by dataset
observed_sd = np.std(Y, axis=1)
# Calculate replicated standard deviations by dataset
with model:
    pm.sample_posterior_predictive(
        idata,
        extend_inferencedata=True,
        random_seed=123
    )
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

tau_samples = idata.posterior["tau"].values.flatten()

plt.figure(figsize=(8, 4))
plt.hist(tau_samples**2, bins=40, density=True)
plt.axvline(np.median(tau_samples)**2, linestyle="--", label="Posterior median")
plt.xlabel("tau")
plt.ylabel("Density")
plt.legend()
plt.show()

# RHO I 
rho_samples = idata.posterior["rho_i"].values

print("Posterior rho_i median:")
print(np.median(rho_samples, axis=(0, 1)))

print("Posterior rho_i 95% interval:")
print(np.quantile(rho_samples, [0.025, 0.975], axis=(0, 1)))

effective_n = 50 / (
    1 + 49 * rho_samples
)

print("Effective sample size median:")
print(np.median(effective_n, axis=(0, 1)))

# Plot posterior distributions of rho_i
rho_samples = idata.posterior["rho_i"].values

plt.figure(figsize=(10, 5))

for i, dataset in enumerate(datasets):
    samples = rho_samples[:, :, i].flatten()
    plt.hist(
        samples,
        bins=40,
        density=True,
        histtype="step",
        linewidth=1.5,
        label=dataset
    )

plt.axvline(0.25, color="black", linestyle="--", label="Prior mean")

plt.xlabel("rho_i")
plt.ylabel("Density")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()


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

plt.xlabel("mu")
plt.ylabel("Posterior density")
plt.title("Posterior distribution of global mean")
plt.legend()
plt.tight_layout()
plt.show()

print(f"Posterior median: {median:.4f}")
print(f"95% credible interval: [{lower:.4f}, {upper:.4f}]")

# for mu i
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
plt.xlabel("mu_i")
plt.ylabel("Dataset")
plt.title("Posterior means by dataset (95% credible intervals)")
plt.tight_layout()
plt.show()

'''


# spunti paper 
# - inserire valori p deterministici 
# - usare valori 
'''
#data rescaling, to have homogenous scale among all dsets
stdX = np.mean(np.std(diff,1)) #we scale all the data by the mean of the standard deviation of data sets
x = diff/stdX
rope=rope/stdX

#to avoid numerical problems with zero variance
for i in range(0,len(x)):
    if np.std(x[i,:])==0:
        x[i,:]=x[i,:]+np.random.normal(0,np.min(1/1000000000,np.abs(np.mean(x[i,:])/100000000)))
'''
# - vedi implementazione gerarchicahttps://github.com/BayesianTestsML/tutorial/blob/master/Python/bayesiantests.py