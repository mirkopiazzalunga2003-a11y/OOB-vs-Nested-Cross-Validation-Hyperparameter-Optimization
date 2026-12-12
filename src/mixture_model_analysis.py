# mixture models

# data comes from the script "Analysis_of_metrics.py"
# this is only a demo to review

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import expit, logsumexp


# Create one row per dataset and one column per repetition
data_df = (
    df_test
    .groupby("dataset")["difference"]
    .apply(lambda x: x.to_numpy())
)

data = np.stack(data_df.to_numpy())

dataset_names = data_df.index

# Check the data structure
assert np.isfinite(data).all()
assert data.shape[0] == 10
assert data.shape[1] == 50

D, n = data.shape

# Calculate sufficient statistics
sample_means = data.mean(axis=1)
within_ss = ((data - sample_means[:, None]) ** 2).sum(axis=1)

def component_loglik(means, within_ss, n, eta, tau2, sigma2):
    return (
        -0.5 * n * np.log(2 * np.pi)
        -0.5 * (n - 1) * np.log(sigma2)
        -0.5 * np.log(sigma2 + n * tau2)
        -0.5 * within_ss / sigma2
        -0.5 * n * (means - eta) ** 2 / (sigma2 + n * tau2)
    )

# algo EM 
def fit_model(data, K, n_starts=10, seed=123, max_iter=1000, tol=1e-8):
    D, n = data.shape

    means = data.mean(axis=1)
    within_ss = ((data - means[:, None]) ** 2).sum(axis=1)

    pooled_sigma2 = within_ss.sum() / (D * (n - 1))
    mean_sd = max(means.std(ddof=1), 0.01)

    limit = 1e-8

    log_sigma = np.log(pooled_sigma2)
    rng = np.random.default_rng(seed)

    # Initialize parameters
    starts = []

    for _ in range(n_starts if K > 1 else 1):

        initial_means = rng.choice(means, size=K, replace=True)
        initial_means.sort()

        start = [
            log_sigma,
            *initial_means,
            *[np.log(mean_sd**2 + 0.01)] * K
        ]

        if K > 1:
            start.append(0.0)

        starts.append(start)

    results = []

    for start in starts:

        sigma2 = np.exp(start[0])
        eta = np.array(start[1:1 + K])
        tau2 = np.exp(start[1 + K:1 + 2 * K])

        if K == 1:
            pi = np.array([1.0])
        else:
            pi = np.full(K, 1 / K)

        old_ll = -np.inf

        for iteration in range(max_iter):

            # E-step
            log_components = np.array([
                np.log(pi[k]) + component_loglik(
                    means, within_ss, n,
                    eta[k], tau2[k], sigma2
                )
                for k in range(K)
            ])

            log_norm = logsumexp(log_components, axis=0)

            responsibilities = np.exp(
                log_components - log_norm
            )

            # Posterior moments
            posterior_var = (
                tau2 * sigma2 / (sigma2 + n * tau2)
            )

            posterior_mean = (
                sigma2 * eta[:, None]
                + n * tau2[:, None] * means[None, :]
            ) / (sigma2 + n * tau2[:, None])

            # M-step
            Nk = responsibilities.sum(axis=1)

            if np.any(Nk < 1e-8):
                break

            pi_new = Nk / D

            eta_new = (
                responsibilities * posterior_mean
            ).sum(axis=1) / Nk

            tau2_new = (
                responsibilities * (
                    posterior_var[:, None]
                    + (posterior_mean - eta_new[:, None]) ** 2
                )
            ).sum(axis=1) / Nk

            tau2_new = np.clip(tau2_new, limit, 2.0)

            sigma2_new = np.sum(
                responsibilities * (
                    within_ss[None, :]
                    + n * (
                        (means[None, :] - posterior_mean) ** 2
                        + posterior_var[:, None]
                    )
                )
            ) / (D * n)

            sigma2_new = np.clip(sigma2_new, limit, 2.0)

            # Update
            eta = eta_new
            tau2 = tau2_new
            sigma2 = sigma2_new
            pi = pi_new

            ll = np.sum(log_norm)

            if abs(ll - old_ll) < tol * (1 + abs(old_ll)):
                break

            old_ll = ll

        # Final log-likelihood
        log_components = np.array([
            np.log(pi[k]) + component_loglik(
                means, within_ss, n,
                eta[k], tau2[k], sigma2
            )
            for k in range(K)
        ])

        ll = np.sum(logsumexp(log_components, axis=0))

        if np.isfinite(ll):

            # Sort components by their means
            order = np.argsort(eta)

            eta = eta[order]
            tau2 = tau2[order]
            pi = pi[order]

            parameters = np.concatenate([
                [np.log(sigma2)],
                eta,
                np.log(tau2),
                [np.log(pi[0] / pi[-1])] if K > 1 else []
            ])

            results.append({
                "loglik": ll,
                "parameters": parameters,
                "success": True
            })

    if not results:
        raise RuntimeError(f"EM failed for K={K}")

    best = max(results, key=lambda x: x["loglik"])

    return {
        "K": K,
        "loglik": best["loglik"],
        "parameters": best["parameters"],
        "success": best["success"]
    }


fit_1 = fit_model(data, K=1)

fit_2 = fit_model(data, K=2, n_starts=100)

fit_3 = fit_model(data, K=3, n_starts=100)
print("Model K=1")
print(fit_1)

print("\nModel K=2")
print(fit_2)

print("\nModel K=3")
print(fit_3)

ll_1 = fit_1["loglik"]
ll_2 = fit_2["loglik"]
ll_3 = fit_3["loglik"]

p_1 = 3
p_2 = 6
p_3 = 9

aic_1 = -2 * ll_1 + 2 * p_1
aic_2 = -2 * ll_2 + 2 * p_2
aic_3 = -2 * ll_3 + 2 * p_3

bic_1 = -2 * ll_1 + p_1 * np.log(D)
bic_2 = -2 * ll_2 + p_2 * np.log(D)
bic_3 = -2 * ll_3 + p_3 * np.log(D)

print(f"AIC K=1: {aic_1:.4f}")
print(f"AIC K=2: {aic_2:.4f}")
print(f"AIC K=3: {bic_3:.4f}")

print(f"BIC K=1: {bic_1:.4f}")
print(f"BIC K=2: {bic_2:.4f}")
print(f"BIC K=3: {bic_3:.4f}")

# mean difference
grouped = df_test.groupby("dataset")["difference"]
g = pd.DataFrame()
g["mean"] = grouped.mean()
g["st"] = grouped.std()
g

# appartenenza al gruppo 
# Extract estimated parameters
par = fit_2["parameters"]

sigma2 = np.exp(par[0])

eta1 = par[1]
eta2 = par[2]

tau1_2 = np.exp(par[3])
tau2_2 = np.exp(par[4])

pi = expit(par[5])

# Calculate component log-likelihoods
ll1 = component_loglik(
    sample_means, within_ss, n,
    eta1, tau1_2, sigma2
)

ll2 = component_loglik(
    sample_means, within_ss, n,
    eta2, tau2_2, sigma2
)

# Calculate membership probabilities
log_p1 = np.log(pi) + ll1
log_p2 = np.log1p(-pi) + ll2

denominator = logsumexp(
    np.vstack([log_p1, log_p2]),
    axis=0
)

prob_1 = np.exp(log_p1 - denominator)
prob_2 = np.exp(log_p2 - denominator)

# Assign the most likely component
results = pd.DataFrame({
    "dataset": dataset_names,
    "mean_difference": sample_means,
    "prob_K1": prob_1,
    "prob_K2": prob_2,
    "assigned_group": np.where(prob_1 > prob_2, 1, 2)
})

results = results.sort_values("assigned_group")

print(results)

print("Component means:")
print("eta_1:", eta1)
print("eta_2:", eta2)

print("\nComponent variances:")
print("tau_1^2:", tau1_2)
print("tau_2^2:", tau2_2)

print("\nMixture weights:")
print("pi_1:", pi)
print("pi_2:", 1 - pi)

print("Variance of dataset means:", np.var(sample_means, ddof=1))
print("Standard deviation:", np.std(sample_means, ddof=1))

