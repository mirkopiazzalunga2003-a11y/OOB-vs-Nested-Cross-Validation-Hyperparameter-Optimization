import numpy as np
import pandas as pd
from scipy.stats import t, invgamma, norm
import matplotlib.pyplot as plt

# others bayesian models with different absuptions
# in the comments there are the code to lunch in src/Analysis_of_metrics.py
# using the df_test optaining different posterior probabilities

def bayes_n_unknown_var(
    d,
    mu_0=0.0,
    kappa_0=1.0,
    alpha_0=2.0,
    beta_0=0.01
):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]

    n = len(d)
    d_mean = np.mean(d)

    # Posterior parameters
    kappa_n = kappa_0 + n

    mu_n = (
        kappa_0 * mu_0 + n * d_mean
    ) / kappa_n

    alpha_n = alpha_0 + n / 2

    beta_n = (
        beta_0
        + 0.5 * np.sum((d - d_mean) ** 2)
        + (kappa_0 * n / (2 * kappa_n))
        * (d_mean - mu_0) ** 2
    )

    # Posterior distributions
    posterior_sigma_sq = invgamma(
        a=alpha_n,
        scale=beta_n
    )

    posterior_mu = t(
        df=2 * alpha_n,
        loc=mu_n,
        scale=np.sqrt(beta_n / (alpha_n * kappa_n))
    )

    return {
        "n": n,
        "mu_n": mu_n,
        "kappa_n": kappa_n,
        "alpha_n": alpha_n,
        "beta_n": beta_n,
        "posterior_mu": posterior_mu,
        "posterior_sigma_sq": posterior_sigma_sq
    }

'''
# absumptions of: 
# normality of the difference 
# independence among observations ( weak, they are trained on the same dataset)
# variance of data known
results_known_var = bayes_n_known_var(
    d=df_test["difference"],
    mu_0=0.0,
    tau_0_sq=1)

posterior_mu_known_var = results_known_var["posterior"]

print("Posterior mean:", posterior_mu_known_var.mean())
print("Posterior standard deviation:", posterior_mu_known_var.std())
print("95% credible interval:", posterior_mu_known_var.interval(0.95))
'''

def bayes_n_known_var(
    d,
    mu_0=0.0,
    tau_0_sq=0.2**2,
    sigma_sq=None
):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]

    n = len(d)
    d_mean = np.mean(d)
    if sigma_sq is None:
        sigma_sq = np.var(d, ddof=1)

    # Posterior variance
    tau_n_sq = 1 / (1 / tau_0_sq + n / sigma_sq)

    # Posterior mean
    mu_n = tau_n_sq * (
        mu_0 / tau_0_sq + n * d_mean / sigma_sq
    )

    # Posterior standard deviation
    tau_n = np.sqrt(tau_n_sq)

    # Posterior distribution
    posterior = norm(loc=mu_n, scale=tau_n)

    return {
        "n": n,
        "d_mean": d_mean,
        "sigma_sq": sigma_sq,
        "mu_n": mu_n,
        "tau_n_sq": tau_n_sq,
        "tau_n": tau_n,
        "posterior": posterior
    }

'''
# absumptions of: 
# normality of the difference 
# independence among observations ( weak, they are trained on the same dataset)
# variance of data UNknown
results_unknown_var = bayes_n_unknown_var(
    d=df_test["difference"],
    mu_0=0.0,
    kappa_0=1.0,
    alpha_0=2.0,
    beta_0=0.01)

posterior_mu_unknown_var = results_unknown_var["posterior_mu"]
posterior_sigma_sq = results_unknown_var["posterior_sigma_sq"]

print("Posterior mean:", posterior_mu_unknown_var.mean())
print("Posterior std:", posterior_mu_unknown_var.std())
print("95% credible interval:",posterior_mu_unknown_var.interval(0.95))
'''

def correlation_sensitivity(
    d, 
    rho_values, 
    mu_0=0.0, 
    tau_0_sq=0.2**2, 
    rope=0.01, 
    sigma_sq=None
):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]

    n = len(d)
    if n < 2:
        raise ValueError("At least two observations are required.")
    if tau_0_sq <= 0:
        raise ValueError("tau_0_sq must be positive.")

    d_mean = np.mean(d)
    if sigma_sq is None:
        sigma_sq = np.var(d, ddof=1)
    if sigma_sq <= 0:
        raise ValueError("sigma_sq must be positive.")

    results = []
    distributions = []

    for rho in rho_values:
        if not (-1 / (n - 1) < rho < 1):
            raise ValueError(f"Invalid rho value: {rho}")

        # Effective sample size
        n_eff = n / (1 + (n - 1) * rho)

        # Posterior parameters
        tau_n_sq = 1 / (1 / tau_0_sq + n_eff / sigma_sq)
        mu_n = tau_n_sq * (mu_0 / tau_0_sq + n_eff * d_mean / sigma_sq)
        tau_n = np.sqrt(tau_n_sq)

        # Posterior distribution
        posterior = norm(loc=mu_n, scale=tau_n)
        lower, upper = posterior.interval(0.95)
        p_rope = posterior.cdf(rope) - posterior.cdf(-rope)

        results.append({
            "rho": rho,
            "n_eff": n_eff,
            "mu_n": mu_n,
            "tau_n": tau_n,
            "lower_95": lower,
            "upper_95": upper,
            "IC_width": upper - lower,
            "p_rope": p_rope
        })

        distributions.append(posterior)

    # Results table
    sensitivity = pd.DataFrame(results)

    # Posterior distributions plot
    x_min = min(p.ppf(0.001) for p in distributions)
    x_max = max(p.ppf(0.999) for p in distributions)
    x = np.linspace(x_min, x_max, 1000)

    fig, ax = plt.subplots(figsize=(10, 6))

    for rho, posterior, result in zip(rho_values, distributions, results):
        ax.plot(x, posterior.pdf(x), label=f"rho={rho:.2f} | mu={result['mu_n']:.3f} | tau={result['tau_n']:.3f}")

    ax.axvspan(-rope, rope, alpha=0.15, label=f"ROPE [-{rope:.3f}, {rope:.3f}]")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("mu_d")
    ax.set_ylabel("Posterior density")
    ax.set_title("Posterior distributions for different correlations")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    return sensitivity

'''
# analysis of different values of rho (correlation coefficient among observations)
from src.functions.bayesian_inference_functions import correlation_sensitivity

rho_values = [0.00, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]
delta = 0.01 
sensitivity = correlation_sensitivity(
    d=df_test["difference"],
    rho_values=rho_values,
    mu_0=0.0,
    tau_0_sq=1**2,
    rope= delta
)

print(sensitivity.round(4))
'''

