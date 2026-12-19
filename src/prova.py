
# Set prior hyperparameters (provisional values)
mu_low = -1
mu_up = 1

tau2_low = 0
tau2_up = 1000*0.01  # sd of mean across datasets

sigma_i_low = 0
sigma_i_up = 1000*0.1 #mean of std across datasets 

# prior expectancy of rho= 1/5  k folds

alpha_rho = 2
beta_rho = 8

alpha_v_low = 0.5
alpha_v_up = 5

beta_b_low = 0.05
beta_b_up = 0.15

# Define the hierarchical Bayesian model
with pm.Model() as model:

    # Global mean of the dataset-specific effects
    mu = pm.Uniform("mu",lower = mu_low, upper = mu_up)
    
    # Dataset-specific variances
    tau2 = pm.Uniform("tau2",lower = tau2_low, upper = tau2_up)
    
    alpha_v = pm.Uniform("alpha_v",lower = alpha_v_low, upper = alpha_v_up)
    beta_v = pm.Uniform("beta_v",lower = beta_b_low, upper = beta_b_up)

    v = pm.InverseGamma("v", alpha = alpha_v, beta = beta_v)

    # Construct dataset-specific means
    mu_i = pm.StudentT("mu_i",mu=mu,sigma = pt.sqrt(tau2),nu=v, shape = D)
    
    # Dataset-specific variances
    sigma2_i = pm.Uniform("sigma2_i",lower = sigma_i_low, upper = sigma_i_up, shape = D)

    rho = pm.Beta("rho",alpha=alpha_rho,beta=beta_rho)

    # Build dataset-specific correlation matrices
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
