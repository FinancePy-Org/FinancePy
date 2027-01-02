# Models
## Overview
This folder contains a range of models used in the various derivative pricing models implemented in the product folder. These include credit models for valuing portfolio credit products such as CDS Tranches, Monte-Carlo based models of stochastics processes used to value equity, FX and interest rate derivatives, and some generic implementations of models such as a tree-based Hull White model. Because the models are useful across a range of products, it is better to factor them out of the product/asset class categorisation as it avoids any unnecessary duplication. 

In addition we seek to make the interface to these models rely only on fast types such as floats and integers and Numpy arrays.

These modules hold all of the models used by FinancePy across asset classes. 

The general philosophy is to separate where possible product and models so that these models have as little product knowledge as possible. 

Also, Numba is used extensively, resulting in code speedups of between x 10 and x 100.

# Random Numbers and Reproducibility
A Monte Carlo function that is given a `seed` draws the same random numbers each time, whatever was priced before. A different seed gives different random numbers. Use a whole number between 0 and 2**32 - 1.

There is one exception:
* The generator in sobol.py is deterministic, so the seed has no effect on paths drawn from it.

Functions that draw in ordinary Python create their own generator from the seed, for example `np.random.default_rng(seed)`. They never call `np.random.seed` or `random.seed`, so the random numbers of the calling program are not affected. New functions should do the same.

Compiled functions that take a seed call `np.random.seed` or `random.seed`. There these have a different meaning:
* They set the random state that belongs to Numba. The global state of `np.random` and `random` in Python does not change.
* Numba keeps this state per thread and shares it between all compiled functions. If your own compiled functions draw from `np.random` or `random`, a compiled pricer called from the same thread can reset their random numbers too. Pass your functions a `np.random.Generator` instead, which the pricers do not touch.
* `FXDoubleOneTouchOption.value_mc` and `EquityVanillaOption.value_mc_numba_parallel` also seed the worker threads of Numba, so they can reset the random numbers of your parallel functions from any thread.
* A Generator gives different random numbers for the same seed, so changing the pricers to one would change existing prices.

A compiled function with `parallel=True` that draws inside `prange` gets random numbers that depend on how Numba splits the work between threads, so its value can change from call to call with the same seed. `get_gaussian_parallel` in parallel_rng.py draws the paths in blocks of 4,096, each seeded from the seed and its block number, so the random numbers are the same for any number of threads. `EquityVanillaOption.value_mc_numba_parallel` uses it; its value and standard error agree to rounding for different numbers of threads, since the sums of the parallel loops depend on how the paths are split. The block seeds of a call are all different, but distinct seeds of Numba's Mersenne Twister do not make provably independent streams. The docstring of parallel_rng.py explains this.

# Generic Arbitrage-Free Models
There are the following arbitrage-free models:
* black is Black's model for pricing forward starting contracts (in the forward measure) assuming the forward is lognormally distributed.
* black_shifted is Black's model for pricing forward starting contracts (in the forward measure) assuming the forward plus a shift is lognormally distributed. CHECK
* bachelier prices options assuming the underlying evolves according to a Gaussian (normal) process.
* sabr is a stochastic volatility model for forward values with a closed form approximate solution for the implied volatility. It is widely used for pricing European style interest rate options, specifically caps and floors and also swaptions.
* sabr_shifted is a stochastic volatility model for forward value with a closed form approximate solution for the implied volatility. It is widely used for pricing European style interest rate options, specifically caps and floors and also swaptions.

The following asset-specific models have been implemented:

# Equity Models
* heston_model 
* process_simulator

# Interest Rate Models

### Equilibrium Rate Models
There are two main short rate models.
* CIR is a short rate model where the randomness component is proportional to the square root of the short rate. This model implementation is not arbitrage-free across the term structure.
* Vasicek is a short rate model that assumes mean-reversion and normal volatility. It has a closed form solution for bond prices. It does not have the flexibility to fit a term structure of interest rates. For that you need to use the more flexible Hull-White model.

### Arbitrage Free Rate Models
* G2PlusPlus fits the initial discount curve with two correlated Gaussian short-rate factors. It provides exact conditional factor moments, zero-coupon bond prices given the two factors, and European call and put prices on zero-coupon bonds. It uses the supplied curve directly through df_t and does not require a lattice or numerical forward-rate derivatives. It also prices European swaptions, caps and floors through IborSwaption and IborCapFloor, and RatesModelCalibration can fit its five parameters to them.
* LMM is the lognormal Libor market model (BGM) in which each forward rate has a volatility that depends on the time left to its fixing and the correlation falls with the time between the fixings. It values caps and floors with Black's formula and European swaptions with Rebonato's approximation of the swap rate volatility, and can be calibrated to both with RatesModelCalibration.
* BKTree is a short rate model in which the log of the short rate follows a mean-reverting normal process. It refits the interest rate term structure. It is implemented as a trinomial tree and allows valuation of European and American-style rate-based options.
* HWTree is a short rate model in which the short rate follows a mean-reverting normal process. It fits the interest rate term structure. It is implemented as a trinomial tree and allows valuation of European and American-style rate-based options. It also implements Jamshidian's decomposition of the bond option for European options.
* bermudan_swaption_lsmc values Bermudan swaptions in the G2PlusPlus model by the least squares Monte Carlo of Longstaff and Schwartz.

# Credit Models
* GaussianCopula1F is a Gaussian copula one-factor model. This class includes functions that calculate the portfolio loss distribution. This is numerical but deterministic.
* GaussianCopulaLHP is a Gaussian copula one-factor model in the limit that the number of credits tends to infinity. This is an asymptotic analytical solution.
* GaussianCopula is a Gaussian copula model which is multifactor model. It has a Monte-Carlo implementation.
* GaussianCopulaBivariate is the Gaussian copula for two credits. It gives their joint survival probability and the distribution of the first default, including the limits of perfect positive and negative correlation.
* LossDbnBuilder calculates the loss distribution.
* MertonFirm is a model of the firm as proposed by Merton (1974).

# FX Models
