#Equity Products
This folder contains a set of Equity-related products. It includes:

## EquityVanillaOption
Handles simple European-style call and put options on a dividend paying stock with analytical and monte-carlo valuations.

## EquityAmericanOption
Handles America-style call and put options on a dividend paying stock with tree-based valuations.

## EquityAsianOption 
Handles call and put options where the payoff is determined by the average-stock price over some period before expiry.

## EquityBasketOption
Handles call and put options on a basket of assets, with an analytical and Monte-Carlo valuation according to Black-Scholes model.

## EquityCompoundOption
Handles options to choose to enter into a call or put option. Has an analytical valuation model for European style options and a tree model if either or both options are American style exercise.

## EquityCPPINote
Handles a note on a portfolio of a stock and a riskless bond that follows constant proportion portfolio insurance, with a guaranteed minimum payoff at maturity. Has a Monte-Carlo valuation, and an exact one if the exposure has no limit or one that is never reached. Both include the risk that the portfolio falls below its floor between two rebalancing dates.

## EquityDigitalOption
Handles European-style options to receive cash or nothing, or to receive the asset or nothing. Has an analytical valuation model for European style options.

## EquityFixedLookbackOption
Handles European-style options to receive the positive difference between the strike and the minimum (put) or maximum (call) of the stock price over the option life. 

## EquityFloatLookbackOption
Handles an equity option in which the strike of the option is not fixed but is set at expiry to equal the minimum stock price in the case of a call or the maximum stock price in the case of a put. In other words the buyer of the call gets to buy the asset at the lowest price over the period before expiry while the buyer of the put gets to sell the asset at the highest price before expiry. """
    
## EquityBarrierOption
Handles an option which either knocks-in or knocks-out if a specified barrier is crossed from above or below, resulting in owning or not owning a call or a put option. There are eight variations which are all valued.

## EquityRainbowOption
TBD

## EquityRangeNote
Handles a note that repays its notional and pays a coupon that accrues only for the observation dates on which the stock is inside a range. Has an analytical valuation as a strip of digital options, with each coupon discounted from its payment date.

## EquityVarianceSwap
TBD

Products that have not yet been implemented include:
* Power Options
* Ratchet Options
* Forward Start Options
* Log Options
