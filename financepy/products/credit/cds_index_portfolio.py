##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

print("Deprecation Warning: Use CDSPortfolio as CDSIndexPortfolio will be deprecated")

from .cds_portfolio import CDSPortfolio

CDSIndexPortfolio = CDSPortfolio
