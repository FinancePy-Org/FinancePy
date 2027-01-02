# FinancePy Coding Agent Instructions

## General Philosophy

FinancePy is a financial mathematics library designed for
practitioners, researchers and students.

Code readability is a primary requirement.

The order of priorities is:

1. Mathematical and financial correctness.
2. Code readability.
3. Consistency with existing FinancePy conventions.
4. Numerical robustness.
5. Computational performance.
6. Brevity.

Do not sacrifice readability for brevity.

## Python Coding Style

- Follow the style of existing FinancePy classes.
- Use descriptive variable names.
- Use explicit loops in preference to list comprehensions.
- Avoid lambda functions.
- Avoid unnecessarily clever Python constructs.
- Avoid list comprehensions
- Prefer multiline conditionals starting with if _ else rather than single lines
- Avoid deeply nested expressions.
- Avoid unnecessary abstraction.
- Avoid unnecessary helper functions.
- Use intermediate variables to explain calculations.
- Use blank lines to group logically related statements.
- Separate validation, calculation and return statements.
- Use type annotations for public method arguments.
- Include docstrings for all public methods.
- Use FinancePy's standard method separator lines.
- Use FinError for financial input validation.
- Use label_to_string for class representations.
- Follow existing naming conventions.

## Return Statements

Do not return the result of a function call directly.
Do not perform calculations inside return statements.

Preferred:

```python
upfront = self.upfront(value_dt, discount_curve, spread)

price = 100.0 * (1.0 - upfront)

return price
```

Avoid:

```python
return 100.0 * (1.0 - self.upfront(value_dt, discount_curve, spread))
```

## Financial Calculations

- Make the financial meaning of calculations apparent.
- Use variable names consistent with financial terminology.
- Separate mathematical steps using blank lines.
- Document assumptions and approximations.
- State the units of inputs and outputs.
- Distinguish between clean and dirty values.
- Document payment and position sign conventions.
- Reuse existing FinancePy valuation functionality.
- Avoid duplicating existing pricing algorithms.

## Performance

- Use NumPy and Numba where appropriate.
- Prefer readable numerical algorithms.
- Benchmark significant performance changes.
- Exclude Numba compilation time from execution benchmarks.
- Do not introduce complexity for marginal performance gains.
- Do not relax numerical tolerances without justification.

## Scope of Changes

- Make the smallest coherent change required.
- Do not refactor unrelated code.
- Do not rename public methods without approval.
- Do not change existing public interfaces without approval.
- Do not introduce new dependencies without approval.
- Do not reformat unrelated files.
- Preserve backwards compatibility wherever possible.

## Testing

- Add unit tests for new functionality.
- Add regression tests where appropriate.
- Test financial identities and limiting cases.
- Test invalid inputs.
- Run the relevant existing tests.
- Do not modify expected regression results simply to
  make tests pass.
- Explain any changes in numerical results.
- Never claim that tests have passed unless they were run.

## Pull Requests

- Keep pull requests focused on a single objective.
- Use a short descriptive title.
- Explain the problem being addressed.
- Explain the mathematical or financial approach.
- Summarise the implementation.
- Describe any changes to public interfaces.
- Report which tests were run and their results.
- Report performance comparisons where relevant.
- Identify any remaining limitations.
- Avoid unnecessary verbosity and promotional language.

Before submitting a pull request, review all changed code
for readability and consistency with FinancePy conventions.