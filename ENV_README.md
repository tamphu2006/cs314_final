# CS314 Final — Sequential synthetic medical testing

This package supplies a **fictional, fully specified environment** for sequential Bayesian decisions; these values are synthetic, not real diagnostic information. It does **not** supply belief updates, information gain, value-of-information policies, or optimal policies.

## Files
- `environment.json`: three hidden conditions, five available binary tests, condition priors, response probabilities, test costs, and diagnosis-loss matrix.
- `diagnosis_env.py`: reset/test/diagnose environment.
- `example_usage.py`: minimal demonstration of the interface.
- `test_environment.py`: smoke tests and consistency checks.

## Run
Python 3.9+; standard library only:

```bash
python example_usage.py
python -m unittest discover -p 'test_*.py' -v
```

## Model assumptions
At the beginning of each simulated patient, a hidden condition is sampled from `condition_priors`. Test outcomes are conditionally independent Bernoulli draws **given the condition**. Each test may be ordered at most once. Test outcomes and costs are known in `environment.json`; hidden conditions are revealed only after the agent diagnoses.

The matrix `misdiagnosis_loss[diagnosed][true]` measures the penalty for submitting the given diagnosis when the true condition is different. A correct diagnosis has zero loss. Some mistakes are more costly than others; take this into account when choosing the final diagnosis.

## API

```python
from diagnosis_env import DiagnosticEnv, load_config

env = DiagnosticEnv(load_config(), seed=42)
obs = env.reset()                    # optional: reset(condition="D2") for testing
obs, reward, done, info = env.step(("test", "T1"))
obs, reward, done, info = env.step(("diagnose", "D2"))
```

`obs` includes `test_results` (0/1), `available_tests`, `total_test_cost`, and `done`. Ordering a test returns immediate reward `-test_cost`. A final diagnosis returns `-diagnosis_loss` and terminates the episode; `info['total_loss']` then reports **test costs + diagnosis loss**. Consequently, the sum of all rewards is the negative total loss. There is no maximum number of tests beyond the five tests, and the agent may diagnose before any tests.

Agents must use observations only. As in other educational Python simulators, environment internals are not a security boundary; do not inspect the hidden state.

## Research directions
Compare random/nonadaptive testing, greedy information gain, cost-aware myopic expected loss reduction, and optionally globally optimal policies via dynamic programming. Report mean total loss (primary), accuracy, mean number of tests and costs across many patients, multiple random seeds, and variations in priors, test costs, or misdiagnosis losses. An expensive accurate test need not have the best value of information; information gain and Bayes risk are different objectives.

Reproducibility: include your seed(s) and any changes made to the public environment configuration.
