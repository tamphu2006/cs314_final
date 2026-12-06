
def bayesian_update(prior, test_spec, result):
    """
    Update disease probabilities after observing a test result.

    prior: dictionary of disease probabilities
    test_spec: dictionary containing p_positive for each disease
    result: 1 (positive) or 0 (negative)
    """

    # Step 1: Calculate likelihood for each disease
    likelihood = {}

    for disease, probability in prior.items():
        p_positive = test_spec["p_positive"][disease]

        if result == 1:
            likelihood[disease] = p_positive
        else:
            likelihood[disease] = 1 - p_positive

    # Step 2: Calculate unnormalized posterior
    unnormalized = {}

    for disease in prior:
        unnormalized[disease] = (
            prior[disease] * likelihood[disease]
        )

    # Step 3: Calculate normalization constant
    evidence = sum(unnormalized.values())

    # Step 4: Normalize posterior probabilities
    posterior = {
        disease: value / evidence
        for disease, value in unnormalized.items()
    }

    return posterior
