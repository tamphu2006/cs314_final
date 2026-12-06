
from bayesian import bayesian_update

prior = {
    "D1": 0.5,
    "D2": 0.3,
    "D3": 0.2
}

# Test specifications
tests = {
    "T1": {
        "p_positive": {
            "D1": 0.86,
            "D2": 0.20,
            "D3": 0.18
        }
    },
    "T4": {
        "p_positive": {
            "D1": 0.72,
            "D2": 0.50,
            "D3": 0.40
        }
    }
}

# First test: T1 positive
posterior_1 = bayesian_update(prior, tests["T1"], result=1)

print("After T1 positive:")
print(posterior_1)

# Second test: T4 negative
posterior_2 = bayesian_update(posterior_1, tests["T4"], result=0)

print("\nAfter T4 negative:")
print(posterior_2)

print("\nSum:", sum(posterior_2.values()))
