import random
from typing import Any

import pytest

from propulate.population import Individual
from propulate.propagators import CrossoverSigmoid, RandomPointMutation

pytestmark = pytest.mark.mpi_skip


@pytest.mark.parametrize(
    ("loss_first", "loss_second", "expected_share_first"),
    [
        (0.0, 2.0, 0.881),  # 1st parent is better: sigmoid(2)
        (2.0, 0.0, 0.119),  # 2nd parent is better: 1 - sigmoid(2)
        (1.0, 1.0, 0.5),
    ],
)
def test_crossover_sigmoid_prefers_better_parent(loss_first: float, loss_second: float, expected_share_first: float) -> None:
    """Test that sigmoid crossover takes the better parent's traits with the documented Boltzmann probability."""
    num_traits = 5000
    limits = {f"x{i}": (0.0, 1.0) for i in range(num_traits)}
    first = Individual(dict.fromkeys(limits, 0.0), limits)
    second = Individual(dict.fromkeys(limits, 1.0), limits)
    first.loss = loss_first
    second.loss = loss_second

    child = CrossoverSigmoid(temperature=1.0, rng=random.Random(42))([first, second])

    share_first = sum(child[key] == 0.0 for key in limits) / num_traits
    assert share_first == pytest.approx(expected_share_first, abs=0.03)


def test_random_point_mutation_discrete_ordinal() -> None:
    """Test that random point mutation only picks given values for ordinal parameters with more than two values."""
    limits: dict[str, Any] = {"batch_size": (8, 16, 32, 64)}
    ind = Individual({"batch_size": 8}, limits)
    mutate = RandomPointMutation(limits, rng=random.Random(42))

    assert {mutate(ind)["batch_size"] for _ in range(100)} == set(limits["batch_size"])
