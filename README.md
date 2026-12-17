# pyPSO

A compact Python implementation of Particle Swarm Optimization (PSO) for continuous optimization problems. The repository contains a reusable PSO class and a runnable example that minimizes a sum-of-squares objective.

## Requirements

- Python 3
- NumPy

Install NumPy in your environment:

```bash
python -m pip install numpy
```

## Repository layout

```text
pyPSO/
├── clsPSO.py   # Particle, global-best state, and PSO implementation
├── PSO.py      # Runnable example
├── README.md
└── LICENSE
```

## Run the example

Run the example from the repository root:

```bash
python PSO.py
```

The example minimizes:

```python
def fit(x):
    return np.sum(x ** 2)
```

It uses five dimensions, a swarm of 25 particles, 50 iterations, and bounds each coordinate to [-10, 10]. The program prints the iteration progress, configuration, and best solution found.

## Use the PSO class

The implementation is in `clsPSO.py`. A minimal example:

```python
import numpy as np
from clsPSO import PSO

def objective(position):
    return np.sum(position ** 2)

optimizer = PSO(
    fitness_function=objective,
    dimension=5,
    swarm_size=25,
    w_damp=0.9,
    c1=2,
    c2=2,
    max_iter=50,
    problem_type="min",
    x_min=-10,
    x_max=10,
)

optimizer.run()
print(optimizer.global_best_particle.fitness)
print(optimizer.global_best_particle.position)
```

### Constructor parameters

| Parameter | Meaning |
| --- | --- |
| `fitness_function` | Callable that receives a NumPy position vector and returns its fitness value. |
| `dimension` | Number of decision variables. |
| `swarm_size` | Number of particles (default: 10). |
| `w_damp` | Multiplicative damping factor for inertia weight (default: 0.9). |
| `c1`, `c2` | Cognitive and social acceleration coefficients (default: 2 each). |
| `max_iter` | Number of optimization iterations (default: 100). |
| `problem_type` | `"min"` or `"max"` (default: `"min"`). |
| `x_min`, `x_max` | Scalar lower and upper bounds applied to every coordinate. |

The objective function should return a scalar value. The implementation uses NumPy arrays for particle positions and velocities.

## Important implementation note

The current implementation stores the objective function, dimension, and problem type as class-level state on `PSO`. As a result, running multiple optimizer instances with different configurations in the same Python process can cause them to interfere with one another. Use one active configuration at a time until that design is refactored.

## Tests

No automated test suite is currently included. The runnable example can be used as a basic smoke test, but it does not replace deterministic unit tests.

## License

This project is distributed under the GNU General Public License v3.0. See [LICENSE](LICENSE).
