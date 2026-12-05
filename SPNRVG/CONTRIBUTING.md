# Contributing

Run `python -m unittest discover -s tests -v` and `python -m ruff check src tests scripts`
before submitting a change. Add focused tests when modifying gradients, timestep
mapping, latent scaling, sampling dtype, resume behavior, or metric definitions.

Keep large data and checkpoints out of Git. Provide a small reproducible example,
resolved configuration, relevant package versions, and a traceback when reporting
a bug. Remove credentials and private paths from shared logs.

Changes to evaluation preprocessing or feature extractors define a new protocol.
Do not reuse cached scores or relabel old results as measurements of the new code.
Report uncertainty at the appropriate unit and keep generation seeds distinct
from independent training repetitions.
