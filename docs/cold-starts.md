# Cold starts

Every lifecycle action records when it was requested, and `wait` and experiments record when the endpoint answered.

- The model is downloaded and verified once onto a persistent volume. Warm starts check sizes instead of rehashing.
- `stop` keeps the Pod and its volume, so `start` reuses the cache.
- An experiment switches variants by replacing the container on the same Pod, so the cache stays warm and each variant's start time is measured the same way.
- `fanout` reuses your cache volume wherever it fits.
