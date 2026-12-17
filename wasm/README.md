# Latency percentiles in a browser

Run `rustc --edition=2024 --crate-type cdylib --target wasm32-unknown-unknown -C opt-level=z -C panic=abort -C strip=symbols wasm/lab.rs -o modelpnt.wasm` in the repository root. This module shares the native benchmark estimator. It makes no provider calls.

Call `clear()`, then `push(byte)` for each UTF-8 byte (up to 4096). `run()` returns the output byte count. Read those bytes with `get(index)`. Input is successful request latency in milliseconds separated by whitespace or commas. Example `100, 125, 170`.
