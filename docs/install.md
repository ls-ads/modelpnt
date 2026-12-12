# Install

modelpnt is in alpha. There is one release, [v0.1.0-alpha](https://github.com/ls-ads/modelpnt/releases/tag/v0.1.0-alpha), rebuilt from `main` every time its checks pass and replaced in place, so expect breaking changes between builds. `modelpnt --version` names the commit and date of the build you have.

## A release download

Each file keeps its name across rebuilds, so a link to it keeps working:

| System | File |
| --- | --- |
| Linux, x86-64 | `modelpnt-v0.1.0-alpha-linux-x86_64.tar.gz` |
| Linux, ARM64 | `modelpnt-v0.1.0-alpha-linux-arm64.tar.gz` |
| macOS, Apple silicon | `modelpnt-v0.1.0-alpha-macos-arm64.tar.gz` |
| macOS, Intel | `modelpnt-v0.1.0-alpha-macos-x86_64.tar.gz` |
| Windows, x86-64 | `modelpnt-v0.1.0-alpha-windows-x86_64.zip` |
| Windows, ARM64 | `modelpnt-v0.1.0-alpha-windows-arm64.zip` |

Each holds the binary, `LICENSE` and `README.md`. The release notes name any system not built that time. Nothing is signed yet: check a download against `SHA256SUMS.txt` in the release, for example `sha256sum -c SHA256SUMS.txt --ignore-missing` on Linux, then put `modelpnt` on your PATH.

## From source

With Rust installed:

```sh
cargo install --git https://github.com/ls-ads/modelpnt
```

From a checkout: `cargo install --path .`

Then see [Getting started](getting-started.md).
