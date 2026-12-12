# Presets and experiments

A preset is a saved serving setup: canonical text whose ID is the start of its SHA-256, the same on any machine.

```sh
modelpnt preset add --label kv4 --set QW_KV=k8v4      # prints the content ID
modelpnt preset show kv4 > kv4.ini                    # share it
modelpnt preset add --file kv4.ini                    # same text, same ID
modelpnt deploy --preset kv4 --yes                    # deploy it exactly

modelpnt experiment plan examples/qwen4-kv-sweep.ini  # what each variant would run, without spending
modelpnt experiment run  examples/qwen4-kv-sweep.ini --yes
modelpnt experiment show 1                            # ranking and every benchmark row
```

Provider-specific settings sit in `[provider.NAME]` sections of a preset. The engine, compute and image stay the same when you move it, so the file is portable.
