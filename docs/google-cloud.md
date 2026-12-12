# Google Cloud

modelpnt can also deploy to a Compute Engine GPU VM. The VM runs the recipe's image under Docker from a Deep Learning VM image, with a persistent disk as its model cache, and the tunnel and everything after it work as on Runpod.

```sh
modelpnt config set google --project my-project --data-center us-central1-a \
  --machine-type g2-standard-8 --accelerator nvidia-l4 \
  --key-command "gcloud auth print-access-token"
modelpnt volume add --provider google --yes      # a persistent disk; put its ZONE/NAME in config with --volume-id
modelpnt deploy --provider google                # the plan; add --yes to create it
```

The access token comes only from that command, never from the environment or an env file: it is fetched at the start of a run and again before it expires, and never stored. The VM's environment, the endpoint key included, is kept in its instance metadata, which anyone who can view instances in the project can read: use a project only you control. Google gives no GPU stock signal, so fanout learns of a stockout only by trying, and modelpnt fills caches in advance on Runpod only. The VM's price is not in Compute Engine's API: set your own hourly figure with `GOOGLE_USD_PER_HR` in your settings, and the ledger records it, the plan shows it, and `instance list` marks it as yours. Once `GOOGLE_PROJECT` is set, `instance list` and `volume list` show Google's VMs and disks beside Runpod's.
