# Zoo CPU test archive

This offline adapter prepares a Cloud Build source object for Modelpnt. It needs Python 3.11 or newer, Git, and a trusted Zoo checkout. It never uploads, submits, polls or cancels a job. It never changes the checkout. Use a new output file outside the checkout, in a private folder. Archives contain unpublished source code.

From this recipe folder, run the following with your own project ID, dedicated bucket name and checkout path.

~~~sh
python -B plan.py /path/to/zoo rules --archive ./rules.tar.gz --project PROJECT --source-bucket BUCKET
~~~

The receipt contains the intended object name, the hash of the archive bytes in source_sha256 and the Zoo input hash in zoo_source_sha256. Use only your approved private staging process. Check the exact uploaded bytes against source_sha256 and record their GCS generation as a decimal string. The adapter cannot verify a remote generation or credit balance.

Run the same command again with the generation to emit the arguments object for plan_build.

~~~sh
python -B plan.py /path/to/zoo rules --archive ./rules.tar.gz --project PROJECT --source-bucket BUCKET --source-generation GENERATION
~~~

This pass reconstructs the archive from current sources and requires byte equality. Keep the Python and zlib versions unchanged. Use a fresh archive and generation after any input change. The arguments carry no confirmation. Only an independently authorized caller can proceed through Modelpnt's run_build checks. Check for existing work in both queues before a handoff. Keep at most two distinct standard jobs active, and avoid concurrent submissions through separate tools. Use the same project and service account as the original Zoo workflow.

## What runs

Choose rules, gfx or playtest. Each uses the existing 1,200-second standard worker recipe, two compiler jobs and two test threads. The client build is excluded. The first Rust step runs under Bash, including the original pass gates. Modelpnt publishes passed.txt under results/$BUILD_ID/ on success. It contains the Zoo digest and suite name. The archive digest is separate from that input digest.

The adapter pins the reviewed dry-run driver, watcher and YAML. It independently verifies the staged bytes and configuration against the dry-run fingerprint. Only the approved source set, any required playtest audio fixtures, and modelpnt-build.sh enter the archive. An upstream recipe change needs review before updating its pin. Never substitute a user-provided shell body or YAML. Review the checkout itself before trusting a build, since Cargo executes project and dependency code.

The Docker Hub rust:1.100.1-bookworm index verified on 2026-12-17 had SHA-256 e8e9a26557403bec5a37ba8b0c3f57ec0992f984ade7dee820071ab418a86b85. The Linux amd64 child manifest bytes were independently checked against the digest in plan.py. No registry lookup occurs during normal use.

## Tests

Run python -B -m unittest -v test_adapter.py from this folder. Set ZOO_CHECKOUT to a trusted checkout to include byte-for-byte archive replay for all three suites. Bash syntax is checked when Bash is available. These tests never execute the build commands.
