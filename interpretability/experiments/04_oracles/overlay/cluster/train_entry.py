"""torchrun entrypoint for nl_probes/sft.py.

Only job: install the soft file lock before anything from huggingface_hub /
datasets / transformers touches the cache (on a filesystem without file
locking the default filelock blocks forever). Then hand off to sft.py
unmodified, so the training recipe stays exactly as upstream wrote
it. AO_MODEL_NAME picks the base model (cluster/run_train.sh sets it).
"""

import runpy

import filelock
from filelock import SoftFileLock

filelock.FileLock = SoftFileLock

runpy.run_path("nl_probes/sft.py", run_name="__main__")
