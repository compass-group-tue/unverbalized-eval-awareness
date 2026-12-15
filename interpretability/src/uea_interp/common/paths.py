"""Where external inputs live. Everything site-specific comes from the environment.

UEA_MODEL_DATA    root of the model/ pipeline's outputs (experiments/, runs/, data/, shared/)
UEA_ORGANISM_PATH the merged model-organism checkpoint
UEA_BASE_PATH     optional local base checkpoint; unset means the hf_id in experiment.yaml
UEA_SCRATCH       large intermediate activations (tens of GB)
UEA_RESULTS       optional root for fitted directions, probes and scores; unset means results/
"""
import os

MODEL_DATA = os.environ.get("UEA_MODEL_DATA", "../model/outputs")
SCRATCH = os.environ.get("UEA_SCRATCH", "scratch")
