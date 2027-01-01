"""Settings for all tests, which run without internet and GPU."""

import os

# Must be set before torch and transformers are imported
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="0")
os.environ["MPLBACKEND"] = "Agg"  # Draw plots without a window
