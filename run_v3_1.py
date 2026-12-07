import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from automl_last_fixed_v3_1 import CompleteAutoMLPipeline

dataset = os.environ.get("AUTOML_DATASET", "etth1")
pipeline = CompleteAutoMLPipeline(
    components_path="package_pro2_v3_1.json",
    dataset_name=dataset,
    data_config_path="data_config.yaml",
)
pipeline.run()
