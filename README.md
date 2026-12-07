# AutoTSF: Component-Level Automated Time Series Forecasting

Repository: <https://github.com/yyc636/Autotsf>

AutoTSF is a component-level automated time-series forecasting framework. It uses
a DeepSeek LLM to compose forecasting pipelines at the component level from a
verified library of 124 components in 8 categories, with symbolic component
matching, interface/runtime validation, and a closed-loop repair loop. The
manuscript is under review at *Electronics* (MDPI).

This repository is the **final C release** of the AutoTSF code and component
library.

## Repository layout

```text
automl_last_fixed_v3_1.py          # main AutoTSF implementation
run_v3_1.py                        # minimal CLI entry point
data_config.yaml                   # dataset descriptions and split settings
dataset_config.yaml                # dataset metadata
data_splitter.py                   # chronological split helpers
enhanced_evaluator.py              # evaluation metrics
package_pro2_v3_1.json             # final C component library (124 components)
package_pro2_v3_1_frozen_e6e.json  # frozen E1 library for exact reproduction
requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended.

## API key

The code reads the key from the environment; no key is stored in this repository.

```bash
export DEEPSEEK_API_KEY="..."
```

## Data

Datasets are not included. Put the CSV files under `data/` according to
`data_config.yaml`, for example:

```text
data/ETTh1.csv
data/ETTm1.csv
data/ETTh2.csv
data/ETTm2.csv
data/electricity.csv
data/traffic.csv
data/weather.csv
data/exchange_rate.csv
data/national_illness.csv
```

The configured CSV format must contain the target column specified by
`target_column` in `data_config.yaml`.

## Run

```bash
export AUTOML_DATASET=etth1
export AUTOML_SEED=42
export AUTOML_MAX_CYCLES=6
python run_v3_1.py
```

To reproduce the frozen E1 component library exactly:

```bash
cp package_pro2_v3_1_frozen_e6e.json package_pro2_v3_1.json
```

## Outputs

Generated code, predictions, metrics, logs, and history are written under the
working directory. They are intentionally excluded by `.gitignore`.

## Provenance

This is the final C release. The frozen E1 library is included for exact
reproduction; full provenance and verification details are in the Supplementary
Material, and checksums are in `SHA256SUMS`.

## Data availability

The eight public benchmark datasets are available from their original sources as
cited in the manuscript. This repository contains code and component metadata;
raw data, model checkpoints, and prediction arrays are not redistributed.

## Citation

If you use this code, please cite the AutoTSF manuscript. A `CITATION.cff` file is
provided for reference managers. The paper is under review at *Electronics*
(MDPI); the final citation will be updated after acceptance.

## License

MIT. See `LICENSE` for details.

## Contact

Yingchao You, South China Agricultural University, Guangzhou, China.
