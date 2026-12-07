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

- Final C code SHA256:
  `263531594528c4f1fd41cdf40448e9f9704ebf509c173aba52a87e8963875956`
- Final C component library SHA256:
  `313e5df42263e931c985e2d503f73b5779f05ff8fd37720d56389553e024b20e`
- Frozen E1 component library SHA256:
  `e6e46b325ec4d963f38c3c5c60cb76f705a76f47179a8c793d53efc6a56ff867`

The final C library includes the component-description corrections. The frozen
library is included for exact reproduction of the reported E1 experiments.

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
