# Feature Experiments

This repository holds code and experiments related to training and evaluating behavioral classifers based on different intermediate feature representations.

## Installation

The primary code for training classifiers and rendering plots can be installed in a virtual environment.

```
python -m venv jabs-feature-experiments
source jabs-feature-experiments/bin/activate
pip install -r vm/requirements.txt
```

Additionally, we also include a singularity definition file for making a more portable environment on compute clusters.

```
cd vm
singularity build --fakeroot ../../cvpr_2025.sif cvpr_2025.def
```

### Related libraries and content

This codebase largely re-uses code from other repositories where possible.
The repositories are:

1. [JABS-behavior-classifier](https://github.com/KumarLabJax/JABS-behavior-classifier) for calculating features and exporting classifier feature files
2. [mouse-tracking-runtime](https://github.com/KumarLabJax/mouse-tracking-runtime) for adjusting external prediction data into the JABS project format


## Experiments

Experiment main docs are located inside [docs](docs).

## License

TODO
