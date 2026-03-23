# Evaluation PR Prep

This folder organizes evaluation scripts, reference reports, and sample outputs in a PR-ready structure.

## Contents

- `src/`: Python evaluation scripts
- `reports/`: PDF reports used for review
- `examples/`: Sample generated outputs

## Files Included

### Scripts

- `src/pipeline_evaluation.py`
- `src/dataset_quality_evaluator.py`

### Reports

- `reports/Final-Marks-and-Veridict.pdf`
- `reports/Dataset-Statistics-Report.pdf`
- `reports/Comparative-Report.pdf`

### Sample Outputs

- `examples/script_output.csv`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run scripts from the project root:

```bash
python src/pipeline_evaluation.py --help
python src/dataset_quality_evaluator.py --help
```
