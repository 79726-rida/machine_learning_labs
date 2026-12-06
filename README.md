# Machine Learning Labs

Individual lab work for the Introduction to Machine Learning Systems course
(Reddi, *Introduction to Machine Learning Systems*).

## Layout

```
lab_work/
  README.md
  requirements.txt
  .gitignore
  Lab_1/
    report.md
    src/
    results/
  lab_2/
    src/
    results/
  Lab_3/
    report.md
    src/
    results/
  Lab_4/
    report.md
    data_card.md
    config.yaml
    src/
    results/
  Lab_5/
    report.md
    src/
    results/
  ...
```

## Environment

Pinned dependencies target Python 3.11.8 per the lab manual. This machine has
Python 3.9.6 (system) and Python 3.12 (Homebrew) but no 3.11; labs from Lab_1
onward use a Python 3.12 venv instead, noted in each lab's report.md.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Lab_2 was completed before this stack was pinned and uses its own local
`.venv` with unpinned, newer package versions (numpy/scikit-learn/matplotlib).
