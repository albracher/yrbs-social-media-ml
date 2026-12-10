# Social Media Use and Risky Behavior in High School Students

This was the self-learning tutorial for AI 380H - Fall 2026. The idea was to teach an ML method on a healthcare dataset, step by step, for classmates to peer review.

I'd already used MIMIC-III for a few assignments, so I wanted to try something different. I first looked at a Kaggle teen mental health dataset, but it turned out to be synthetic with basically no real signal. So, I switched to the CDC's Youth Risk Behavior Survey (YRBS) 2025.

My question: does how often teens use social media predict substance use, risky driving, violence, or mental health problems? With that being said, how much does it add compared to age, sex, sleep, and physical activity?

## Data

* [CDC YRBS 2025](https://www.cdc.gov/yrbs/data/index.html) national high school data (public)
* 10,710 students, down to 8,079 after dropping missing answers
* Each outcome is a group of questions. A student counts as "yes" if they said yes to any of them.

The data is included in the repo:

* `XXH2025_YRBS_Data.dat`: the raw survey data (fixed width ASCII)
* `2025XXH-SAS-Input-Program.sas`: the CDC's SAS input program

The notebook uses the SAS file to get column positions and labels, then reads the `.dat` file with `pandas.read_fwf`. Keep both files in the same folder as the notebook.

## What'd I do?

Within my notebook, I compared logistic regression, gradient boosting, and a small neural net (`MLPClassifier`), plus a "social media only" baseline. Then I looked at AUC, accuracy, ROC curves, confusion matrices, and odds ratios.

## What'd I find?

| Outcome | Social media only (AUC) | Logistic regression (AUC) |
|---|---|---|
| Substance use | 0.611 | 0.663 |
| Risky driving | 0.556 | 0.652 |
| Violence | 0.545 | 0.590 |
| Mental health | 0.535 | 0.692 |

Substance use was the biggest one. Social media alone predicted it almost as well as the full model, and each step up in social media use raised the odds by about 27%. Mental health was the opposite: social media alone was close to a coin flip, and sex and sleep did most of the work.

Logistic regression did as well as or better than the fancier models. With only five survey questions, there just isn't much for them to find.

The neural net also gave me trouble at first. It scored near random on substance use (AUC 0.514) because early stopping was quitting too early. Raising `n_iter_no_change` to 30 got it to 0.657.

Notably, these are associations, not causes.

## How to run?

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

Then open either notebook and run it top to bottom.

## Files

There are two versions of the notebook. Both have the same code and results:

* `self_learning_tut_comments_cleaned`: cleaned up comments, easier to follow
* `self_learning_tut_original_verbose`: my original comments from while I was working through it

Each one comes as `.ipynb`, `.html`, and `.pdf`, so you can read it without running anything.

## Slides:
* `AI 380H - Self Learning Tutorial.pptx`: slides with speaker notes
* `AI 380H - Self Learning Tutorial.pdf`: PDF version

## Notes
* Self-reported, one point in time
* Only five predictors
* I didn't use survey weights, so this describes the sample, not all U.S. high schoolers
