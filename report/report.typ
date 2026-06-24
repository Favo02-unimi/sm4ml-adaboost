#import "@preview/rubber-article:0.5.2": *
#import "@preview/equate:0.3.2": equate
#import "@preview/codly:1.3.0": *
#show: codly-init.with()
#codly(
  display-icon: false,
  display-name: false,
  breakable: true,
  stroke: 1pt + gray,
  number-format: none,
  zebra-fill: none,
)

#show ref: underline
#show link: underline
#show terms: set terms(spacing: 1em)
#show terms: it => [#v(1em) #it]

#show: equate.with(sub-numbering: true)
#show: article.with(
  eq-chapterwise: false,
  eq-numbering: "(1.1)",
  header-display: true,
  lang: "en",
  page-paper: "a4",
  heading-numbering: "1.1.",
)

#let note = content => box(stroke: gray, inset: 0.8em, width: 100%)[
  _Note:_ #content
]

#let comment = content => text(size: 8pt)[(#content)]

#maketitle(
  title: "Boosting and Additive Models",
  authors: ("Luca Favini",),
  date: datetime.today().display("[day]. [month repr:long] [year]"),
)

#align(center)[
  Statistical Methods for Machine Learning -- Final Project

  Università degli Studi di Milano -- Master degree in Computer Science
]

#abstract(width: 70%, alignment: center)[
  The project implements Adaptive Boosting algorithm (*AdaBoost*) from scratch using *decision stumps* (decision trees of depth 1) as weak learners.
  // TODO: aim of the study
  Experiments are run on one real-world dataset (UCI Adult) and three synthetic datasets (linearly separable, XOR, concentric circles), comparing AdaBoost against a single *decision tree* and *logistic regression*.
  Results // TODO: results...
]

// TODO: aim of the study to put into abstract
The objectives are:
- Implement AdaBoost with decision stumps from scratch
- Understand how boosting combines weak learners and focuses on hard examples
- Study the relationship between training error and generalization
- Compare against a single decision tree and logistic regression

= Theoretical Background <theory>

// TODO: add citations to course lectures for each theory concept

Supervised classification aims to learn, from labeled training data, a predictor that generalizes to unseen examples.
This project focuses on binary classification, meaning the labels are $in {-1, +1}$.

/ Empirical Risk Minimization (ERM):
  - The standard way is ERM
  - What is ERM

/ Ensemble Methods:
  - An alternative is ensembling many weak learners
  - The important thing is that the training error should be independent
  - with independence we can achieve arbitrary low training error

/ Boosting:
  - One of these methos is boosting
  - Focusing each round on the examples that are hardest to classify
  - The specific boosting algorithm used is adaboost

== AdaBoost Algorithm <adaboost>

- What is adaboost and how it works
- What is a weak learner
- How is independence achieved
- Weighting of training samples (for independence)
- Weighting of weak learners (to majority vote)
- Adaboost as exponential loss minimization

== Decision Stumps <stumps>

- what is a decision stump
- Why is that used by adaboost
- Fitting on weighted data

= Comparison Models

- Empirical results will be compared against two other models...

== Logistic Regression <logistic>

- What is logistic regression
- Logistic function, logistic loss
- How is it trained
- SGD
- Parameters (epochs, regolarization term, learning rate)
- Only linear

== Decision Tree <decision-tree>

- What is decision tree
- Missclassification rate
- Majority vote
- Pure splits (loss lack curvature)
- Impurity
- Stopping criteria
- Parameters (max height)

= Datasets <datasets>

- For the study one real worls and three synthetic datasets have been used
- Train/Validation/Test split

== Real-World: UCI Adult <adult>

The Adult dataset @UCIAdult, from the UCI Machine Learning Repository, contains census records.
The dataset has 13 features: a mix of numerical attributes (age, education-num, hours-per-week, capital-gain, capital-loss) and categorical ones (workclass, education, occupation, marital-status, relationship, race, sex, native-country).

The task is to predict whether an individual's annual income exceeds \$50K.
Labels are encoded as $y = +1$ if income exceeds \$50K, $y = -1$ otherwise.
The dataset contains approximately $approx 50,000$ samples with a class imbalance of roughly 24% positive labels.

/ Preprocessing:
  The `fnlwgt` column (final weight) is dropped as it carries no predictive information and there is no information on how it was calculated.
  Missing values are replaced by `"?"` for categorical features and by the column median for numerical ones.

== Synthetic: Linear <linear>

Each of the $1,500$ samples has two features drawn independently from a standard normal distribution $cal(N)(0,1)$.
A random unit vector $bold(w)$ defines a separating hyperplane.
Labels are assigned as $y_i = "sgn"(bold(x)_i^top bold(w))$.
The dataset is linearly separable by construction.
A fraction $eta = 0.1$ of labels are then flipped uniformly at random to introduce noise.

== Synthetic: XOR <xor>

Each of the $1,500$ samples has two features drawn independently from an uniform distribution $cal(U)(-2,2)$.
Labels follow the XOR pattern: $y_i = "sgn"(x_i^((1)) dot x_i^((2)))$.
The dataset is *not* linearly separable, as the true decision boundary are the two coordinate axes.
The same uniformly random $eta = 0.1$ label noise is applied.

#note[
  AdaBoost is expected to struggle both in training and testing with this dataset.
]

== Synthetic: Circles <circles>

The dataset consists of 1,500 2-dimensional points split evenly between two concentric rings: the outer ring of radius $r = 1$ and the inner ring $r = 0.5$.
Points are placed uniformly on each circle by sampling the angle from an uniform distribution $cal(U)(0, 2 pi)$.
A fixed Gaussian jitter with $sigma = 0.15$ is added to all coordinates to spread points from the exact circle line.
The same $eta = 0.1$ label noise is applied.
The dataset is *not* linearly separable.

= Implementation <implementation>

- Reproducibility seed
- Hyperparameters config

/ Adaboost:
  - Features type (numerical, categorical)
  - Threshold (<=) vs (==)
  - Train for high number of rounds, truncate to evaluate results

/ Decision stump:
  - Ad-hoc decision stump used instead of decision tree with depth = 1
  - Weighting of sample
  - Polarity vs Label majority vote
  - Faster (try all polarities and labels instead of counting y that end up there)

/ Linear regression:
  - One-hot encoding (save schema, encode X)
  - z-score normalization for SGD
  - Added bias to features vector

/ Full Decision Tree:
  - Gini impurity
  - Weight gini
  - Features type (numerical, categorical)
  - Threshold (<=) vs (==)
  - Stopping criteria
  - Do not need polarity, count labels

= Experimental Results

// TODO

- Contributions of weak learners: with verbose on can see each split and weigth
- Boosting focuses on hard examples

= Conclusions

// TODO

#show: appendix.with(title: "Disclaimer")

The project is part of the final evaluation of the _Statistical Methods for Machine Learning_ course taught by _Nicolò Cesa-Bianchi_ at _Università degli Studi di Milano_ -- Master degree in Computer Science.

#vspace

_I declare that this material, which I now submit for assessment, is entirely my own work and has not been taken from the work of others, save and to the extent that such work has been cited and acknowledged within the text of my work. I understand that plagiarism, collusion, and copying are grave and serious offences in the university and accept the penalties that would be imposed should I engage in plagiarism, collusion or copying. This assignment, or any part of it, has not been previously submitted by me or any other person for assessment on this or any other course of study._

#vspace

The source code can be found at #link("https://github.com/Favo02/sm4ml-adaboost")[`https://github.com/Favo02/sm4ml-adaboost`].

#bibliography("sources.bib")
