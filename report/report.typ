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

Supervised classification aims to learn, from labeled training data, a predictor that generalizes to unseen examples.
This project focuses on binary classification, meaning the labels are $in {-1, +1}$.

/ Empirical Risk Minimization (ERM):
  - The standard theoretical framework for learning under an unknown distribution @CesaBianchiStatRisk
  - Formulation of ERM: minimizing empirical risk (training error) as a proxy for the true risk
  - The tradeoff between model complexity and generalization

/ Ensemble Methods:
  - Aggregating predictions of multiple base predictors (weak learners) to improve performance @CesaBianchiBoosting
  - Theoretical justification: if base learners make independent errors, the ensemble error decays exponentially with ensemble size
  - Practical challenge: generating diverse base learners from the same training data

/ Boosting:
  - A family of iterative methods to construct strong ensembles from weak learners @CesaBianchiBoosting
  - Adaptive sequential reweighting: focusing each round on the training examples that are hardest to classify
  - Comparison to other ensemble paradigms (e.g., bagging/random forests)

== AdaBoost Algorithm <adaboost>

- Discrete AdaBoost formulation by Freund and Schapire @FreundSchapire97 @CesaBianchiBoosting
- Step-by-step algorithm:
  - Initializing uniform sample weights
  - Iteratively fitting a weak learner on weighted samples
  - Calculating the weighted error $epsilon_t$
  - Computing the weak learner weight $alpha_t = 1/2 ln((1-epsilon_t)/epsilon_t)$
  - Updating sample weights exponentially: scaling up misclassified points and scaling down correct ones
- AdaBoost as a coordinate descent optimization minimizing the exponential loss function @CesaBianchiBoosting

== Decision Stumps <stumps>

- Definition of decision stump: a one-level decision tree (split on a single feature with threshold) @CesaBianchiTrees
- Role in boosting: simple, high-bias, low-variance weak learners that perform slightly better than random guessing
- Fitting stumps on weighted data: minimizing the weighted misclassification error @CesaBianchiTrees


= Comparison Models

We compare the empirical performance of AdaBoost against two baseline models.

== Logistic Regression <logistic>

- A linear probabilistic model for binary classification @CesaBianchiSurrogate
- The logistic function $sigma(z) = 1/(1+e^(-z))$ and the surrogate log-loss (logistic loss)
- Optimization via Stochastic Gradient Descent (SGD) on the training set @CesaBianchiOnline
- Parameters tuned: number of training epochs and learning rate
- Note on implementation: no regularization (L2/L1 penalty) is applied to match the SGD update rules used in practice
- Inability of linear models to capture non-linear patterns without feature engineering

== Decision Tree <decision-tree>

- A non-parametric model partitioning the input space recursively @CesaBianchiTrees
- Split selection based on minimizing the Gini impurity at each node @CesaBianchiTrees
- Prediction via majority vote in the leaves
- Stopping criteria: pure nodes, maximum tree depth reached, or fewer than two samples
- Parameters tuned: maximum tree depth (controls model complexity and prevents overfitting)
- Contrast with AdaBoost: fits a single deep tree (joint optimization) vs. an ensemble of simple stumps (additive optimization)


= Datasets <datasets>

- For the study one real-world and three synthetic datasets have been used
- Train/Validation/Test split (60-20-20%)
- Stratification during split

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

Each of the $1,500$ samples has two features drawn independently from a uniform distribution $cal(U)(-2,2)$.
Labels follow the XOR pattern: $y_i = "sgn"(x_i^((1)) dot x_i^((2)))$.
The dataset is *not* linearly separable, as the true decision boundary are the two coordinate axes.
The same uniformly random $eta = 0.1$ label noise is applied.

#note[
  AdaBoost is expected to struggle both in training and testing with this dataset.
]

== Synthetic: Circles <circles>

The dataset consists of 1,500 2-dimensional points split evenly between two concentric rings: the outer ring of radius $r = 1$ and the inner ring $r = 0.5$.
Points are placed uniformly on each circle by sampling the angle from a uniform distribution $cal(U)(0, 2 pi)$.

A fixed Gaussian jitter with $sigma = 0.15$ is added to all coordinates to spread points from the exact circle line.
The same $eta = 0.1$ label noise is applied.
The dataset is *not* linearly separable.

= Implementation <implementation>

- Reproducibility seed
- Hyperparameters config
  - train (60%) vs validation (20%) datasets
  - fix Hyperparameters, retrain on train+validation
  - test of final test dataset

/ Adaboost:
  - Features type (numerical, categorical)
  - Threshold (<=) vs (==)
  - Train for high number of rounds, truncate to evaluate results

/ Decision stump:
  - Ad-hoc decision stump used instead of decision tree with depth = 1
  - Weighting of sample
  - Polarity vs Label majority vote
  - Faster (try all polarities and labels instead of counting y that end up there)

/ Logistic regression:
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

#figure(caption: [Hyperparameters tweaking])[
  #table(
    columns: 4,
    [Dataset/Model], [AdaBoost (rounds)], [Decision Tree (max-depth)], [Logistic Regression (epochs)],

    [Adult], [$120$], [$10$], [$30$],
    [Linear], [$30$], [$4$], [$15$],
    [XOR], [$40$], [$5$], [$12$],
    [Circles], [$30$], [$5$], [$5$],
  )
]

= Experimental Results

== Models Comparison

- Quantitative performance comparison table showing Train and Test errors for:
  - AdaBoost, Decision Tree, Logistic Regression
  - Across all four datasets (Adult, Linear, XOR, Circles)
- Discussion on model performance:
  - Why Logistic Regression is optimal for Linear but fails on XOR and Circles (linear constraint)
  - Why Decision Tree excels on XOR (hierarchical splitting can capture the quadrant structure)
  - Why AdaBoost struggles on XOR (no axis-aligned stump can do better than 0.5 error, leading to early stopping or random selection)
  - Comparison on the real-world Adult dataset (AdaBoost and Decision Tree both outperforming Logistic Regression)

== Decision Boundaries Comparison

- Qualitative visualization of the final decision boundaries for each model on the 2D synthetic datasets:
  - Logistic Regression boundary: straight line (linear separator)
  - Decision Tree boundary: large axis-aligned rectangular boxes (recursive partition)
  - AdaBoost boundary: complex stepped boundary formed by the sum of multiple weighted, axis-aligned stumps
- Comparison of how the ensemble boundary evolves as the number of boosting rounds increases, showing how it shapes around circular or linear clusters

= Conclusions

- AdaBoost results aligned with the expected theoretical results...
  - very slight overfitting shown: good stabilization (as expected by theory?)
  - bad results on xor dataset (no stump good split better than random 0.5)

#show: appendix.with(title: "Disclaimer")

The project is part of the final evaluation of the _Statistical Methods for Machine Learning_ course taught by _Nicolò Cesa-Bianchi_ at _Università degli Studi di Milano_ -- Master degree in Computer Science.

#vspace

_I declare that this material, which I now submit for assessment, is entirely my own work and has not been taken from the work of others, save and to the extent that such work has been cited and acknowledged within the text of my work. I understand that plagiarism, collusion, and copying are grave and serious offences in the university and accept the penalties that would be imposed should I engage in plagiarism, collusion or copying. This assignment, or any part of it, has not been previously submitted by me or any other person for assessment on this or any other course of study._

#vspace

The source code can be found at #link("https://github.com/Favo02/sm4ml-adaboost")[`https://github.com/Favo02/sm4ml-adaboost`].

#bibliography("sources.bib")
