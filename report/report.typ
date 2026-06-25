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
#show terms: set terms(spacing: 1.5em)
#show terms: it => [#v(1em) #it]
#show enum: set enum(spacing: 1em)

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
  The project implements the Adaptive Boosting algorithm (*AdaBoost*) from scratch using *decision stumps* (decision trees of depth 1) as weak learners.
  The aim of the study is to understand how boosting combines weak learners, focuses on hard examples, and minimizes the classification error over training rounds.
  Experiments are run on one real-world dataset (UCI Adult) and three synthetic datasets (linearly separable, XOR, concentric circles).
  AdaBoost is then compared against a single *decision tree* and *logistic regression*.
  Results show that AdaBoost performs very well on most datasets, but completely fails on the XOR dataset where simple decision stumps cannot beat random guessing.
]

= Theoretical Background <theory>

Supervised binary classification aims to learn, from labeled training data, a predictor that generalizes to unseen examples.
Formally, the goal is to minimize true risk $ell_cal(D)(h)$, where $cal(D)$ is the unknown data distribution and $h$ is the predictor.
$ ell_(cal(D)) (h) = PP_((x, y) tilde cal(D))(h(x) eq.not y) $

/ Empirical Risk Minimization:
  The standard way for learning under $cal(D)$ is ERM: it works minimizing the empirical risk (the training error) as a proxy for the true risk (the predictions on unseen data) @CesaBianchiStatRisk.
  This approach must balance the tradeoff between model complexity and generalization to avoid overfitting.

== Baseline Models

Trying to minimize classification mistakes by counting errors (0-1 loss function) is an NP-hard problem, as the error counter is a step function with zero derivative almost everywhere.
To bypass this problem, *surrogate* loss functions are used: continuous differentiable functions.

/ Logistic Regression:
  Linear model that defines a separating hyperplane $h(x) = bold(w)^top x$ and outputs probabilities using the logistic function @CesaBianchiSurrogate:
  $ sigma(z) = 1/(1+e^(-z)) $
  The model minimizes logistic loss $ell(y, h(x)) = log(1 + e^(-y h(x)))$ using stochastic gradient descent @CesaBianchiOnline $ bold(w)_(t+1) = bold(w)_t + eta_t sigma(- y_t bold(w)^top x_t) y_t x_t $
  Logistic regression typically possesses low capacity and high bias, causing a failure on non-linearly separable datasets.

/ Decision Tree:
  Instead of a single linear separation hyperplane, this model recursively partitions the space into orthogonal halfspaces. It can be proven that a split never increases training error @CesaBianchiTrees.
  Each time a split is performed, the tree selects the best split using a surrogate function (because 0-1 loss lacks strict concavity), Gini impurity:
  $ phi(p) = 2p(1 - p) $
  While a decision tree possesses high capacity and low bias, making it suitable also for non-linearly separable datasets, increasing indefinitely the depth leads to overfitting (high variance).

== Ensemble Methods

Another approach is aggregating the predictions of multiple base predictors $h_1, ..., h_T$ to improve the overall performance @CesaBianchiBoosting.
The base predictors are typically very simple models, called weak learners.
The combined predictor is defined as a weighted sum $ hat(y) = "sgn"(sum_(i=1)^T w_i h_i (x)) $ or a majority vote (each weight $w = 1$).
If the base learners make independent errors, the error of the ensemble decreases exponentially with its size.
The practical problem is how to generate independent weak learners from the same training data.
A common solution is subsampling, as done by Bagging or Random Forest @CesaBianchiBoosting.

/ Boosting:
  A completely different approach is boosting, a method where models are trained sequentially.
  The weak learners, rather than operating independently, leverage data reweighting to simulate independence.
  Each model concentrates its focus on the mistakes made by its predecessors.
  AdaBoost adopts this approach.

== AdaBoost Algorithm <adaboost>

The main algorithm implemented in this project is Adaptive Boosting @FreundSchapire97, a boosting algorithm.

/ Decision Stump:
  The base model (weak learner) used by AdaBoost is a decision stump, a decision tree of depth $1$.
  It splits the data on a single feature using one threshold @CesaBianchiTrees.
  A stump usually performs only slightly better than random guessing (low capacity, high bias, low variance), but is computationally light.

#v(1em)

AdaBoost assigns to each sample a weight, denoted by $PP_t$ (where $t$ is the round).
Initially this follows a uniform distribution $PP_(1)(i) = 1/m$ for all $m$ samples.
Then the algorithm works iteratively over $T$ rounds.
During each round $t in {1, ..., T}$:

+ *Weak Learner Fitting*: Fit a weak learner (a decision stump) $h_t$ on the dataset, weighting the importance of each sample $i$ by $PP_(t)(i)$.

+ *Error Calculation*: Calculate the weighted error.
  Intuitively, this measures how poorly the new learner performed on the emphasized samples.
  $ epsilon_t = sum_(i : h_t (x_i) eq.not y_i) PP_(t)(i) $

+ *Early Stopping*: If $epsilon_t >= 1/2$ or $epsilon_t = 0$, the algorithm stops, as the weak learner is perfect ($0$) so no boosting is required, or no better than random guessing.

+ *Weak Learner Weighting*: Compute the weight of the weak learner.
  Intuitively, this weight reflects the learner's accuracy.
  Better learners get more importance in the vote.
  $ w_t = 1/2 ln((1-epsilon_t)/epsilon_t) $

+ *Sample Weight Update*: Update the sample weights for the next round, exponentially scaling up the weights of misclassified points and scaling down the weights of correct ones, directing the focus of the next learner.
  $ PP_(t+1)(i) = (PP_(t)(i) e^(-w_t y_i h_t (x_i))) / Z_t $
  where $Z_t$ is a normalization factor, to keep $PP$ a probability distribution.

#v(1em)

The prediction of the classifier is the weighted sum of the vote of each weak learner:
$ hat(y) = "sgn"(sum_(t=1)^T w_t h_t (x)) $

It can be proven that, given weak learners that perform better than random guessing (by an edge $gamma$), the training error drops exponentially @CesaBianchiBoosting.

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
