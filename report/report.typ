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

#show: equate.with(sub-numbering: true)
#show: article.with(
  eq-chapterwise: false,
  eq-numbering: "(1.1)",
  header-display: true,
  lang: "en",
  page-paper: "a4",
  heading-numbering: "1.1.",
)

#show ref: underline
#show link: underline
#show terms: set terms(spacing: 1.5em)
#show terms: it => [#v(1em) #it]
#show enum: set enum(spacing: 1em)
#show figure.where(kind: table): set figure.caption(position: bottom)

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

For this study, one real-world and three synthetic datasets are used (@synthetic-datasets).
The data is split into _Train_ (60%, used to train the models), _Validation_ (20%, used to tune hyperparameters) and _Test_ (20%, used to evaluate final performances) sets.
Stratification on labels is used during the split to ensure that all subsets accurately reflect the original distribution of the data.

#figure(
  image("../figs/synthetic_datasets.svg", width: 90%),
  caption: [Visualization of the three synthetic datasets.],
) <synthetic-datasets>

== Real-World: UCI Adult <adult>

The Adult dataset @UCIAdult comes from UCI Machine Learning Repository and contains census records.
The dataset has 13 features: some numerical attributes (like age and hours-per-week) and some categorical ones (like education and occupation).
The task is to predict whether an individual's annual income exceeds \$50K.
Labels are encoded as $y = +1$ if income exceeds \$50K, and $y = -1$ otherwise.
The dataset contains approximately $50,000$ samples with a class imbalance of roughly 24% positive labels.

/ Preprocessing:
  The `fnlwgt` column (final weight) is dropped because it carries no predictive information.
  Missing values are replaced by `"?"` for categorical features and by the column median for numerical ones.

== Synthetic: Linear <linear>

Each of the $1,500$ samples has two features drawn independently from a standard normal distribution $cal(N)(0,1)$.
A random unit vector $bold(w)$ defines a separating hyperplane.
Labels are assigned based on which side of the hyperplane the point lies: $y_i = "sgn"(bold(x)_i^top bold(w))$.
Finally, a fraction $eta = 0.1$ of labels are flipped uniformly at random to introduce noise.
Before the noise is applied, the dataset is linearly separable by construction.

== Synthetic: XOR <xor>

Each of the $1,500$ samples has two features drawn independently from a uniform distribution $cal(U)(-2,2)$.
Labels follow the XOR pattern: $y_i = "sgn"(x_i^((1)) dot x_i^((2)))$.
The same $eta = 0.1$ random label noise is applied.
The dataset is *not* linearly separable, because the true decision boundary is formed by the two coordinate axes.

#note[
  AdaBoost is expected to struggle with this dataset.
]

== Synthetic: Circles <circles>

The dataset consists of 1,500 2-dimensional points split evenly between two concentric rings: the outer ring has radius $r = 1$ and the inner ring has radius $r = 0.5$.
Points are placed uniformly on each circle by sampling the angle from a uniform distribution $cal(U)(0, 2 pi)$.
A fixed Gaussian jitter with $sigma = 0.15$ is added to all coordinates to spread points away from the exact circle line.
The same $eta = 0.1$ label noise is applied.
The dataset is *not* linearly separable.


= Method and Implementation <method>

The models and their corresponding analyses are implemented entirely from scratch in Python, relying on the NumPy library.

== Models Implementation <implementation>

The source code for the models is available in the `src/` folder.
Below are notable implementation details and design choices:

/ Logistic regression:
  To support categorical features, one-hot encoding is applied.
  The encoding schema is saved during training so that new data can be encoded consistently, which also handles any unseen categorical values gracefully.
  Numerical features are normalized using z-score normalization (subtracting the mean and dividing by the standard deviation), as this is required for the stochastic gradient descent (SGD) algorithm to converge effectively.
  The bias term, which controls the distance of the hyperplane from the origin, is handled simply by prepending a constant 1 to the feature vectors and extending the weight vector accordingly.
  The model is trained using SGD over a tunable number of epochs and learning rate.

/ Full Decision Tree:
  The decision tree supports splitting on both numerical features (using a `<=` threshold) and categorical features (using an `==` threshold).
  The tree is built recursively: at each node, it calculates the Gini impurity for all possible thresholds across every feature to select the best split.
  A weighted impurity is used to properly account for the different sizes of the resulting subtrees.
  The label of a leaf is determined during training by a majority vote among the data points that reach that node.
  The recursion stops if there are too few samples to split, if the node becomes pure, or if the maximum depth is reached.
  Unlike the decision stumps used in AdaBoost, the samples in the full decision tree are unweighted (they have a uniform value).
  The hyperparameter to tune for this model is the maximum depth.

/ Decision stump:
  The decision stump is a decision tree of depth 1 and it serves as the weak learner for AdaBoost.
  Similar to the full decision tree, it supports both numerical and categorical features by evaluating all possible thresholds to find the best split.
  However, there are two key differences.
  First, the decision stump supports sample weighting, and the weight of each sample is used to calculate the split error (essential for AdaBoost).
  Second, instead of determining the leaf values by counting the data points that reach them, the stump simply evaluates both possible polarities (-1 to the left and +1 to the right, or vice versa).
  This approach acts as a performance optimization.
  The decision stump itself does not have any hyperparameters to tune.

/ Adaboost:
  The AdaBoost algorithm is implemented using the decision stumps described above.
  During training, the algorithm calculates the error of each stump and assigns a weight to that stump based on its performance.
  After each stump is trained, the weight distribution of the training samples is recalculated to focus on the harder examples.
  The final prediction is a weighted sum of the stumps' outputs.
  The implementation keeps track of the stumps' errors and the sample weight distribution at each iteration, allowing for a detailed evaluation later.
  Furthermore, the model supports truncating the number of stumps during prediction (useful for evaluating how performance changes as the number of boosting rounds increases).

== Training and Hyperparameters Tuning <training>

The models were initially trained on the _Train_ datasets (60% of the total data, as described in @datasets) using various hyperparameter combinations.
They were subsequently evaluated on the _Validation_ dataset (20%).
The results of this phase are detailed in the `02_hyperparameters.ipynb` notebook, where the optimal hyperparameters are identified.
The best parameters were chosen to ensure the models stabilized without overfitting.
Finally, using these fixed hyperparameters, the models were retrained on the combined training and validation sets (80% of the data) to maximize the amount of learning data before the final evaluation on the test set.

#figure(
  grid(
    columns: (45%, 45%),
    image("../figs/hyperparameters/ada-adult.svg"), image("../figs/hyperparameters/dt-adult.svg"),
  ),
  caption: [Training and Validation error evolution for AdaBoost and Decision Tree on Adult dataset. The red line identifies the best hyperparameters.],
) <comparison-errors>

#figure(
  table(
    columns: 4,
    [], [AdaBoost (rounds)], [Decision Tree (max-depth)], [Logistic Regression (epochs)],
    [Adult], [$120$], [$10$], [$30$],
    [Linear], [$30$], [$4$], [$15$],
    [XOR], [$40$], [$5$], [$12$],
    [Circles], [$30$], [$5$], [$5$],
  ),
  caption: [Hyperparameters used for final testing],
)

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
