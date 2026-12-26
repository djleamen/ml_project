# Machine Learning Project

This repository contains coursework from **AI and Machine Learning Algorithms and Techniques** and **Advanced AI and Machine Learning Techniques and Capstone** by Microsoft on Coursera. The projects cover fundamental and advanced machine learning concepts across supervised learning, unsupervised learning, reinforcement learning, and deep learning.

## Running

```bash
pip install -r requirements.txt
python supervised/p1_linear_regression.py
```

Every script runs on its own. Close a plot window to continue. Fashion MNIST, MNIST, CIFAR-10 and the diabetes data are downloaded on first use. `az_neural_networks.py` also needs `pip install azureml-core` and your own Azure workspace details.

## Sample Results

Q-learning and policy gradients learning to reach the goal in a 5×5 grid (`p16`). The agent evaluated in `p17` reaches it in about 98% of episodes:

![Reward curves of both methods rising from about -10 to 7 within 200 episodes](docs/grid_world.png)

Digits from the GAN in `p23` after 9,000 steps. On the left, the same network with a frozen discriminator, which Keras 3 causes if `trainable = False` is set only once:

![Noise with the discriminator frozen, recognizable digits when it learns](docs/gan_digits.png)

## Course Structure

### Supervised Learning

- **p1_linear_regression.py** - Simple linear regression to predict house prices based on square footage
- **p2_logistic_regression.py** - Binary classification to predict student pass/fail based on study hours
- **p3_decision_trees.py** - Decision tree classifier for student performance prediction using study hours and exam scores
- **p4_comparing_models.py** - Comparison of logistic regression and decision tree classifiers
- **p5_metrics_crossvalid.py** - Model evaluation using metrics (accuracy, precision, recall, F1) and cross-validation techniques
- **p6_backward_elim.py** - Backward elimination for feature selection
- **p7_forward_selection.py** - Forward selection for feature selection
- **p8_lasso.py** - LASSO regression with L1 regularization for feature selection
- **p9_feature_selection.py** - Comprehensive comparison of backward elimination, forward selection, and LASSO

### Unsupervised Learning

- **p10_kmeans_clustering.py** - K-Means clustering for customer segmentation based on income and spending
- **p11_dbscan_clustering.py** - Density-based clustering (DBSCAN) for customer segmentation
- **p12_clustering_visualization.py** - Visualization of K-Means and DBSCAN clustering results
- **p13_dimensionality_reduction.py** - PCA and t-SNE for dimensionality reduction
- **p14_clustering_dimensionality_red.py** - Combining clustering with dimensionality reduction techniques
- **p15_unsupervised.py** - Comprehensive unsupervised learning analysis

### Reinforcement Learning

- **p16_qlearning_policy_gradient.py** - Q-Learning and policy gradient methods in a grid environment
- **p17_eval_metrics.py** - Evaluation metrics for reinforcement learning agents
- **grid_world.py** - The grid and Q-learning agent that `p16` and `p17` share
- **p18_ml_paradigms.py** - Comparison of supervised, unsupervised, and reinforcement learning paradigms

### Deep Learning & Neural Networks

- **az_neural_networks.py** - Azure Machine Learning integration with neural networks
- **p19_neural_network.py** - Fashion MNIST classification with one and two hidden layers
- **p20_compare_nn_architecture.py** - CNN for CIFAR-10 image classification in PyTorch
- **p21_pnns_cnns_rnns.py** - Implementation of Feedforward Neural Networks (FNNs), Convolutional Neural Networks (CNNs), and Recurrent Neural Networks (RNNs)
- **p22_gans_autoencoders.py** - Generative Adversarial Networks (GANs) and Autoencoders
- **p23_deep_learning_genai.py** - Deep learning for generative AI applications
- **p24_deep_learning_analysis.py** - Deep learning analysis on the Pima Indians Diabetes dataset

## Transfer Learning

**transfer.py** - Advanced transfer learning implementation using MobileNetV2 for CIFAR-10 image classification

## Technologies Used

- **Python** - Primary programming language
- **scikit-learn** - Machine learning algorithms and utilities
- **Keras/TensorFlow** - Deep learning frameworks
- **PyTorch** - Deep learning framework for neural networks
- **Azure ML** - Cloud-based machine learning platform
- **NumPy & Pandas** - Data manipulation and analysis
- **Matplotlib** - Data visualization

## Course Provider

**Microsoft** via Coursera - AI and Machine Learning Algorithms and Techniques
