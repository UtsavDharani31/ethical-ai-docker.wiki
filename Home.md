# 🧠 Ethical AI and Future Trends: Part 1 [💻 Local Computer]

## 🚀 Introduction
Welcome to the Ethical AI & Future Trends Lab! 🎉 This hands-on guide will introduce you to bias analysis in datasets, ethical considerations in AI, and cutting-edge techniques like federated learning.

Let's dive in! 🚀

### By the end of this section, you will:

✅ Identify and analyze bias in datasets 🔍
   - Bias in AI occurs when models make unfair or skewed predictions due to imbalances in training data. Common types of bias include:
        - Selection Bias – Data isn’t representative of the target population.
        - Label Bias – Incorrect or subjective labeling of data.
        - Algorithmic Bias – The model favors certain groups due to training patterns.

✅ Visualize the effects of bias on model performance 📊
   1. Why Visualize Bias?
      - Helps interpret fairness issues in AI models.
      - Unveils how bias impacts prediction accuracy for different groups.
      - Supports decision-making for bias mitigation strategies.
   
   2. Visualization Techniques
      📌 Confusion Matrix by Demographics – Shows misclassification rates for different groups.
      📌 ROC Curves for Each Group – Highlights performance differences.
      📌 Distribution of Predictions – Compares model output across demographics.

✅ Implement federated learning on simulated data 🖥️
   
   1. What is Federated Learning?
      - Federated Learning (FL) is a decentralized ML approach where models are trained across multiple devices while keeping data private and localized.
      
      📌 Key Benefits:

      - Preserves data privacy 🔒
      - Reduces centralized storage costs 💰
      - Enables collaborative learning 🤝

   2. Federated Learning Process
      - Local devices train models on their data.
      - Each device sends model updates (not raw data) to a central server.
      - The server aggregates updates to improve the global model.
      - The process repeats until convergence.

## Why Learn This? 🤔
Artificial Intelligence plays a crucial role in decision-making across industries such as finance, healthcare, and recruitment. However, bias in AI models can lead to unfair outcomes, reinforcing discrimination and reducing model reliability. Federated Learning (FL) helps mitigate privacy concerns by decentralizing model training.

### By the end of this workshop, you will:
- ✅ **Identify and analyze bias in datasets** 🔍
- ✅ **Visualize the effects of bias on model performance** 📊
- ✅ **Implement federated learning on simulated data** 🖥️

## What You’ll Need 🛠️
- ✅ **Basic knowledge of Python** 🐍 (*Optional but helpful!*)  
- ✅ **A working Jupyter Notebook environment** 📒  
- ✅ **Familiarity with machine learning concepts** 🤖  
- ✅ **Understanding of bias and fairness in AI** ⚖️  
- ✅ **Experience with PyTorch or TensorFlow** 🔥  
- ✅ **Curiosity to explore ethical AI challenges!** 🌟  

## 📌 Table of Contents  

1. **Activity 1: Bias Analysis Using Fairness Metrics (PyTorch & TensorFlow)** 🔍  
   - **Step 1: Load and Preprocess MNIST Dataset** 🧑‍💻   
   - **Step 2: Define & Train a Model on Unbiased Data** 🧠  
   - **Step 3: Introduce Bias by Removing Digit '1'** ⚖️  
   - **Step 4: Compute Fairness Metrics** 📊  
   - **Step 5: Visualize Fairness Analysis** 📉  

2. **Activity 2: Visualization of Bias Effects on Model Performance** 📉  
   - **Step 1: Train a New Model on Biased Data** 🏋️‍♂️  
   - **Step 2: Evaluate the Biased Model** 🧐  
   - **Step 3: Plot Performance Drop Due to Bias** 🔻  

3. **Activity 3: Federated Learning** 🔄  
   - **Step 1: Define PyTorch Federated Learning Client** 🧑‍💻  
   - **Step 2: Configure and Start Federated Learning Server** 🌐  

 
# Activity 1: Bias Analysis Using Fairness Metrics (PyTorch & TensorFlow) 🔍

## Step 1: Load and Preprocess MNIST Dataset 🧑‍💻
- We start by loading and preprocessing the MNIST dataset using Torchvision.
  ```sh
   # Install required libraries
   pip install torch torchvision matplotlib scikit-learn

- In the Python code, we use torchvision.transforms to normalize the MNIST dataset. Then, we split the dataset into training and testing sets:
   ```sh
   transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
mnist_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)

# Split into training and testing sets
train_size = int(0.8 * len(mnist_dataset))
test_size = len(mnist_dataset) - train_size
train_dataset, test_dataset = random_split(mnist_dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)



- Here, we normalize the pixel values of the images to range between -1 and 1. The dataset is split into 80% training data and 20% test data.

## Step 2: Define & Train a Model on Unbiased Data 🧠
- We define a simple neural network model for MNIST classification using PyTorch and train it on the unbiased data.
  ```sh
  import torch.nn as nn
  import torch.optim as optim

  # Define MNIST model
  class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

  # Initialize model, loss function, optimizer
  model = MNISTModel()
  criterion = nn.CrossEntropyLoss()
  optimizer = optim.SGD(model.parameters(), lr=0.01)

  # Train the model
  # Train the model
  for epoch in range(1, 6):
    train_loss = 0.0
    total_samples = 0

    for batch_idx, (images, labels) in enumerate(train_loader, start=1):
        num = images.size(0)
        total_samples += num

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * num

    avg_loss = train_loss / total_samples
    print(f"Epoch {epoch} completed. Average Loss: {avg_loss:.4f}")  # Debugging loss

- The code above defines a simple fully connected neural network model (MNISTModel) and trains it for 5 epochs using Stochastic Gradient Descent (SGD).

## Step 3: Introduce Bias by Removing Digit '1' ⚖️ 
- In this step, we introduce bias into the model by removing all samples where the label is '1'. This simulates a biased scenario where the model is not trained on one particular class.
   ```sh
   # Remove all samples where label is '1'
   biased_dataset = [sample for sample in train_dataset if sample[1] != 1]
   biased_train_loader = DataLoader(biased_dataset, batch_size=32, shuffle=True)

- The resulting biased_train_loader now only contains data from digits 0, 2-9, removing all images of the digit 1.

## Step 4: Compute Fairness Metrics 📊  
- After training the unbiased and biased models, we compute two fairness metrics:
  - Demographic Parity: Measures how evenly the model predicts classes across the dataset.
  - Equal Opportunity: Measures how evenly the model predicts a target class across different groups.

  ```sh
  import numpy as np
  from sklearn.metrics import accuracy_score

  def demographic_parity(y_true, y_pred):
    unique, counts = np.unique(y_pred, return_counts=True)
    return dict(zip(unique, counts))

  def equal_opportunity(y_true, y_pred, target_class=1):
    idx = np.where(np.array(y_true) == target_class)
    predictions = np.array(y_pred)[idx]
    unique, counts = np.unique(predictions, return_counts=True)
    return dict(zip(unique, counts))

- The demographic_parity function calculates how frequently each class was predicted. The equal_opportunity function calculates how many times the target class (1 in this case) was predicted for instances of the target class in the ground truth.

## Step 5: Visualize Fairness Analysis 📉  
- Finally, we visualize the fairness metrics using Matplotlib. We plot the results of the Demographic Parity and Equal Opportunity analysis as bar charts to understand how the bias affects predictions.

  ```sh
  import matplotlib.pyplot as plt

  # Fairness analysis visualization
  fig, ax = plt.subplots(1, 2, figsize=(12, 6))

  # Plot Demographic Parity
  dp_labels, dp_counts = zip(*dp_unbiased.items())
  ax[0].bar(dp_labels, dp_counts, color=['blue', 'orange'])
  ax[0].set_title("Demographic Parity")
  ax[0].set_ylabel("Count")
  ax[0].set_xlabel("Predicted Class")

  # Plot Equal Opportunity
  eo_labels, eo_counts = zip(*eo_unbiased.items())
  ax[1].bar(eo_labels, eo_counts, color=['blue', 'orange'])
  ax[1].set_title("Equal Opportunity")
  ax[1].set_ylabel("Count")
  ax[1].set_xlabel("Predicted Class")

  plt.tight_layout()
  plt.show()

- The code above creates side-by-side bar plots for both metrics, showing the distribution of predicted classes. This will help you understand how the model's fairness changes when bias is introduced.

# Activity 2: Visualization of Bias Effects on Model Performance 📉
In this activity, we will observe how bias in the training data affects the performance of the model. We'll evaluate the model's performance before and after introducing bias and visualize the resulting impact.

## Step 1: Train a New Model on Biased Data 🏋️‍♂️  
- First, we train a new model using the biased dataset (which has removed all samples of the digit '1'). The model will be trained similarly to the unbiased model but will be trained on this biased data.

  ```sh
  # Train a new model using biased dataset
  biased_model = MNISTModel()
  optimizer = optim.SGD(biased_model.parameters(), lr=0.01)

  for epoch in range(5):
    for images, labels in biased_train_loader:
        optimizer.zero_grad()
        outputs = biased_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

- In this step, we initialize the biased_model and optimize it using the biased_train_loader, which contains data excluding the digit '1'. We then train the model for 5 epochs using Stochastic Gradient Descent (SGD) as the optimizer.

## Step 2: Evaluate the Biased Model 🧐  
- Next, we evaluate the performance of the biased model. We calculate fairness metrics (Demographic Parity and Equal Opportunity) and compare them with the unbiased model.

  ```sh
  # Evaluate the biased model
  y_true_biased, y_pred_biased = [], []
  with torch.no_grad():
    for images, labels in test_loader:
        outputs = biased_model(images)
        _, predicted = torch.max(outputs, 1)
        y_true_biased.extend(labels.numpy())
        y_pred_biased.extend(predicted.numpy())

  dp_biased = demographic_parity(y_true_biased, y_pred_biased)
  eo_biased = equal_opportunity(y_true_biased, y_pred_biased)

  print("Demographic Parity (Biased):", dp_biased)
  print("Equal Opportunity (Biased):", eo_biased)

- In this step, we calculate the Demographic Parity and Equal Opportunity metrics for the biased model and print them for comparison with the unbiased model.

## Step 3: Plot Performance Drop Due to Bias🔻  
- Finally, we visualize the impact of bias on model performance. We plot the accuracy of the unbiased and biased models and visualize the confusion matrices for both models.

  ```sh
  import matplotlib.pyplot as plt
  import seaborn as sns
  from sklearn.metrics import confusion_matrix

  # Compute accuracy
  accuracy_unbiased = accuracy_score(y_true, y_pred)
  accuracy_biased = accuracy_score(y_true_biased, y_pred_biased)

  # Plot accuracy drop
  plt.figure(figsize=(8,5))
  plt.bar(['Unbiased Model', 'Biased Model'], [accuracy_unbiased, accuracy_biased], color=['blue', 'red'])
  plt.ylabel("Accuracy")
  plt.title("Effect of Bias on Model Performance")
  plt.show()

  # Plot confusion matrices
  fig, ax = plt.subplots(1, 2, figsize=(14, 5))
  sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax[0])
  ax[0].set_title("Unbiased Model")
  sns.heatmap(confusion_matrix(y_true_biased, y_pred_biased), annot=True, fmt='d', cmap='Reds', ax=ax[1])
  ax[1].set_title("Biased Model")
  plt.show()

- Accuracy Comparison: We compare the accuracy of the biased and unbiased models using a bar plot. This highlights the performance drop caused by training the model on biased data.
- Confusion Matrix Comparison: We use heatmaps to visualize the confusion matrices of both models. The confusion matrix gives us insight into the types of misclassifications made by each model, showing how bias in the training data affects the predictions.

# Activity 3: Federated Learning 🔄
Federated Learning is a machine learning technique that allows models to be trained across decentralized data sources, preserving data privacy. In this activity, we define a PyTorch Federated Learning Client and configure a Federated Learning Server to train a model collaboratively.

## Step 1: Define PyTorch Federated Learning Client 🧑‍💻 
- The client is responsible for training the model on its local data and sending the updated parameters to the federated learning server. It also receives the global model parameters and updates them with its local computations.

  ```sh
  import flwr as fl
  import torch
  import torch.nn as nn
  import torch.optim as optim

  # Define PyTorch Federated Learning Client
  class PyTorchFederatedClient(fl.client.NumPyClient):
    def __init__(self, model, train_data):
        self.model = model
        self.train_data = train_data
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self):
        return [p.detach().numpy() for p in self.model.parameters()]

    def set_parameters(self, parameters):
        for param, new_param in zip(self.model.parameters(), parameters):
            param.data = torch.tensor(new_param)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train_loader = torch.utils.data.DataLoader(self.train_data, batch_size=32, shuffle=True)
        self.model.train()
        for epoch in range(1):  # Adjust epochs as needed
            for data, target in train_loader:
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
        return self.get_parameters(), len(self.train_data), {}

- Explanation:
  - Client Initialization: The client is initialized with a model and training data. It uses Stochastic Gradient Descent (SGD) as the optimizer and 
    Cross-Entropy Loss as the loss function.
  - get_parameters(): This method returns the model's parameters as NumPy arrays.
  - set_parameters(): This method updates the model's parameters based on the parameters received from the server.
  - fit(): This method trains the model locally using the provided parameters and returns the updated parameters after training.

## Step 2: Configure and Start Federated Learning Server 🌐  
- The federated learning server coordinates the communication between multiple clients, aggregating their updates and sending back the global model.

  ```sh
  # Configure and start federated learning server
  fl.server.start_server(config={"num_rounds": 5}, server_address="localhost:8080")

- Explanation:
  - Server Configuration: The server is set to run for 5 rounds of federated learning, and it is hosted at localhost:8080.
  - Federated Learning Process: The server will collect model updates from clients, aggregate them, and send the global model back to the clients for further training.

# What You've Accomplished So Far 🏁
## Set up and configured the environment:
- We have set up the necessary tools for developing and running high-performance models and computations. In Part 1, we primarily focused on running our models and experiments on a local computer.
- Docker images were configured for smooth execution across different environments, ensuring that the code runs consistently on local computers as well as in HPC environments.

## Completed key activities:
- We’ve built models using PyTorch and TensorFlow, and implemented Federated Learning.
- We have explored bias analysis, fairness metrics, and visualizations to better understand how biases affect model performance.
- We have started to look into HPC environments and how they can scale our solutions for more computationally demanding tasks.

# What’s Next? 🚀

## Optimizing Models on HPC:
- Scaling: Learn how to scale the models on High-Performance Computing (HPC) systems, utilizing multiple GPUs or distributed clusters.
- Parallelism: Implement parallel processing techniques, such as data parallelism and model parallelism, to handle large datasets efficiently.

## Advanced Techniques in Machine Learning:
- Federated Learning: Continue exploring federated learning, implementing techniques to optimize federated model aggregation and handle non-IID data.
- Reinforcement Learning: Begin implementing and experimenting with reinforcement learning models to explore decision-making and reward systems in complex environments.

## Visualizing and Monitoring on HPC:
- Learn how to visualize training metrics, monitor system performance, and optimize resource allocation in the HPC environment.
- Explore tools like TensorBoard and GPU monitoring tools to track the performance of models on multiple GPUs.

## Collaborative Projects:
- Collaborate with other researchers or teams working in the domain of AI and HPC, contributing to open-source projects or participating in workshops.