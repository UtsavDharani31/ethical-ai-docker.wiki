# 🧑‍💻 Ethical AI & Future Trends 🌍

Welcome to the workshop! In this session, we’ll explore Ethical AI and the future trends in artificial intelligence. We’ll discuss key concepts, challenges, and how AI can be developed and used responsibly.

## 🛠️ What You Need
- Python installed on your computer (for the coding examples).
- Basic knowledge of AI and machine learning (don’t worry if you don’t, we’ll guide you through it).

## 🚀 What We’ll Do
- Learn about the importance of Ethical AI.
- Understand the future trends of AI and their potential impacts.
- Explore some hands-on examples of ethical challenges in AI and how to address them.
- 🟥 Explore bias in AI and check if our model is fair.
- 🟥 Interactively test AI predictions with custom inputs!

## 📝 Step-by-Step Guide

### 1. What is Ethical AI?
Ethical AI refers to the development and deployment of AI systems in ways that are fair, transparent, and beneficial to all of society.
We’ll explore key ethical concerns such as bias, privacy, accountability, and the societal impact of AI technologies.

### 2. Key Ethical Issues in AI
- **Bias in AI**: AI systems can unintentionally learn biases from the data they are trained on, which can lead to unfair outcomes.
- **Privacy**: How AI uses personal data and ensures the protection of privacy is a critical ethical issue.
- **Accountability**: Who is responsible when AI systems make decisions that affect people’s lives?

💡 **Let’s think about it**: In what ways could AI systems unintentionally cause harm? Can you think of real-world examples?

### 3. Future Trends in AI
AI is evolving rapidly, and new trends are shaping its future. Some key trends include:
- **Explainable AI (XAI)**: Making AI decisions understandable to humans.
- **AI for Social Good**: Using AI to solve global challenges such as climate change and healthcare.
- **AI Regulation**: Governments and organizations are beginning to put frameworks in place to ensure AI is used responsibly.

💬 **Discussion**: What potential benefits and challenges do you see with these trends?

### 4. Exploring Ethical AI with Python
Let’s dive into a simple example of how bias can emerge in AI and how we can mitigate it.

#### Steps:

- 🟥 Remove this libraries installation part because we use docker!

#### Install the necessary libraries:
```bash
pip install scikit-learn
```

#### 🟥 Understanding Machine Learning with a Simple Example
```python
# Machine learning is about training a computer to recognize patterns.
# In this example, we will train a computer to recognize different types of animals.

# Features: [Height (cm), Weight (kg)]
X_example = [[30, 5], [25, 4], [70, 30], [60, 25]]  # Two small animals, two big animals
y_example = [0, 0, 1, 1]  # 0 = Cat, 1 = Dog

# Training a simple model
from sklearn.tree import DecisionTreeClassifier

model_example = DecisionTreeClassifier() # Creating a Decision Tree Classifier model
model_example.fit(X_example, y_example) # Training the model using the example dataset

# Let's test if it can predict a new animal!
new_animal = [[50, 20]]  # Defining a new test sample representing a medium-sized animal
prediction = model_example.predict(new_animal) # Making a prediction using the trained model
print("Prediction (0=Cat, 1=Dog):", prediction[0]) # Printing the predicted class (0 = Cat, 1 = Dog)
```

#### 🟥 Now perform on real task which we mentioned previously!

#### Load a dataset:
```python
from sklearn import datasets # Importing datasets module from scikit-learn

# 🟥 Print a confirmation message
print("Library imported successfully! 🎉")
```

#### Load a dataset:
```python
iris = datasets.load_iris() # Loading the Iris dataset (a well-known dataset for classification tasks)

# Extracting features (flower measurements) and target labels (flower types)
X = iris.data
y = iris.target

# 🟥 Print a confirmation message
print("Data Loaded successfully! 🎉")
```

#### Train a simple model:
```python
from sklearn.tree import DecisionTreeClassifier # Importing the DecisionTreeClassifier from scikit-learn,  

# 🟥 Print a confirmation message
print("Library imported successfully! 🎉")
```

```python
model = DecisionTreeClassifier() # Creating a Decision Tree Classifier model
model.fit(X, y) # Training the model using the Iris dataset

# 🟥 Print a confirmation message
print("Model train successfully! 🎉")
```

#### 🟥 Checking for Bias in AI:

```python
from collections import Counter # Importing Counter to count occurrences of predicted classes

# 🟥 Print a confirmation message
print("Model train successfully! 🎉")
```

```python

predictions = model.predict(X) # Using the trained model to predict on the same dataset
accuracy = (predictions == y).mean() # Calculating the model's accuracy by comparing predictions with actual labels
class_counts = Counter(predictions) # Counting how many times each class was predicted

print(f"Model accuracy: {accuracy:.2f}") # Printing the model's accuracy score
print("Prediction count per class:", class_counts) # Printing the number of predictions for each class to check for bias

# If one class has significantly more predictions, there might be bias!

# 🟥 Print a confirmation message
print("You have completed task successfully! 🎉")
```

### 5. What Happened?
- The model was trained, and we checked its accuracy.
- This is a basic example, but it highlights how AI can be evaluated for fairness.
- 🟥 We also checked if the model is biased by looking at class predictions.
- In real-world scenarios, we need to ensure that models are tested for biases and work equally well for all groups.

## 📚 Next Steps
Now that you have a better understanding of Ethical AI and some practical examples, consider how you can apply these concepts in your work. Stay updated with AI trends and continue to think about the ethical implications of AI technologies.

## 🤔 Questions?
Feel free to ask if you need help! Let’s continue exploring the exciting and responsible future of AI! 🌟
