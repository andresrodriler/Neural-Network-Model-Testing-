import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd

# Pick manual seed for random
torch.manual_seed(41)

# Create a model class the inherits from nn.Module
class Model(nn.Module):
    # Input later (4 features of a iris flower) -+> Hidden Layer 1 (Some number of neurons) -+> Hidden Layer H2 (Some number of neurons) -+> Output Layer (3 classes of iris flower)
    def __init__(self, in_features = 4, h1=8, h2=9, out_features=3):
        super().__init__() # instanciate our nn.Module
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear (h2, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)

        return x
    


model = Model()

url = 'https://gist.githubusercontent.com/curran/a08a1080b88344b0c8a7/raw/0e7a9b0a5d22642a06d3d5b9bcbad9890c8ee534/iris.csv'
my_df = pd.read_csv(url)

my_df['species'] = my_df['species'].replace('setosa', 0.0)
my_df['species'] = my_df['species'].replace('versicolor', 1.0)
my_df['species'] = my_df['species'].replace('virginica', 2.0)

# Train test Split! Set x and y
x = my_df.drop('species', axis = 1)
y = my_df['species']

# Convert these to numpy arrays
x = x.values
y = y.astype(int).values

from sklearn.model_selection import train_test_split

# train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=41)

# Convert to tensors
x_train = torch.FloatTensor(x_train)
x_test = torch.FloatTensor(x_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# Set the criterion of model (how far off predictions are from actual data)
criterion = nn.CrossEntropyLoss()
# Choose optimizer
optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)

# Train model
# epochs = how many times we loop through the data
epochs = 100
losses = []
for i in range(epochs):
    # go forwards and prediction
    y_pred = model.forward(x_train)

    # Calculate loss/error
    loss = criterion(y_pred, y_train) # predictions vs y train

    # Keep track of losses
    losses.append(loss.detach().numpy())    

    # print every 10 epochs
    if i % 10 == 0:
        print(f"Epoch: {i} Loss: {loss}")

    # Do backpropagation, take error rate moving forward and feed it back through the network to finetune weights

    optimizer.zero_grad()
    loss.backward() 
    optimizer.step()

    # Evaluate the model on the test set
    with torch.no_grad(): # Turn off propograditon for rn
        y_eval = model.forward(x_test) # x_test are features from test set, y_eval are predictions
        loss = criterion(y_eval, y_test) # Compare predictions to actual labels

correct = 0
with torch.no_grad():
    for i, data in enumerate(x_test):
        y_val = model.forward(data)

        if y_test[i] == 0:
            x = 'setosa'
        elif y_test[i] == 1:
            x = 'versicolor'
        else:
            x = 'virginica'

        # What type of flower is it? From network ofc
        print(f'{i+1.}) {str(y_val)} \t {str(y_test[i])} {str(y_val.argmax().item())}')

        # Correct or not?
        if y_val.argmax().item() == y_test[i]:
            correct += 1

print(f'We got {correct} out of {len(x_test)} correct!')

new_iris = torch.tensor([4.7, 3.2 , 1.3, 0.2])
with torch.no_grad():
    print(model(new_iris))

newer_iris = torch.tensor([5.9, 3.0, 5.1, 1.8])
with torch.no_grad():
    print(model(newer_iris))

# Save nn model and load
torch.save(model.state_dict(), 'my_really_awesome_iris_model.pt')

# load it
new_model = Model()
new_model.load_state_dict(torch.load('my_really_awesome_iris_model.pt'))

# check if it works
new_model.eval()