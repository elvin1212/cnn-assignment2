import torch

def train_model(model, data_loader, criterion, optimizer, device='cpu', epochs=10):
    model = model.to(device)
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(data_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(data_loader):.4f}')

    return model