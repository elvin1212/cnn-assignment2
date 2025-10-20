import torch
import os

def save_model(model, filepath='model.pth'):
    torch.save(model.state_dict(), filepath)
    print(f'Model saved to {filepath}')

def load_model(model, filepath):
    model.load_state_dict(torch.load(filepath))
    model.eval()
    return model