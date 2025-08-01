import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import trange,tqdm
import torch
from torch import nn
from torch.utils.data import Sampler, DataLoader
from neuralpredictors.data.datasets import FileTreeDataset
from neuralpredictors.measures.modules import PoissonLoss


class SubsetSampler(Sampler):

    def __init__(self, indices, num_samples=None, shuffle=True):
        # If indices is a boolean array, convert it to an index array
        if np.issubdtype(indices.dtype, np.bool_):
            indices = np.nonzero(indices)[0]

        self.indices = indices
        if num_samples is None:
            num_samples = len(indices)
            
        self.num_samples = num_samples
        self.replace = num_samples > len(indices)
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            indices = np.random.choice(self.indices, size=self.num_samples, replace=self.replace)
        else:
            assert self.num_samples == len(self.indices), "Number of samples must be equal to the number of indices for non-shuffled sampling"
            indices = self.indices
        return iter(indices.tolist())
    
    def __repr__(self):
        return f"Random Subset Sampler on an array of {len(self.indices)}, {self.num_samples} samples per iteration and replace={self.replace}"

    def __len__(self):
        return self.num_samples


def corr(y1, y2, dim=-1, eps=1e-12, **kwargs):
    y1 = (y1 - y1.mean(axis=dim, keepdims=True)) / (y1.std(axis=dim, keepdims=True) + eps)
    y2 = (y2 - y2.mean(axis=dim, keepdims=True)) / (y2.std(axis=dim, keepdims=True) + eps)
    return (y1 * y2).mean(axis=dim, **kwargs)


def train_epoch(model, loader, optimizer, loss_fn):
    model.train()
    for images, responses, *_ in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, responses)
        loss.backward()
        optimizer.step()
    return loss


def train_epoch_shifter(model, loader, optimizer, loss_fn):
    model.train()
    for images, responses, _, p in loader:
        optimizer.zero_grad()
        outputs = model(images, p)
        loss = loss_fn(outputs, responses)
        loss.backward()
        optimizer.step()
    return loss


def train_network(model, train_loader, val_loader, epochs, optimizer, lr_scheduler, loss_fn, early_stopping_patience, p=None):
    best_val_loss = float('-inf')
    early_stopping_counter = 0   
    for epoch in trange(epochs):
        # Training loop
        if p:
            train_epoch_shifter(model, train_loader, optimizer, loss_fn)
        else:
            train_epoch(model, train_loader, optimizer, loss_fn)
        # Validation loop
        with torch.no_grad():
            if p is not None:
                val_corrs = get_correlations_shifter(model, val_loader)
            else:
                val_corrs = get_correlations(model, val_loader)
        validation_correlation = val_corrs.mean()
        # Update learning rate schedule
        lr_scheduler.step(validation_correlation)
        # Print training and validation losses
        print(f'Epoch [{epoch+1}/{epochs}], validation correlation: {validation_correlation:.4f}')
        # Check for early stopping
        if validation_correlation > best_val_loss:
            best_val_loss = validation_correlation
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stopping_patience:
                print('Early stopping triggered!')
                break
    return


def get_correlations_shifter(model, loader):
    """
    Calculates the correlation between the model's predictions and the actual responses.

    Args:
        model (torch.nn.Module): The trained model.
        loader (torch.utils.data.DataLoader): The data loader containing the images and responses.

    Returns:
        float: The correlation between the model's predictions and the actual responses.
    """
    resp, pred = [], []
    model.eval()
    for images, responses, _, p in loader:
        outputs = model(images, p)
        resp.append(responses.cpu().detach().numpy())
        pred.append(outputs.cpu().detach().numpy())
    resp = np.vstack(resp)
    pred = np.vstack(pred)
    return corr(resp, pred, dim=0)


def get_correlations(model, loader):
    """
    Calculates the correlation between the model's predictions and the actual responses.

    Args:
        model (torch.nn.Module): The trained model.
        loader (torch.utils.data.DataLoader): The data loader containing the images and responses.

    Returns:
        float: The correlation between the model's predictions and the actual responses.
    """
    resp, pred = [], []
    model.eval()
    for images, responses, *_ in loader:
        outputs = model(images)
        resp.append(responses.cpu().detach().numpy())
        pred.append(outputs.cpu().detach().numpy())
    resp = np.vstack(resp)
    pred = np.vstack(pred)
    return corr(resp, pred, dim=0)


class GaussianReadout(nn.Module):
    def __init__(self, output_dim, channels, spatial_scale, std_scale, pupil_center=None):
        super(GaussianReadout, self).__init__()
        self.pos_mean = nn.Parameter(torch.zeros(output_dim, 1, 2))
        self.pos_sqrt_cov = nn.Parameter(torch.zeros(output_dim, 2, 2))
        
        self.linear = nn.Parameter(torch.zeros(output_dim, channels))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        
        self.pos_sqrt_cov.data.uniform_(-std_scale, std_scale)
        self.pos_mean.data.uniform_(-spatial_scale, spatial_scale)
        self.linear.data.fill_(1./channels)        
        
        self.pupil_center = pupil_center
        if self.pupil_center:
            self.shifter = nn.Linear(2, 2)
            self.shifter.weight.data.normal_(0, 1e-2)
            self.shifter.bias.data.fill_(0)
        
    def grid_positions(self, batch_size):
        if self.training: # if in training mode, sample from Gaussian
            z = torch.randn(self.pos_mean.shape).to(self.pos_mean.device)
            # self.pos_sqrt_cov * z +  self.pos_mean
            # get the the grid coordinate by reparametrization trick (einsum)
            grid = torch.einsum("nij,nkj->nkj", self.pos_sqrt_cov, z) + self.pos_mean 
        else: # if in eval mode, use mean
            grid = self.pos_mean  # use the mean position for each neuron
        grid = torch.clip(grid, -1, 1) # make sure it's in -1,1
        return grid.expand(batch_size, -1, -1, -1) # use the same positions for the entire batch
    
    def shift(self, grid, p):
        # delta_drid batch x pos
        # delta_grid = torch.tanh(torch.einsum('ij,bj->bi', self.A, p) + self.b)
        delta_grid = torch.tanh(self.shifter(p))
        # grid  is  batch x neurons x 1 x pos
        return grid + delta_grid[:, None, None, :]
    
    def forward(self, x, p=None):
        # x     is  batch x channels x height  x width
        # grid  is  batch x neurons x 1 x pos
        batch_size = x.shape[0]
        grid = self.grid_positions(batch_size)
        # output will be batch_size x channels x neurons 
        # x = ... # use grid_sample to get something that's batch x channels x neurons
    
        if p is not None:
            grid = self.shift(grid, p)
    
        x = nn.functional.grid_sample(x, grid)
        # x  is  batch x channels x neurons x 1
        x = x.squeeze(-1)
        #  x  is  batch x channels x neurons
        
        x = torch.einsum('nc,bcn->bn', self.linear, x) + self.bias
        
        return x
    
    
class MyConvolutionalModel(nn.Module):
    def __init__(self, output_dim, channels, spatial_scale, std_scale):
        super(MyConvolutionalModel, self).__init__()
        self.core = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=channels, kernel_size=11),
            nn.BatchNorm2d(num_features=channels),
            nn.ReLU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=5),
            nn.BatchNorm2d(num_features=channels),
            nn.ReLU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=5),
            nn.BatchNorm2d(num_features=channels),
            nn.ReLU(),
            )
        self.readout = GaussianReadout(output_dim, channels, spatial_scale, std_scale)
        self.nonlin = nn.Softplus()
        
    def forward(self, x):
        core_out = self.core(x)
        g_readout = self.readout(core_out)
        return self.nonlin(g_readout)
    
    
class ConvModel(nn.Module):
    def __init__(self, layers, input_kern, hidden_kern, hidden_channels, output_dim, spatial_scale = 0.1, std_scale = 0.5):
        super(ConvModel, self).__init__()
        
        self.conv_layers = nn.Sequential()
        core_layers = [nn.Conv2d(1, hidden_channels, input_kern), nn.BatchNorm2d(hidden_channels), nn.SiLU()]
        
        for _ in range(layers - 1):
            core_layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, hidden_kern),
                nn.BatchNorm2d(hidden_channels),
                nn.SiLU()
            ]
            )
        self.core = nn.Sequential(*core_layers)
        
        # self.readout = FullGaussian2d((32, 18, 46), output_dim, bias=False)
        
        self.readout = GaussianReadout(output_dim, hidden_channels, spatial_scale=spatial_scale, std_scale=std_scale)
        
    def regularizer(self):
        return self.readout.linear.abs().mean()
        
    def forward(self, x):
        x = self.core(x)
        x = self.readout(x)
        
        return nn.functional.softplus(x)
    

class LinearConvModel(nn.Module):
    def __init__(self, layers, input_kern, hidden_kern, hidden_channels, output_dim, spatial_scale = 0.1, std_scale = 0.5):
        super(LinearConvModel, self).__init__()
        
        self.conv_layers = nn.Sequential()
        core_layers = [nn.Conv2d(1, hidden_channels, input_kern), nn.BatchNorm2d(hidden_channels)]
        
        for _ in range(layers - 1):
            core_layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, hidden_kern),
                nn.BatchNorm2d(hidden_channels)
            ]
            )
        self.core = nn.Sequential(*core_layers)
        
        # self.readout = FullGaussian2d((32, 18, 46), output_dim, bias=False)
        
        self.readout = GaussianReadout(output_dim, hidden_channels, spatial_scale=spatial_scale, std_scale=std_scale)
        
    def regularizer(self):
        return self.readout.linear.abs().mean()
        
    def forward(self, x):
        x = self.core(x)
        x = self.readout(x)
        
        return nn.functional.softplus(x)
    
class ConvModelBehavior(nn.Module):
    def __init__(self, layers, input_kern, hidden_kern, hidden_channels, output_dim, spatial_scale = 0.1, std_scale = 0.5):
        super(ConvModelBehavior, self).__init__()
        
        self.conv_layers = nn.Sequential()
        core_layers = [nn.Conv2d(4, hidden_channels, input_kern), nn.BatchNorm2d(hidden_channels), nn.SiLU()]
        
        for _ in range(layers - 1):
            core_layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, hidden_kern),
                nn.BatchNorm2d(hidden_channels),
                nn.SiLU()
            ]
            )
        self.core = nn.Sequential(*core_layers)
        
        # self.readout = FullGaussian2d((32, 18, 46), output_dim, bias=False)
        
        self.readout = GaussianReadout(output_dim, hidden_channels, spatial_scale=spatial_scale, std_scale=std_scale)
        
    def regularizer(self):
        return self.readout.linear.abs().mean()
        
    def forward(self, x):
        x = self.core(x)
        x = self.readout(x)
        
        return nn.functional.softplus(x)
    
    
    
class ConvModelBehaviorShifter(nn.Module):
    def __init__(self, layers, input_kern, hidden_kern, hidden_channels, output_dim, spatial_scale = 0.1, std_scale = 0.5):
        super(ConvModelBehaviorShifter, self).__init__()
        
        self.conv_layers = nn.Sequential()
        core_layers = [nn.Conv2d(4, hidden_channels, input_kern), nn.BatchNorm2d(hidden_channels), nn.SiLU()]
        
        for _ in range(layers - 1):
            core_layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, hidden_kern),
                nn.BatchNorm2d(hidden_channels),
                nn.SiLU()
            ]
            )
        self.core = nn.Sequential(*core_layers)
        
        # self.readout = FullGaussian2d((32, 18, 46), output_dim, bias=False)
        
        self.readout = GaussianReadout(output_dim, hidden_channels, spatial_scale=spatial_scale, std_scale=std_scale, pupil_center=True)
        
    def regularizer(self):
        return self.readout.linear.abs().mean()
        
    def forward(self, x, p):
        x = self.core(x)
        x = self.readout(x, p)
        
        return nn.functional.softplus(x)