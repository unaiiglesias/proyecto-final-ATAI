import torch
import torch.nn as torch_nn
import torch.nn.functional as torch_Fun
from torch import optim
import math

'''
Implementation of Noisy Nets:
    -A gaussian noise with mean = 0 is added to the parameters of the neuronal network. Therefore, in each training step 
        exploration is being made due to this perturbation in the learnt parameters with gradient decent.
    -Exploration techniques, such as, epsilon greedy and entropy based ones, are now left apart.
    -This approach makes exploration more efficient, since the noise parameters are being learnt (gradient decent), given the agent
        the power of automatically deciding the amount of exploration being done.
    - A noisy layer is made as follows:
        Being a linear layer of a NN the following: y = w*x + b
        The weights and bias of the noisy layer becomes the following:
            w = w_μ + w_ds * w_e, being w_μ: weight, w_ds: standard deviation of the weight, w_e: noise sampled from a gaussian noisy distribution
            b =  b_μ + b_ds * b_e, being b_μ: bias, w_ds: standard deviation of the bias, w_e: noise sampled from a gaussian noisy distribution
        The parameters that will be learnt during the training process will be the mean (w_μ, b_μ) and
        standard deviation (w_ds, b_ds) of both weigths and biases.
    - In each step, when the action selection is done, the noise parameters of the online net will be sampled.   
    - The noise parameters (w_e, b_e) will be sampled at the begining of each training batch (only once).
'''

class NoisyLinear(torch_nn.Module):
    '''
    Representation of a noisy layer of a neuronal network.
    In this approach we use Factorized Gaussian noise. This is based on having two vectors
    of gaussian noise whose dimensions are equal to the input and output size.
    Then, the noise for each parameter of the weights is computed as the outer product of noise_1(n:output_size) and noise_2(n:input_size)
    Finally, the noise for each parameter of the bias corresponds to noise_1(n:output_size)
    The aim of Parametric Gaussian noise is to reduce the computational cost of Independent Gaussian noise, 
    done by reducing the number of gaussian samples taken.
        - Independent Gaussian: output_size * input_size 
        - Parametric Gaussian: output_size + input_size
    '''
    def __init__(self, input_size, output_size, sd_init = 0.5):
        super(NoisyLinear, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        # Weights and bias initialization
        self.w_mu = torch_nn.Parameter(torch.empty(output_size, input_size))
        self.w_sd = torch_nn.Parameter(torch.empty(output_size, input_size))
        self.b_mu = torch_nn.Parameter(torch.empty(output_size))
        self.b_sd = torch_nn.Parameter(torch.empty(output_size))
        # Noise initialization
        self.register_buffer('output_epsilon', torch.empty(output_size)) # not considered a model parameter (auxiliar var)
        self.register_buffer('input_epsilon', torch.empty(input_size)) # not considered a model parameter (auxiliar var)
        
        self.sd_init = sd_init
        self.reset_parameters()
        self.sample_noise()
    
    def reset_parameters(self):
        mu_range = 1/math.sqrt(self.input_size)
        self.w_mu.data.uniform_(-mu_range, mu_range) # sample from a uniform distribution
        self.w_sd.data.fill_(self.sd_init / math.sqrt(self.input_size))
        self.b_mu.data.uniform_(-mu_range, mu_range)
        self.b_sd.data.fill_(self.sd_init / math.sqrt(self.input_size))  # As in the paper: same as the weights
        
    def sample_noise(self):
        # Sample the noise from a N(0, 1) distribution.
        self.output_epsilon.normal_()
        self.input_epsilon.normal_()
        
    @staticmethod
    def _f(x):
        '''
        This transformation is used to ensure mean = 0 and s.d. = 1 for the noise.
            f(x) = sign(x) * sqrt(abs(x))
        Reference: Fortunato et al. (NoisyNet, ICLR 2018)
        '''
        return torch.sign(x) * torch.sqrt(torch.abs(x))
    
    def forward(self, x):
        if self.training:
            # Transform epsilon
            in_eps = NoisyLinear._f(self.input_epsilon)
            out_eps = NoisyLinear._f(self.output_epsilon)
            # Obtain the weights' & bias' noise
            weights_noise = torch.outer(out_eps, in_eps) # outer product
            bias_noise = out_eps
            # Compute the weights and bias
            weight = self.w_mu + self.w_sd * weights_noise
            bias = self.b_mu + self.b_sd * bias_noise
        else:
            weight = self.w_mu
            bias = self.b_mu
        return torch_nn.functional.linear(x, weight=weight, bias=bias)


def transform_to_noisy(module):
    """
    The function presents a shortcut in order to initialize our Noisy Net based agents, since substitutes 
    the Torch.nn.Linear() modules by NoisyLinear.
    """
    for n, c in module.named_children():
        if isinstance(c, torch_nn.Linear):
            setattr(module, n, NoisyLinear(c.in_features, c.out_features))
        else:
            transform_to_noisy(c)
            

class NoisyNet:
    """
    A class used to rewrite the methods that need to be changed so that Noisy Net implementation works.
    With it, in order to obtain a NoisyDoubleDQN agent, we'll only need to create that class being the mixture
    NoisyNet and DoubleDQN class.
    """
    
    def __init__(self, n_inputs, n_outputs):
        super().__init__(n_inputs, n_outputs)
        transform_to_noisy(self)
        # Since Linear layers have been swapped with Noisy layers, optimizer needs to be updated.
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        
    def sample_noise(self):
        """
        Used to perform the noise sample of the Noisy Layers
        """
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.sample_noise()
    
    def act(self, state, epsilon=0):
        self.sample_noise()
        # The exploration is made without epsilon value, since the exploration "noise" is already added with Noise Layers
        return super().act(state, 0)
    
    def compute_td_loss_our(self, target_model):
        # The noise is resampled for every batch for both target and online models
        self.sample_noise()
        target_model.sample_noise()
        return super().compute_td_loss_our(target_model)