import torch
import torch.nn as nn
import torch.nn.functional as F

def random_noise_attack(model, device, dat, eps):
    # Add uniform random noise in [-eps,+eps]
    x_adv = dat.clone().detach() + torch.FloatTensor(dat.shape).uniform_(-eps, eps).to(device)
    # Clip the perturbed datapoints to ensure we are in bounds [0,1]
    x_adv = torch.clamp(x_adv.clone().detach(), 0., 1.)
    # Return perturbed samples
    return x_adv

# Compute the gradient of the loss w.r.t. the input data
def gradient_wrt_data(model,device,data,lbl):
    dat = data.clone().detach()
    dat.requires_grad = True
    out = model(dat)
    loss = F.cross_entropy(out,lbl)
    model.zero_grad()
    loss.backward()
    data_grad = dat.grad.data
    return data_grad.data.detach()


def PGD_attack(model, device, dat, lbl, eps, alpha, iters, rand_start):
    # - dat and lbl are tensors
    # - eps and alpha are floats
    # - iters is an integer
    # - rand_start is a bool

    # x_nat is the natural (clean) data batch, we .clone().detach()
    # to copy it and detach it from our computational graph
    x_nat = dat.clone().detach()

    # If rand_start is True, add uniform noise to the sample within [-eps,+eps],
    # else just copy x_nat
    if rand_start:
        x = x_nat + torch.FloatTensor(dat.shape).uniform_(-eps, eps).to(device)
    else:
        x = x_nat

    # Make sure the sample is projected into original distribution bounds [0,1]
    x = torch.clamp(x.clone().detach(), 0., 1.)

    # Iterate over iters
    for i in range(iters):
        
        # Compute gradient w.r.t. data (we give you this function, but understand it)
        data_grad = gradient_wrt_data(model, device, x, lbl)

        # Perturb the image using the gradient
        x = x + alpha * data_grad.sign()

        # Clip the perturbed datapoints to ensure we still satisfy L_infinity constraint
        x = torch.max(torch.min(x, x_nat + eps), x_nat - eps)

        # Clip the perturbed datapoints to ensure we are in bounds [0,1]
        x = torch.clamp(x, 0., 1.)

    # Return the final perturbed samples
    return x


def FGSM_attack(model, device, dat, lbl, eps):
    # TODO: Implement the FGSM attack
    # - Dat and lbl are tensors
    # - eps is a float

    # HINT: FGSM is a special case of PGD

    return PGD_attack(model, device, dat, lbl, eps, eps, 1, rand_start=False)


def rFGSM_attack(model, device, dat, lbl, eps):
    # TODO: Implement the FGSM attack
    # - Dat and lbl are tensors
    # - eps is a float

    # HINT: rFGSM is a special case of PGD

    return PGD_attack(model, device, dat, lbl, eps, eps, 1, rand_start=True)


def FGM_L2_attack(model, device, dat, lbl, eps):
    """
    FGM_L2 (Fast Gradient Method with L2 norm) scales the gradient
    to have L2 norm equal to eps, rather than using the sign.
    """
    # Copy natural data
    x_nat = dat.clone().detach()
    
    # Compute the gradient with respect to the data
    data_grad = gradient_wrt_data(model, device, x_nat, lbl)
    
    # Flatten each example in the batch and compute its L2 norm
    grad_flat = data_grad.view(data_grad.size(0), -1)
    grad_norm = torch.norm(grad_flat, p=2, dim=1, keepdim=True)
    
    # Prevent division by zero
    grad_norm = torch.clamp(grad_norm, min=1e-12)
    
    # Normalize the gradient for each sample
    # Reshape grad_norm to broadcast over the input shape:
    normalized_grad = data_grad / grad_norm.view(-1, *([1] * (data_grad.dim()-1)))
    
    # Perturb the data by adding scaled normalized gradient
    x_adv = x_nat + eps * normalized_grad
    
    # Ensure the perturbed samples are in [0, 1]
    x_adv = torch.clamp(x_adv, 0., 1.)
    
    return x_adv
