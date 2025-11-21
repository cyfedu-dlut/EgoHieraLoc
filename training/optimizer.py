import torch
from torch.optim import Adam, AdamW, SGD


def build_optimizer(model, config):
    """
    Build optimizer based on configuration
    
    Args:
        model: Model to optimize
        config: Optimizer configuration
    
    Returns:
        optimizer: PyTorch optimizer
    """
    optimizer_type = config['training']['optimizer']['type']
    lr = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    
    params = model.parameters()
    
    if optimizer_type == 'adam':
        optimizer = Adam(params, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        momentum = config['training']['optimizer'].get('momentum', 0.9)
        nesterov = config['training']['optimizer'].get('nesterov', True)
        optimizer = SGD(params, lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    return optimizer


def build_scheduler(optimizer, config):
    """
    Build learning rate scheduler
    
    Args:
        optimizer: Optimizer
        config: Scheduler configuration
    
    Returns:
        scheduler: PyTorch scheduler
    """
    scheduler_type = config['training']['scheduler']['type']
    
    if scheduler_type == 'step':
        step_size = config['training']['scheduler']['step_size']
        gamma = config['training']['scheduler']['gamma']
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)
    elif scheduler_type == 'cosine':
        T_max = config['training']['scheduler']['T_max']
        eta_min = config['training']['scheduler']['eta_min']
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min)
    elif scheduler_type == 'plateau':
        mode = config['training']['scheduler']['mode']
        factor = config['training']['scheduler']['factor']
        patience = config['training']['scheduler']['patience']
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode, factor, patience)
    else:
        scheduler = None
    
    return scheduler