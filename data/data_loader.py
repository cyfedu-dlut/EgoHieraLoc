from torch.utils.data import DataLoader
from .ego4d_dataset import Ego4DDataset
from .visor_dataset import VISORDataset
from .egotracks_dataset import EgoTracksDataset
from .trek150_dataset import TREK150Dataset


def build_dataloader(config, mode='train'):
    """
    Build dataloader based on configuration
    
    Args:
        config: Configuration dictionary
        mode: 'train', 'val', or 'test'
    
    Returns:
        dataloader: PyTorch DataLoader
    """
    dataset_name = config.get('dataset', 'ego4d')
    
    # Select dataset
    if dataset_name == 'ego4d':
        if mode == 'train':
            dataset = Ego4DDataset(
                data_root=config['data']['train_root'],
                annotation_file=config['data']['train_annotations'],
                mode='train',
                transform=config['data'].get('augmentation', None),
                image_size=config['data']['image_size'],
                max_frames=config['data'].get('max_frames', 300)
            )
        else:
            dataset = Ego4DDataset(
                data_root=config['data']['val_root'],
                annotation_file=config['data']['val_annotations'],
                mode='val',
                transform=None,
                image_size=config['data']['image_size'],
                max_frames=config['data'].get('max_frames', 300)
            )
    
    elif dataset_name == 'visor':
        dataset = VISORDataset(
            data_root=config['data'][f'{mode}_root'],
            annotation_file=config['data'][f'{mode}_annotations'],
            mode=mode,
            transform=config['data'].get('augmentation', None) if mode == 'train' else None,
            image_size=config['data']['image_size'],
            max_frames=config['data'].get('max_frames', 300)
        )
    
    elif dataset_name == 'egotracks':
        dataset = EgoTracksDataset(
            data_root=config['datasets']['egotracks']['data_root'],
            annotation_file=config['datasets']['egotracks'].get('annotation_file', None),
            mode='test'
        )
    
    elif dataset_name == 'trek150':
        dataset = TREK150Dataset(
            data_root=config['datasets']['trek150']['data_root'],
            mode='test'
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Build dataloader
    batch_size = config['training']['batch_size'] if mode == 'train' else 1
    shuffle = (mode == 'train')
    num_workers = config['training'].get('num_workers', 4)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(mode == 'train')
    )
    
    return dataloader