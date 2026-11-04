import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn.functional as F

IMG_SIZE = 512

transform = transforms.Compose([
    transforms.Normalize(mean=[0.5], std=[0.5])
])  

def preprocess_image(image_array):
    """
    Normalize and resize image to (1, 512, 512)
    """
    image = np.array(image_array, dtype=np.float32)
    image = (image - np.min(image)) / (np.max(image) - np.min(image) + 1e-5)  # normalize to [0,1]

    image = torch.tensor(image).unsqueeze(0)  # (1, H, W)

    # Resize if not 512x512
    if image.shape[1:] != (IMG_SIZE, IMG_SIZE):
        image = F.interpolate(image.unsqueeze(0), size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
        image = image.squeeze(0)  # (1, 512, 512)

    return image

class SingleViewDataset(Dataset):
    def __init__(self, image_dict, transform=transform):
        self.image_dict = image_dict
        self.transform = transform
        self.data_list = self._create_data_list()

    def _create_data_list(self):
        """
        Converts image dictionary into a list of tuples where each tuple contains:
        (image_paths, image_id)
        """
        data_list = []
        for image_id, image_arrays in self.image_dict.items():
            if len(image_arrays) < 2:  # Ensure at least 2 images exist for multi-view
                continue
            data_list.append((image_arrays[0], image_arrays[1], image_id))
        return data_list

    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        """
        Returns:
            - images (Tensor list): List of transformed images.
            - image_id (str): Image identifier.
        """
        ap_array, lat_array, image_id = self.data_list[idx]

        ap_image = preprocess_image(ap_array)
        lat_image = preprocess_image(lat_array)

        if self.transform:
            ap_image = self.transform(ap_image)
            lat_image = self.transform(lat_image)

        return ap_image, lat_image, image_id
    

class MultiViewDataset(Dataset):
    def __init__(self, image_dict, transform=transform):
        self.image_dict = image_dict
        self.transform = transform
        self.data_list = self._create_data_list()

    def _create_data_list(self):
        """
        Converts image dictionary into a list of tuples where each tuple contains:
        (image_paths, image_id)
        """
        data_list = []
        for image_id, image_arrays in self.image_dict.items():
            if len(image_arrays) < 2:  # Ensure at least 2 images exist for multi-view
                continue
            data_list.append((image_arrays[0], image_arrays[1], image_id))
        return data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        Returns:
            - images (Tensor list): List of transformed images.
            - image_id (str): Image identifier.
        """
        ap_array, lat_array, image_id = self.data_list[idx]
        ap_image = preprocess_image(ap_array)   
        lat_image = preprocess_image(lat_array)

        if self.transform:
            ap_image = self.transform(ap_image)
            lat_image = self.transform(lat_image)

        return ap_image, lat_image, image_id
    
def MultiViewDatasetLoader(image_dict):
    pred_dataset = MultiViewDataset(image_dict)
    pred_loader = DataLoader(pred_dataset, batch_size=8, shuffle=False)

    return pred_loader

def SingleViewDatasetLoader(image_dict):
    pred_dataset = SingleViewDataset(image_dict)
    pred_loader = DataLoader(pred_dataset, batch_size=8, shuffle=False)

    return pred_loader