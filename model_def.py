import torch
import torch.nn as nn
import timm

def create_model(model_name: str = "efficientnet_b4", pretrained: bool = True) -> nn.Module:
    return timm.create_model(model_name.replace("-","_"), pretrained=pretrained, num_classes=1)

def load_model(checkpoint_path: str, device: torch.device, model_name: str = "efficientnet_b4") -> nn.Module:
    model = create_model(model_name=model_name, pretrained=False)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
