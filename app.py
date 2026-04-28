import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder
import numpy as np
from PIL import Image
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

# --- 1. МОДЕЛЬ АРХИТЕКТУРАСЫ (ГИБРИД) ---

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        x5 = F.interpolate(self.global_avg_pool(x), size=x.size()[2:], mode='bilinear', align_corners=True)
        return self.conv_out(torch.cat((x1, x2, x3, x4, x5), dim=1))

class HybridBuildingModel(nn.Module):
    def __init__(self):
        super(HybridBuildingModel, self).__init__()
        self.encoder = smp.encoders.get_encoder("resnet50", in_channels=3, weights=None)
        self.aspp = ASPP(2048, 2048)
        self.decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=(256, 128, 64, 32, 16),
            n_blocks=5
        )
        self.segmentation_head = nn.Conv2d(16, 1, kernel_size=3, padding=1)

    def forward(self, x):
        features = self.encoder(x)
        features[-1] = self.aspp(features[-1])
        decoder_output = self.decoder(features)
        output = self.segmentation_head(decoder_output)
        return torch.sigmoid(output)

# --- 2. ЖҮКТЕУ ЖӘНЕ ПЛИТКАМЕН ӨҢДЕУ ЛОГИКАСЫ ---

val_transform = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

@st.cache_resource
def load_model():
    model = HybridBuildingModel()
    model_path = 'best_hybrid_model.pth'
    try:
        state_dict = torch.load(model_path, map_location='cpu')
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Модель жүктелмеді: {e}")
        return None

def process_tiling_predict(image, model):
    img_array = np.array(image)
    h, w, _ = img_array.shape
    tile_size = 256
    
    # Толық өлшемді бос маска
    full_mask = np.zeros((h, w), dtype=np.uint8)
    
    model.eval()
    
    # Суретті 256x256 плиткаларға бөліп шығу (Sliding Window)
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            
            tile = img_array[y:y_end, x:x_end]
            tile_h, tile_w, _ = tile.shape
            
            # Егер соңғы бөлік 256-дан кіші болса, толтыру (Padding)
            if tile_h != tile_size or tile_w != tile_size:
                tile_padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                tile_padded[:tile_h, :tile_w, :] = tile
                input_tile = tile_padded
            else:
                input_tile = tile
            
            # Нормализация және болжам
            augmented = val_transform(image=input_tile)
            input_batch = augmented['image'].unsqueeze(0)
            
            with torch.no_grad():
                output = model(input_batch)
                pred_tile = (output.squeeze() > 0.5).cpu().numpy().astype(np.uint8)
            
            # Маска бөлігін негізгі маскаға қайта қою
            full_mask[y:y_end, x:x_end] = pred_tile[:tile_h, :tile_w]
            
    return full_mask

# --- 3. STREAMLIT ИНТЕРФЕЙСІ ---

st.set_page_config(page_title="Satellite Tiling App", layout="wide")
st.title("🛰️ Үлкен спутник суреттерін бөліктеп сегментациялау")
st.write("Бұл жүйе үлкен суретті 256x256 бөліктерге бөліп өңдейді, осылайша ғимараттар танылу сапасы жоғары болады.")

model = load_model()
uploaded_file = st.file_uploader("Суретті жүктеңіз (JPG/PNG/TIF)...", type=['jpg', 'jpeg', 'png', 'tif'])

if uploaded_file and model:
    # Суретті ашу
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Жүктелген сурет")
        st.image(image, width='stretch')
    
    with st.spinner('Нейрожелі суретті бөліктеп өңдеуде...'):
        # Плиткалық өңдеуді шақыру
        mask = process_tiling_predict(image, model)
        
        # Масканы визуалды суретке айналдыру
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_img = Image.fromarray(mask_uint8)
        
    with col2:
        st.subheader("Алынған маска (Бөліктер біріктірілген)")
        st.image(mask_img, width='stretch')

    # Жүктеп алу мүмкіндігі
    st.success("Сегментация сәтті аяқталды!")