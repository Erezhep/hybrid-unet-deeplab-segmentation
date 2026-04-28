# 🛰️ Semantic Segmentation of Urban Areas in Satellite Imagery

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)](https://streamlit.io/)

## 🎓 Дипломдық жоба: Гибридті нейрондық желі негізінде спутниктік суреттердегі ғимараттарды пиксельдік сегментациялау

---


### 📝 1. Жобаның мақсаты (Project Objective)
Бұл жобаның басты мақсаты — **U-Net** архитектурасының симметриялық құрылымын және **DeepLabV3+** моделінің көп масштабты контекстті қамту мүмкіндігін (ASPP) біріктіретін **гибридті нейрондық желіні** әзірлеу. Бұл гибридті тәсіл қалалық ортадағы күрделі нысандарды (түрлі пішінді ғимараттар, көлеңкелер астындағы нысандар) тану дәлдігін арттыруға бағытталған.

---

### 📊 2. Деректер жиынтығы (Dataset)
* **Атауы:** [Massachusetts Buildings Dataset](https://www.kaggle.com/datasets/balraj98/massachusetts-buildings-dataset)
* **Деректерді өңдеу:**
    * Түпнұсқа суреттер $1500 \times 1500$ px өлшемінен **$256 \times 256$ px** патчтарға кесіледі.
    * Бұл өлшем модельге кішігірім детальдарды дәлірек үйренуге және GPU ресурстарын тиімді пайдалануға мүмкіндік береді.
    * **Data Augmentation:** Rotation, Flip, ColorJitter және RandomResizedCrop.

---

### 🏗️ 3. Гибридті архитектура (Proposed Hybrid Model)
Жобада **"Hybrid U-Net with ASPP bottleneck"** моделі құрастырылады:
1. **Encoder:** ResNet-34 (Pretrained) — иерархиялық белгілерді бөліп алу үшін.
2. **Bottleneck (ASPP):** DeepLabV3+ моделінің Atrous Spatial Pyramid Pooling модулі — көп масштабты контекстті қамту үшін.
3. **Decoder:** U-Net типті дешифратор — кеңістіктік ақпаратты сақтау үшін.

---

### ⚙️ 4. Технологиялық стек (Tech Stack)
* **Framework:** `PyTorch`
* **Model Library:** `segmentation_models_pytorch` (модификацияланған)
* **Augmentation:** `Albumentations`
* **Visualization:** `Matplotlib`, `Streamlit` (Веб-интерфейс)

---

### 📈 5. Бағалау метрикалары (Evaluation Metrics)
* **Intersection over Union (IoU) / Jaccard Index**
* **Dice Coefficient (F1-score)**
* **Loss Functions:** Binary Cross Entropy + Dice Loss (Combo Loss)

---

### 🚀 Қолдану (Installation & Run)

Бұл жобаны өз компьютеріңізде іске қосу үшін келесі қадамдарды орындаңыз:

#### 1. Репозиторийді клондау
Алдымен жобаны GitHub-тан көшіріп алыңыз:
```bash
git clone https://github.com/Erezhep/hybrid-unet-deeplab-segmentation.git
cd hybrid-unet-deeplab-segmentation
```

#### 2. Виртуалды орта құру (ұсынылады)
Кітапханалардың қайшылықтарын болдырмау үшін виртуалды орта құрған дұрыс:

 ```bash
python -m venv venv
# Windows үшін іске қосу:
.\venv\Scripts\activate
# Linux/Mac үшін іске қосу:
source ./venv/bin/activate
 ```

#### 3. Қажетті кітапханаларды орнату
Барлығын бір командамен орнатыңыз:

```bash
pip install -r requirements.txt
```

#### 4. Модель салмақтарын жүктеу
Модель файлының көлемі (669 Мб) үлкен болғандықтан, ол GitHub-қа жүктелмеген.

  - [Google Drive](https://drive.google.com/file/d/1ufyNuwPhNP_eR8udJt_U8f1JkDhH05M8/view?usp=sharing) арқылы best_hybrid_model.pth файлын жүктеп алыңыз.

  - Жүктелген файлды жобаның негізгі папкасына (root directory) орналастырыңыз.

#### 5. Веб-қосымшаны іске қосу
Streamlit интерфейсін ашу үшін терминалда мына команданы жазыңыз:

```bash
streamlit run app.py
```


*Орындаған: Ережеп Бекарыс*
*Астана Халықаралық Университеті (Astana International University)*