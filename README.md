# 🤝 Wesal AI (وصال)
## A Real-Time Bidirectional Egyptian Sign Language Translation System

---

## 🎯 Project Overview

يهدف **Wesal AI** إلى كسر حاجز التواصل بين الصم وضعاف السمع والمتكلمين، من خلال ترجمة لغة الإشارة المصرية (Egyptian Sign Language - ESL) إلى نص وصوت مقروء ومسموع، والعكس.

يعتمد المشروع على بنية برمجية معيارية (Modular Architecture) تجمع بين:

- **Computer Vision**
- **Classical Machine Learning / Deep Learning**
- **Natural Language Processing (NLP)**
- **Audio Processing**

## 🚀 Project Roadmap

### 1. المرحلة الأولى: وضع الحروف (Fingerspelling Mode) — الأولوية الحالية

- التعرف على الحروف الأبجدية الثابتة من الكاميرا لتكوين أي كلمة أو اسم.
- تعتمد على:
  - **MediaPipe Hands:** استخراج 21 نقطة لليد (21 Landmarks = 63 Coordinates).
  - **Classical ML:** استخدام SVM وRandom Forest للتصنيف.
  - **NLP:** تجميع الحروف وتصحيحها إملائياً وسياقياً.

### 2. المرحلة الثانية: الاختصارات السريعة (Dynamic Phrases)

- التعرف على أكثر من 30 كلمة وجملة شائعة، مثل: *شكراً، آسف، تمام، عاوز، تعبان...*
- استخدام متسلسلة زمنية تتكون من 30 Frame لكل إشارة.
- استخدام **PyTorch (LSTM / GRU)** لتدريب نماذج التعرف على الإشارات المتحركة.

### 3. المرحلة الثالثة: التواصل ثنائي الاتجاه (Bidirectional Audio)

- تحويل الجمل الناتجة من لغة الإشارة إلى صوت عربي واضح باستخدام **Text-to-Speech (TTS)**.
- تحويل كلام الشخص المتحدث إلى نص مقروء على الشاشة باستخدام **Speech-to-Text (STT)**.

---

## 🏗️ Project Architecture

```text
wesal-ai/
│
├── data/
│   ├── raw/                       # Raw videos (excluded from GitHub)
│   └── processed/                 # Extracted features (.csv and .npy)
│
├── src/
│   ├── vision/
│   │   └── hand_extractor.py      # Extract and normalize 21 hand landmarks
│   │
│   ├── models/
│   │   ├── static_classifier.py  # Train and compare SVM / Random Forest
│   │   └── dynamic_lstm.py       # Train dynamic gesture model using PyTorch LSTM
│   │
│   ├── nlp/
│   │   ├── deduplicator.py        # Remove repeated characters and detect word boundaries
│   │   ├── spell_corrector.py     # Correct spelling using dictionaries and Edit Distance
│   │   └── context_model.py       # Select contextually appropriate words using N-gram models
│   │
│   └── audio/
│       ├── tts.py                 # Convert Arabic text into speech
│       └── stt.py                 # Convert speech into readable text
│
├── saved_models/                  # Trained models (.pkl and .pth)
│
├── tests/
│   └── test_nlp.py                # NLP and text-processing tests
│
├── 1_extract_data.py              # Step 1: Extract hand landmarks from raw videos
├── 2_train_model.py               # Step 2: Train and save the classification models
├── 3_run_app.py                   # Step 3: Run the real-time application
│
├── requirements.txt               # Project dependencies
└── .gitignore                     # Ignore raw videos and temporary files
```

---

## 👥 Team Workflow

### 1. 📸 Data Collection Guidelines

لضمان أن يتعلم الموديل بصورة صحيحة ويعمل مع أشخاص مختلفين، سيتم جمع البيانات من خلال تصوير فيديوهات قصيرة بالموبايل وإرسالها على جروب الفريق عبر Telegram كملفات (File) أو من خلال Google Drive.

#### 🎥 Recording Requirements

- **Duration:** فيديو مدته 5 ثوانٍ لكل حرف.
- **Initial Dataset:** نبدأ بأول خمسة حروف: **أ، ب، ت، ث، ج**.

#### ✋ Hand Movement

- تثبيت شكل الحرف باليد.
- تحريك اليد حركة خفيفة جداً يميناً ويساراً.
- تغيير بسيط في المسافة (قرباً وبعداً).
- الهدف هو أن يتعلم الموديل التعرف على الحرف من زوايا ومسافات مختلفة.

#### 💡 Camera and Lighting

- التأكد من وضوح إضاءة الغرفة.
- ظهور اليد بالكامل بوضوح.
- وضع اليد في منتصف الكادر قدر الإمكان.

#### 🏷️ Video Naming Convention

يجب تسمية كل فيديو باستخدام اسم الشخص واسم الحرف.

Examples:

```text
mohamed_alef.mp4
ali_baa.mp4
```

وذلك للمساعدة في منع تداخل البيانات بين مجموعات التدريب والاختبار (Training / Testing Data Leakage).

> ⚠️ **Important:** لا ترفع أي ملفات فيديو (.mp4) على GitHub. توضع الفيديوهات محلياً داخل `data/raw/`، ثم يقوم السكريبت بتحويلها إلى ملفات CSV وNPY خفيفة تحتوي على الإحداثيات المستخرجة، وهي الملفات التي يتم رفعها إلى المستودع.

---

## ⚙️ Quick Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Abdallah-Nabil2006/wesal-ai.git
cd wesal-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

**Activate on Windows (PowerShell):**

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Execution Pipeline

**Step 1: Extract Data**

ضع الفيديوهات داخل `data/raw/` ثم شغّل:

```bash
python 1_extract_data.py
```

**Step 2: Train the Model**

```bash
python 2_train_model.py
```

**Step 3: Run the Real-Time Application**

```bash
python 3_run_app.py
```

النافذة قابلة لتغيير الحجم وتحافظ على نسبة أبعاد الكاميرا عبر إطار Letterboxing.
تتعرض الواجهة حالة اليد، والتوقع، ودرجة الثقة، والنص العربي المتراكم.
إذا لم تكن حزم عرض العربية متاحة، يظهر النص كأسماء حروف إنجليزية كبديل؛
بينما يظل النص العربي متاحاً في الطرفية والصوت. أثناء التشغيل: `Q` للخروج، `C` للمسح، `Space` لإضافة مسافة،
`Backspace` للحذف، و`T` و`S` و`R` للتحكم بالصوت والاستماع.

---

## 🎯 Project Goal

**Wesal AI** هو نظام ذكي لترجمة لغة الإشارة المصرية، يبدأ بالتعرف على الحروف الثابتة، ثم يتوسع إلى الإشارات المتحركة، وصولاً إلى توفير تجربة تواصل ثنائية الاتجاه تعتمد على الصوت والنص.

يعتمد المشروع على تقسيم المهام إلى وحدات مستقلة (Modular Components)، مما يسهل تطوير كل جزء واختباره ودمجه مع بقية أجزاء النظام.

**Our Mission:** بناء نظام عملي قابل للتطوير يساعد على جعل التواصل أكثر سهولة بين مجتمع الصم وضعاف السمع وبقية أفراد المجتمع.

---

**Wesal AI — Communication Without Barriers.** 🤝