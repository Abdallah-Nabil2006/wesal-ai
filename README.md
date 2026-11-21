# Wesal AI (وصال)
**A Real-Time Bidirectional Egyptian Sign Language (ESL) Translation System**

### Architecture
- **Vision (src/vision):** MediaPipe Hand & Pose Landmark Extraction and Spatial Normalization.
- **Models (src/models):** Classical ML (static_classifier.py) for fingerspelling and PyTorch LSTM/GRU (dynamic_lstm.py) for dynamic signs.
- **NLP (src/nlp):** Stream Deduplication (deduplicator.py), Edit-Distance Spell Correction (spell_corrector.py), and N-gram Context Modeling (context_model.py).
- **Audio (src/audio):** Text-to-Speech (	ts.py) and Speech-to-Text (stt.py) modules for bidirectional communication.
