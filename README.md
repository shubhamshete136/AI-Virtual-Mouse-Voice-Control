
# 🖱️ AI Virtual Mouse & Voice Control System

A real-time, hands-free computer-control application that combines **webcam-based hand gestures** and **offline voice commands**.

This project uses Python, OpenCV, MediaPipe, Vosk, PyAutoGUI and Flask to control mouse and keyboard operations without physically touching a mouse.

## 🚀 Features

- **Hand Gesture Mouse Control:** Move the cursor using hand movements.
- **Left Click:** Perform left-click operations using hand gestures.
- **Right Click:** Perform right-click operations using gestures.
- **Double Click:** Execute double-click actions.
- **Drag and Drop:** Drag and release objects using hand gestures.
- **Scroll Control:** Scroll pages using finger movements.
- **Voice Recognition:** Control computer operations using voice commands.
- **Offline Speech Recognition:** Recognize voice commands locally using Vosk.
- **Flask Dashboard:** User-friendly web interface to manage the system.
- **Admin Login:** Authentication for dashboard access.
- **Application Control:** Open and manage supported applications using voice commands.
- **Gesture Model Training:** Option to collect gesture data and train a personalized model.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam and image processing |
| MediaPipe | Hand landmark detection |
| Flask | Web dashboard |
| Vosk | Offline speech recognition |
| PyAudio | Microphone input |
| PyAutoGUI | Mouse and keyboard automation |
| Scikit-learn | Gesture classification |
| NumPy | Numerical processing |

## 📂 Project Structure

```text
AI-Virtual-Mouse-Voice-Control/
│
├── virtual_mouse_project_UPDATED_v2/
│   ├── app.py
│   ├── auth.py
│   ├── controller.py
│   ├── virtual_mouse.py
│   ├── voice_engine.py
│   ├── commands.json
│   ├── collect_gesture_data.py
│   ├── train_model.py
│   ├── train_from_images.py
│   ├── extract_landmarks.py
│   ├── utils.py
│   ├── requirements.txt
│   │
│   ├── templates/
│   │   ├── index.html
│   │   └── login.html
│   │
│   ├── tests/
│   │   ├── test_gesture_logic.py
│   │   └── test_voice_engine.py
│   │
│   └── tools/
│       ├── reconstruct_landmarks.py
│       └── voice_eval.py
│
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shubhamshete136/AI-Virtual-Mouse-Voice-Control.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Virtual-Mouse-Voice-Control/virtual_mouse_project_UPDATED_v2
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```bat
venv\Scripts\activate.bat
```

### 5. Install Required Libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Configure Administrator Login

```bash
python auth.py --set-admin
```

Follow the prompts to create administrator credentials.

### 7. Download Vosk Speech Recognition Model

Download the `vosk-model-small-en-us-0.15` model from:

https://alphacephei.com/vosk/models

Extract it into the project folder:

```text
models/
└── vosk-model-small-en-us-0.15/
```

If the model is stored elsewhere, configure the `VOSK_MODEL_PATH` environment variable.

### 8. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

Log in to the dashboard and select **Start System**.

## ✋ Hand Gesture Controls

| Gesture | Action |
|---|---|
| Index Finger Movement | Move Mouse Cursor |
| Left Click Gesture | Perform Left Click |
| Right Click Gesture | Perform Right Click |
| Double Click Gesture | Perform Double Click |
| Scroll Gesture | Scroll Up/Down |
| Drag Gesture | Drag Objects |
| Release Gesture | Drop Objects |

The recognition of gestures depends on lighting, camera position and hand visibility.

## 🎤 Voice Commands

The system supports voice commands configured in `commands.json`.

Examples:

| Voice Command | Action |
|---|---|
| Open Chrome | Open Chrome |
| Open Calculator | Open Calculator |
| Open VS Code | Open Visual Studio Code |
| Left Click | Perform Left Click |
| Right Click | Perform Right Click |
| Double Click | Perform Double Click |
| Scroll Down | Scroll Down |
| Scroll Up | Scroll Up |
| Copy | Copy Selected Content |
| Paste | Paste Content |
| New Tab | Open Browser Tab |
| Refresh | Refresh Page |
| Volume Up | Increase Volume |
| Take Screenshot | Capture Screenshot |

Additional commands can be configured in `commands.json`.

## 🧠 Personalized Gesture Model Training

The project also supports training a personalized gesture classification model.

### Collect Gesture Data

```bash
python collect_gesture_data.py
```

### Train the Model

```bash
python train_model.py --data_dir dataset/collected --model_out model/gesture_svm.joblib
```

The application can use a trained SVM model when available, with a rule-based classifier as a fallback.

## 🧪 Testing

Run the automated tests:

```bash
python -m unittest tests.test_voice_engine tests.test_gesture_logic
```

Check microphone devices:

```bash
python voice_engine.py --list-devices
```

Test microphone:

```bash
python voice_engine.py --test-mic
```

Run voice recognition:

```bash
python voice_engine.py --live
```

Run the virtual mouse separately:

```bash
python virtual_mouse.py
```

## ⚙️ Configuration

Some supported environment variables include:

- `VM_HOST` – Flask host address.
- `VM_PORT` – Flask port.
- `VM_CAMERA_INDEX` – Camera device index.
- `VM_MIC_INDEX` – Microphone device index.
- `VOSK_MODEL_PATH` – Vosk model location.
- `VM_VOICE_MIN_CONF` – Voice confidence threshold.
- `VM_DEADZONE_PX` – Cursor movement dead zone.

For local-only dashboard access, set `VM_HOST=127.0.0.1`.

## 🔒 Privacy and Security

- Voice recognition runs locally using the Vosk model after setup.
- Camera and microphone are used for gesture and voice features.
- Administrator credentials and private configuration files should never be uploaded publicly.
- The application can perform mouse and keyboard actions on your computer.
- Do not expose the dashboard to untrusted networks.

## 🔮 Future Improvements

- Improve gesture recognition accuracy.
- Add more customizable hand gestures.
- Support additional voice commands.
- Improve dashboard design and user experience.
- Optimize real-time performance.
- Add support for additional operating systems.

## 👨‍💻 Author

**Shubham Shete**

GitHub: [@shubhamshete136](https://github.com/shubhamshete136)

GitHub Repository:

[AI Virtual Mouse & Voice Control System](https://github.com/shubhamshete136/AI-Virtual-Mouse-Voice-Control)

## 📄 License

No open-source license has been added yet. A suitable license can be added if you decide to allow others to reuse and modify this project.
