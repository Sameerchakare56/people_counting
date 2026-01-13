# 🧠 REAL-TIME Gender & Age Detection + Entry/Exit Counting  
### Location: **Galeries Lafayette**  
**Python Version:** 3.12.3  

---

## 📌 Overview  
This project provides a real-time video analytics solution that performs:

- **Gender Detection**  
- **Age Estimation**  
- **Entry/Exit Counting**  
- **Camera-wise Line Calibration**  
- **Multi-Camera Processing**

Designed for deployment inside **Galeries Lafayette** to analyze footfall and visitor demographics with high accuracy.

---

## 📁 Project Structure  
model_zoo1/  
│  
├── main2.py — Main real-time processing engine  
├── set_line_position.py — Tool for drawing entry/exit lines per camera  
├── requirements.txt — Python dependencies  
└── additional modules — tracking, camera handlers, DB integration, utilities  

---

## ⚙️ Installation & Setup  

### 1️⃣ Extract the Project  
```bash
unzip model_zoo1.zip
cd model_zoo1
2️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt
3️⃣ Configure Entry/Exit Lines
bash
Copy code
python set_line_position.py
Use the UI to draw the virtual line for each camera.

4️⃣ Start Real-Time System
bash
Copy code
python main2.py
🧩 Notes
Ensure camera configuration files are correctly set.

MySQL/MariaDB must be running before starting the system.

GPU is recommended for smooth inference and real-time performance.

📞 Support
For bugs, feature requests, or contributions — contact the development team or open an issue in the repository.

Copy code










