# Disaster Victim Detection Under Debris Environment

A Django-based machine learning web application designed to assist Urban Search and Rescue (USAR) teams in rapidly identifying disaster victims in collapsed building environments.

---

## Overview
During search and rescue operations in collapsed buildings, the probability of saving a victim is highest within the first 48 hours. This project combines deep learning feature extraction concepts (Transfer Learning with ResNet-50) and machine learning classification algorithms to automate victim detection and disaster classification, helping responders make faster, data-driven decisions.

## Key Features
* **Service Provider Portal:**
  * Train and test multiple ML models on uploaded disaster datasets (`Datasets.csv`).
  * Compare model accuracies via interactive tables and bar charts.
  * Analyze disaster victim detection types and distribution ratios (`Disaster Found` vs. `No Disaster Found`).
  * Export predicted results to Excel (`.xls`) and manage registered remote users.
* **Remote User Portal:**
  * User registration, authentication, and profile management.
  * Real-time disaster victim detection prediction based on input details (location and text description).

## Machine Learning Models
The web application trains and evaluates five classification algorithms using `CountVectorizer` feature extraction and an 80/20 train-test split:
* **Naive Bayes** (`MultinomialNB`)
* **Support Vector Machine** (`LinearSVC`)
* **Logistic Regression**
* **Decision Tree Classifier**
* **Neural Network** (`MLPClassifier`)

*(In the broader research framework, fine-tuned **ResNet-50** feature extraction paired with **J48** feature selection and tree-based classifiers achieved up to **99.53% accuracy** across five victim classes: head, hand, leg, upper body, and without body.)*

## Tech Stack
* **Backend:** Python, Django (ORM)
* **Frontend:** HTML, CSS, JavaScript
* **Database:** MySQL (WAMP Server)
* **Machine Learning & Data:** Scikit-learn, Pandas, NumPy, Matplotlib
* **Export Utility:** `xlwt` (Excel report generation)

## Screenshots
*(Upload your unzipped screenshots from the report into an `assets/` folder and update the filenames below)*

| Model Accuracy Comparison | Victim Detection Prediction |
| :---: | :---: |
| ![Accuracy Bar Chart](assets/accuracy_chart.png) | ![Prediction Page](assets/prediction_page.png) |

## Project Structure
> **Note:** This repository contains the core machine learning training pipeline and Service Provider view logic (`views.py`).

```text
Disaster-Victim-Detection-using-ResNet-50/
├── assets/                     # UI screenshots and architecture diagrams
├── Service_Provider/
│   └── views.py                # ML model training, evaluation, ratio analysis & Excel export
├── requirements.txt            # Python dependencies
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Vanitelu/Disaster-Victim-Detection-using-ResNet-50.git](https://github.com/Vanitelu/Disaster-Victim-Detection-using-ResNet-50.git)
   cd Disaster-Victim-Detection-using-ResNet-50
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Django project**
   * Configure your MySQL database in `settings.py` and place `Datasets.csv` in the project root directory.
   * Run migrations and start the server:
```bash
python manage.py migrate
python manage.py runserver
```

## Future Enhancements
* Integrate thermal imaging and LiDAR sensor fusion for low-visibility debris environments.
* Deploy lightweight, pruned/quantized models onto rescue drones and snake-like robots for real-time edge detection.
* Explore Vision Transformers (ViT) and EfficientNet architectures for improved generalization under occlusions and harsh weather.

## Author
**Vani Telu**  
[Portfolio](https://vanitelu.github.io/Portfolio/) | [LinkedIn](https://www.linkedin.com/in/vanitelu/) | [GitHub](https://github.com/Vanitelu)
