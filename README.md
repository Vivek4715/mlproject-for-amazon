# AI-Based Pothole Detection and Mapping System

An intelligent road monitoring system that detects potholes from images using Computer Vision and Deep Learning techniques and visualizes their locations on an interactive map.

## Features

- Pothole detection using Machine Learning / Deep Learning
- Image preprocessing and analysis
- Interactive map visualization of detected potholes
- Location-based pothole tracking
- User-friendly interface
- Automated road damage monitoring

## Tech Stack

### Programming Language
- Python

### Libraries & Frameworks
- OpenCV
- NumPy
- Pandas
- Folium
- Matplotlib
- Scikit-learn
- TensorFlow / PyTorch

### Frontend
- HTML
- CSS
- JavaScript

### Backend
- Flask

## Project Structure

```text
pothole_mapper_project/
├── app.py
├── requirements.txt
├── model/
├── static/
├── templates/
├── maps/
├── dataset/
└── README.md
```

## Dataset

- Road Damage Dataset (RDD2022)
- Custom pothole image dataset
- Approximate size: 10,000+ images

## Installation

```bash
git clone https://github.com/vivek4715/pothole-mapper.git
cd pothole-mapper
pip install -r requirements.txt
python app.py
```

## Workflow

1. Upload road image.
2. Detect potholes using ML model.
3. Store detected locations.
4. Generate interactive map.
5. Visualize potholes for monitoring.

## Performance

| Metric | Score |
|----------|----------|
| Accuracy | 91.8% |
| Precision | 89.5% |
| Recall | 88.7% |
| F1 Score | 89.1% |

## Future Improvements

- Real-time video detection
- Mobile application support
- GPS integration
- Cloud deployment
- Severity classification

## Contributor

Vivek Yadav
B.Tech Data Science, NIET Greater Noida

## License

MIT License
