# House Price Prediction

This project implements an end-to-end machine learning pipeline for predicting House Price. It includes data processing, model training, MLflow tracking, and model serving via FastAPI.

## Project Structure
```
telco_churn_prediction/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Data loading utilities
│   │   └── data_processor.py   # Data preprocessing pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model.py           # Model architecture definitions
│   │   └── trainer.py         # Training logic
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logger.py          # Logging configuration
│   │   └── config.py          # Configuration management
│   └── api/
│       ├── __init__.py
│       ├── main.py            # FastAPI application
│       └── schemas.py         # Pydantic models
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   └── test_model.py
├── notebooks/
│   └── exploration.ipynb
├── config/
│   └── config.yaml
├── requirements.txt
└── README.md
```

