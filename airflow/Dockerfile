# Airflow with the project's own Python environment (torch CPU + MLOps dependencies) kept apart from Airflow's.
# Build context = project root:  docker compose -f docker-compose.airflow.yml up --build
FROM apache/airflow:2.10.5-python3.11
RUN python -m venv /home/airflow/agricare-venv \
 && /home/airflow/agricare-venv/bin/pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && /home/airflow/agricare-venv/bin/pip install --no-cache-dir numpy pandas scikit-learn pillow pyyaml tqdm matplotlib mlflow plotly scipy
ENV AGRICARE_PYTHON=/home/airflow/agricare-venv/bin/python
