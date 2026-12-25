FROM apache/airflow:3.4.1-python3.12
WORKDIR /opt/trendsignal
COPY requirements-pipeline.txt .
# The CPU build of torch is much smaller, and Airflow's own list keeps versions compatible.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-pipeline.txt \
    -c https://raw.githubusercontent.com/apache/airflow/constraints-3.4.1/constraints-3.12.txt
COPY . .
ENV PYTHONPATH=/opt/trendsignal
