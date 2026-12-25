"""The daily job. Airflow runs each step in order and retries a step that fails."""
from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    schedule="0 12 * * 2-6",  # noon UTC, Tuesday to Saturday: Yahoo posts crypto closes hours late
    start_date=datetime(2026, 1, 1),
    catchup=False,           # one run catches up by itself, so old runs are not needed
    max_active_runs=1,
    default_args={"retries": 3, "retry_delay": timedelta(minutes=5)},
)
def trendsignal_daily():
    # Project files are imported inside the tasks, so Airflow can read this file quickly.
    @task
    def create_tables():
        import database
        database.create_tables()

    @task
    def load_prices():
        import collect
        return collect.load_prices()

    @task
    def load_headlines():
        import collect
        return collect.load_headlines()

    @task(retries=0)  # bad data will not fix itself in five minutes
    def check_data():
        import collect
        collect.check_data()

    @task
    def train_and_predict():
        import train
        print(train.run().round(3).to_string())

    create_tables() >> [load_prices(), load_headlines()] >> check_data() >> train_and_predict()


trendsignal_daily()
