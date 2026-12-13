import numpy as np
from locust import HttpUser, between, task

PAYLOAD_IMAGE = np.zeros((28, 28), dtype=np.float32).tolist()


class InferenceUser(HttpUser):
    wait_time = between(0.001, 0.005)

    @task(10)
    def predict_sample(self):
        self.client.post("/predict", json={"image": PAYLOAD_IMAGE})

    @task(1)
    def health_check(self):
        self.client.get("/health")