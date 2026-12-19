FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
WORKDIR /workspace/xmnet
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py train_model_cls.sh ./
COPY tests/ tests/
CMD ["python", "Train.py", "--help"]
