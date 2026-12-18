mlflow:
	nohup mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 &
	@sleep 8 && curl -s http://127.0.0.1:5000/health; echo

mlflow-stop:
	-@pkill -f "[m]lflow server"

.PHONY: mlflow mlflow-stop
